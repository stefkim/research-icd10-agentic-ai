"""
agents/document_finder.py
==========================
Document Finder Agent — RAG Engine dengan LLM Reasoning

Peran:
  General-purpose retrieval + reasoning agent yang dipakai semua agent lain.
  Menerima query + context_type → search ChromaDB → LLM analisis chunks
  → return structured output siap dipakai agent pemanggil.

Konsisten dengan build_knowledge_base.py:
  Pakai SentenceTransformerEmbeddingFunction yang sama saat query,
  sehingga embedding space identik dengan saat indexing.

Behaviour LLM berubah sesuai context_type:
  "icd10_lookup"    → identifikasi kode ICD-10 relevan
  "inacbg_lookup"   → tentukan CBG group dan tarif
  "bpjs_compliance" → validasi regulasi BPJS
  "hospital_sop"    → validasi SOP internal RS
  "general"         → summarize chunks secara umum

Usage:
  from agents.document_finder import DocumentFinderAgent

  finder = DocumentFinderAgent(cfg, model_alias="gemini-3")

  result = finder.run(
      query        = "STEMI inferior AV block CHF",
      collection   = "icd10",
      context_type = "icd10_lookup",
  )
  # result["llm_analysis"] → structured output dari LLM
  # result["raw_chunks"]   → chunks mentah dari ChromaDB
"""

import json
import logging
import os
import re
import time
from pathlib import Path

logger = logging.getLogger("Agent.DocumentFinder")

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
except ImportError:
    raise ImportError("chromadb not installed. Run: pip install chromadb")

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("openai not installed. Run: pip install openai")


# =============================================================================
# PROMPT TEMPLATES
# Language  : English — concise, precise, clinically authoritative
# Structure : System (Persona) + User (Context + Goal + Output schema)
# Pattern   : SOURCE DOCUMENTS → CLINICAL INPUT → REQUIRED JSON OUTPUT
# =============================================================================

# Shared instruction appended to every system prompt
_JSON_RULE = (
    " Return ONLY a valid JSON object. "
    "No explanation, no markdown, no text outside the JSON."
)

CONTEXT_PROMPTS: dict[str, dict] = {

    # ── ICD-10 Coding ─────────────────────────────────────────────────────────
    # Called by: ICD10CodingAgent
    # Goal: map free-text diagnoses → precise ICD-10 codes using KB reference
    "icd10_lookup": {
        "system": (
            "You are a certified clinical coder specializing in ICD-10-CM for "
            "Indonesian BPJS Kesehatan cardiology claims. "
            "Your role: analyze retrieved ICD-10 reference documents and identify "
            "the most specific, billable codes matching the patient diagnoses."
            + _JSON_RULE
        ),
        "user": (
            "SOURCE DOCUMENTS (ICD-10 Reference):\n"
            "{chunks}\n\n"
            "CLINICAL INPUT:\n"
            "{query}\n\n"
            "REQUIRED JSON OUTPUT:\n"
            "{{\n"
            '  "relevant_codes": [\n'
            '    {{\n'
            '      "code": "I21.1",\n'
            '      "description": "Acute transmural myocardial infarction of inferior wall",\n'
            '      "match_reason": "explicit diagnosis of STEMI inferior in clinical input"\n'
            '    }}\n'
            "  ],\n"
            '  "clinical_notes": "brief note on code selection rationale",\n'
            '  "confidence": "high | medium | low"\n'
            "}}"
        ),
    },

    # ── INA-CBG Grouping ──────────────────────────────────────────────────────
    # Called by: INACBGCodingAgent
    # Goal: map ICD-10 codes → CBG group + tariff using INA-CBG manual
    "inacbg_lookup": {
        "system": (
            "You are an INA-CBG grouping specialist for Indonesian hospital claims. "
            "Your role: analyze retrieved INA-CBG tariff documents and determine "
            "the correct CBG group, code, and reimbursement tariff for the given ICD-10 codes."
            + _JSON_RULE
        ),
        "user": (
            "SOURCE DOCUMENTS (INA-CBG Manual & Tariff Schedule):\n"
            "{chunks}\n\n"
            "CLINICAL INPUT (ICD-10 codes to group):\n"
            "{query}\n\n"
            "REQUIRED JSON OUTPUT:\n"
            "{{\n"
            '  "cbg_group": "CBG group name",\n'
            '  "cbg_code": "CBG code (e.g. I-4-10-I)",\n'
            '  "tarif_idr": 0,\n'
            '  "severity_level": "1 | 2 | 3 | null",\n'
            '  "grouping_basis": "primary ICD-10 code driving this group",\n'
            '  "confidence": "high | medium | low"\n'
            "}}"
        ),
    },

    # ── BPJS National Compliance ──────────────────────────────────────────────
    # Called by: BPJSComplianceAgent
    # Goal: validate claim against BPJS national regulations
    "bpjs_compliance": {
        "system": (
            "You are a BPJS Kesehatan compliance auditor with expertise in "
            "Indonesian national health insurance regulations (Perpres, Permenkes, SE). "
            "Your role: cross-reference the claim details against retrieved regulatory "
            "documents and identify compliance status with specific article citations."
            + _JSON_RULE
        ),
        "user": (
            "SOURCE DOCUMENTS (BPJS Regulations):\n"
            "{chunks}\n\n"
            "CLAIM DETAILS TO VALIDATE:\n"
            "{query}\n\n"
            "REQUIRED JSON OUTPUT:\n"
            "{{\n"
            '  "is_compliant": true,\n'
            '  "relevant_regulations": [\n'
            '    {{\n'
            '      "article": "Pasal 5 Ayat 2 Perpres 82/2018",\n'
            '      "summary": "one-line summary of the regulation",\n'
            '      "status": "met | not_met | partial"\n'
            '    }}\n'
            "  ],\n"
            '  "issues": ["specific non-compliance issue if any"],\n'
            '  "recommendation": "corrective action if issues exist",\n'
            '  "confidence": "high | medium | low"\n'
            "}}"
        ),
    },

    # ── Hospital SOP Compliance ───────────────────────────────────────────────
    # Called by: HospitalComplianceAgent
    # Goal: validate care pathway against RSUD Gunung Jati internal SOPs
    "hospital_sop": {
        "system": (
            "You are an internal auditor for RSUD Gunung Jati Cirebon, "
            "specializing in cardiology outpatient claim procedures. "
            "Your role: verify that the clinical encounter follows the hospital's "
            "internal SOPs based on retrieved SOP documents."
            + _JSON_RULE
        ),
        "user": (
            "SOURCE DOCUMENTS (Hospital SOPs):\n"
            "{chunks}\n\n"
            "ENCOUNTER DETAILS TO VALIDATE:\n"
            "{query}\n\n"
            "REQUIRED JSON OUTPUT:\n"
            "{{\n"
            '  "is_compliant": true,\n'
            '  "relevant_sops": [\n'
            '    {{\n'
            '      "sop_id": "SOP-JTG-001",\n'
            '      "title": "SOP title",\n'
            '      "status": "followed | not_followed | partial"\n'
            '    }}\n'
            "  ],\n"
            '  "issues": ["specific deviation from SOP if any"],\n'
            '  "recommendation": "corrective action if issues exist",\n'
            '  "confidence": "high | medium | low"\n'
            "}}"
        ),
    },

    # ── General Reference Lookup ──────────────────────────────────────────────
    # Called by: ClaimDrafterAgent (multi-collection)
    # Goal: extract key facts from reference docs to support claim drafting
    "general": {
        "system": (
            "You are a medical documentation specialist supporting BPJS Kesehatan "
            "claim preparation at an Indonesian hospital. "
            "Your role: extract and synthesize the most relevant facts from "
            "retrieved reference documents to support accurate claim drafting."
            + _JSON_RULE
        ),
        "user": (
            "SOURCE DOCUMENTS:\n"
            "{chunks}\n\n"
            "CLAIM CONTEXT:\n"
            "{query}\n\n"
            "REQUIRED JSON OUTPUT:\n"
            "{{\n"
            '  "summary": "2-3 sentence synthesis of relevant information",\n'
            '  "key_facts": ["fact 1", "fact 2", "fact 3"],\n'
            '  "applicable_rules": ["rule or guideline directly relevant to this claim"],\n'
            '  "sources": ["source document filenames"],\n'
            '  "confidence": "high | medium | low"\n'
            "}}"
        ),
    },
}


# =============================================================================
# AGENT
# =============================================================================

class DocumentFinderAgent:
    """
    Document Finder Agent — RAG engine dengan LLM reasoning.
    Dipakai oleh semua agent lain sebagai tool retrieval.

    Args:
        cfg          : global config dict dari load_config()
        model_alias  : model LLM untuk reasoning (default: dari config)
    """

    AGENT_NAME = "DocumentFinderAgent"

    def __init__(self, cfg: dict, model_alias: str = None):
        self.cfg = cfg

        # ── Embedding function — sama dengan build_knowledge_base.py ─────────
        emb_name   = cfg["embedding"]["model_name"]
        device_cfg = cfg["embedding"]["device"]

        if device_cfg == "auto":
            try:
                import torch
                device = ("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
            except ImportError:
                device = "cpu"
        else:
            device = device_cfg

        self.embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=emb_name,
            device=device,
            normalize_embeddings=True,
        )

        # ── ChromaDB client ───────────────────────────────────────────────────
        kb_dir = Path(cfg["paths"]["kb_dir"])
        if not kb_dir.exists():
            logger.warning(f"ChromaDB dir not found: {kb_dir}. Run build_knowledge_base.py first.")

        self.chroma = chromadb.PersistentClient(
            path=str(kb_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._col_cache: dict = {}

        # ── LLM client ────────────────────────────────────────────────────────
        self.model_alias = (
            model_alias
            or cfg.get("agents", {}).get("document_finder", {}).get("default_model", "claude-sonnet")
        )
        model_cfg = cfg.get("llm", {}).get("models", {}).get(self.model_alias)
        if not model_cfg:
            raise ValueError(f"Model '{self.model_alias}' tidak ada di config.yaml → llm.models")

        api_key = os.environ.get(model_cfg["api_key_env"])
        if not api_key:
            raise EnvironmentError(
                f"API key belum di-set.\n"
                f"  Env var : {model_cfg['api_key_env']}\n"
                f"  Fix     : export {model_cfg['api_key_env']}='your-key'"
            )

        self.llm_client  = OpenAI(api_key=api_key, base_url=model_cfg["base_url"])
        self.llm_model   = model_cfg["model"]
        self.temperature = cfg["llm"]["temperature"]
        self.max_tokens  = cfg["llm"]["max_tokens"]

        logger.info(f"{self.AGENT_NAME} ready | llm={self.model_alias} | embed={emb_name}")

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        query: str,
        collection: str,
        context_type: str = "general",
        top_k: int = None,
        score_threshold: float = None,
    ) -> dict:
        """
        Search ChromaDB → LLM analyze → return structured result.

        Returns:
            {
              agent, context_type, collection, query,
              raw_chunks,    # list chunks dari ChromaDB
              context_str,   # formatted string chunks
              llm_analysis,  # structured JSON dari LLM
              llm_raw,       # raw LLM output
              usage,         # token usage
              error,
            }
        """
        raw_chunks  = self._search(query, collection, top_k, score_threshold)
        context_str = self._format_chunks(raw_chunks)

        if not raw_chunks:
            logger.warning(f"No chunks | collection={collection!r} | query={query[:60]!r}")
            return self._empty_result(query, collection, context_type, "no_chunks_found")

        llm_analysis, llm_raw, usage, error = self._analyze(query, context_str, context_type)

        return {
            "agent":        self.AGENT_NAME,
            "context_type": context_type,
            "collection":   collection,
            "query":        query,
            "raw_chunks":   raw_chunks,
            "context_str":  context_str,
            "llm_analysis": llm_analysis,
            "llm_raw":      llm_raw,
            "usage":        usage,
            "error":        error,
        }

    def run_multi(
        self,
        query: str,
        collections: list[str],
        context_type: str = "general",
        top_k: int = None,
        score_threshold: float = None,
    ) -> dict:
        """
        Search dari beberapa collection, gabung → satu LLM call.
        Dipakai ClaimDrafterAgent yang butuh info dari banyak collection.
        """
        all_chunks = []
        for col in collections:
            all_chunks.extend(self._search(query, col, top_k, score_threshold))

        all_chunks.sort(key=lambda x: x["score"], reverse=True)
        for i, c in enumerate(all_chunks, 1):
            c["rank"] = i

        context_str = self._format_chunks(all_chunks)

        if not all_chunks:
            return self._empty_result(query, str(collections), context_type, "no_chunks_found")

        llm_analysis, llm_raw, usage, error = self._analyze(query, context_str, context_type)

        return {
            "agent":        self.AGENT_NAME,
            "context_type": context_type,
            "collection":   collections,
            "query":        query,
            "raw_chunks":   all_chunks,
            "context_str":  context_str,
            "llm_analysis": llm_analysis,
            "llm_raw":      llm_raw,
            "usage":        usage,
            "error":        error,
        }

    def list_collections(self) -> list[str]:
        return [c.name for c in self.chroma.list_collections()]

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE — SEARCH
    # ─────────────────────────────────────────────────────────────────────────

    def _get_collection(self, name: str):
        if name not in self._col_cache:
            try:
                self._col_cache[name] = self.chroma.get_collection(
                    name=name,
                    embedding_function=self.embedding_fn,
                )
            except Exception as e:
                logger.warning(f"Collection '{name}' not found: {e}")
                return None
        return self._col_cache[name]

    def _search(
        self, query: str, collection: str,
        top_k: int = None, score_threshold: float = None,
    ) -> list[dict]:
        top_k           = top_k or self.cfg["retrieval"]["top_k"]
        score_threshold = score_threshold if score_threshold is not None \
                          else self.cfg["retrieval"]["score_threshold"]

        col = self._get_collection(collection)
        if col is None:
            return []

        count = col.count()
        if count == 0:
            logger.warning(f"Collection '{collection}' is empty.")
            return []

        t0 = time.perf_counter()
        try:
            raw = col.query(
                query_texts=[query],
                n_results=min(top_k, count),
                include=["documents", "distances", "metadatas"],
            )
        except Exception as e:
            logger.error(f"ChromaDB query error on '{collection}': {e}")
            return []
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        chunks = []
        for rank, (doc, dist, meta) in enumerate(
            zip(raw["documents"][0], raw["distances"][0], raw["metadatas"][0]),
            start=1
        ):
            score = round(1.0 - dist, 4)
            if score < score_threshold:
                continue
            meta = meta or {}
            chunks.append({
                "rank":       rank,
                "score":      score,
                "text":       doc,
                "collection": collection,
                "source":     meta.get("source_name", meta.get("source", "unknown")),
                "metadata":   meta,
                "latency_ms": latency_ms,
            })

        logger.debug(f"search | {collection} | q={query[:50]!r} | found={len(chunks)} | {latency_ms}ms")
        return chunks

    def _format_chunks(self, chunks: list[dict], max_chars: int = 600) -> str:
        if not chunks:
            return "(tidak ada dokumen ditemukan)"
        lines = []
        for c in chunks:
            text = c["text"][:max_chars] + ("..." if len(c["text"]) > max_chars else "")
            lines.append(f"[{c['rank']}] sumber: {c['source']} | score: {c['score']:.3f}\n{text}")
        return "\n\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE — LLM REASONING
    # ─────────────────────────────────────────────────────────────────────────

    def _analyze(
        self, query: str, context_str: str, context_type: str
    ) -> tuple[dict, str, dict, str | None]:
        prompt = CONTEXT_PROMPTS.get(context_type, CONTEXT_PROMPTS["general"])
        messages = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user",   "content": prompt["user"].format(
                chunks=context_str, query=query
            )},
        ]

        last_error = None
        for attempt in range(3):
            try:
                t0 = time.perf_counter()
                response = self.llm_client.chat.completions.create(
                    model=self.llm_model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000)
                raw = response.choices[0].message.content.strip()
                usage = {
                    "input_tokens":  response.usage.prompt_tokens     if response.usage else 0,
                    "output_tokens": response.usage.completion_tokens if response.usage else 0,
                    "latency_ms":    latency_ms,
                }
                return self._parse_json(raw), raw, usage, None
            except Exception as e:
                last_error = str(e)
                wait = 2 ** attempt * 3
                logger.warning(f"LLM attempt {attempt+1}/3: {e} — retry in {wait}s")
                time.sleep(wait)

        return {}, "", {}, last_error

    def _parse_json(self, raw: str) -> dict:
        text = raw.strip()

        # Strategy 1: strip markdown fences
        if "```" in text:
            text_clean = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
            text_clean = re.sub(r"\s*```\s*$", "", text_clean, flags=re.MULTILINE)
            try:
                return json.loads(text_clean.strip())
            except json.JSONDecodeError:
                pass

        # Strategy 2: pure JSON
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Strategy 3: extract first JSON object
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            candidate = match.group()
            candidate += "]" * (candidate.count("[") - candidate.count("]"))
            candidate += "}" * (candidate.count("{") - candidate.count("}"))
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        logger.warning(f"JSON parse failed: {raw[:200]!r}")
        return {"raw": raw, "parse_error": True}

    def _empty_result(self, query, collection, context_type, reason) -> dict:
        return {
            "agent":        self.AGENT_NAME,
            "context_type": context_type,
            "collection":   collection,
            "query":        query,
            "raw_chunks":   [],
            "context_str":  "",
            "llm_analysis": {},
            "llm_raw":      "",
            "usage":        {},
            "error":        reason,
        }
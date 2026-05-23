"""
agents/icd10_coder.py
=====================
ICD-10 Coding Agent — BPJS Agentic AI System

Flow:
  1. DocumentFinderAgent retrieves relevant ICD-10 reference chunks (if available)
  2. LLM codes the diagnoses using retrieved context + patient data

Usage:
  from agents.icd10_coder import ICD10CodingAgent
  agent = ICD10CodingAgent(cfg, model_alias="gemini-3")
  result = agent.run(record)              # single record
  results = agent.run_batch(records)     # batch
"""

import json
import logging
import os
import re
import time

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("openai not installed. Run: pip install openai")

logger = logging.getLogger("Agent.ICD10Coder")


# =============================================================================
# PROMPT  (P-C-G-O)
# =============================================================================

_SYSTEM = (
    "You are a certified clinical coder for Indonesian BPJS Kesehatan cardiology claims. "
    "Convert physician diagnoses (Indonesian text or medical abbreviations) into the most "
    "specific ICD-10 codes applicable. "
    "Rules: use 4-character codes where available | rank by clinical significance | "
    "max {max_codes} codes | never fabricate codes | return ONLY valid JSON, no other text."
)

_USER = (
    "SOURCE DOCUMENTS (ICD-10 Reference from Knowledge Base):\n"
    "{rag_context}\n\n"
    "PATIENT CLINICAL INPUT:\n"
    "{llm_input}\n\n"
    "REQUIRED JSON OUTPUT:\n"
    "{{\n"
    '  "diagnosis_codes": ["I25.1", "I11.9"],\n'
    '  "diagnosis_descriptions": [\n'
    '    "Atherosclerotic heart disease of native coronary artery",\n'
    '    "Hypertensive heart disease without heart failure"\n'
    "  ],\n"
    '  "coding_notes": "brief rationale for code selection"\n'
    "}}"
)

_USER_NO_RAG = (
    "PATIENT CLINICAL INPUT:\n"
    "{llm_input}\n\n"
    "REQUIRED JSON OUTPUT:\n"
    "{{\n"
    '  "diagnosis_codes": ["I25.1", "I11.9"],\n'
    '  "diagnosis_descriptions": [\n'
    '    "Atherosclerotic heart disease of native coronary artery",\n'
    '    "Hypertensive heart disease without heart failure"\n'
    "  ],\n"
    '  "coding_notes": "brief rationale for code selection"\n'
    "}}"
)


def build_messages(record: dict, max_codes: int = 6, rag_context: str = "") -> list[dict]:
    user = (
        _USER.format(rag_context=rag_context, llm_input=record["llm_input"])
        if rag_context else
        _USER_NO_RAG.format(llm_input=record["llm_input"])
    )
    return [
        {"role": "system", "content": _SYSTEM.format(max_codes=max_codes)},
        {"role": "user",   "content": user},
    ]


# =============================================================================
# AGENT
# =============================================================================

class ICD10CodingAgent:
    """
    ICD-10 Coding Agent.

    Args:
        cfg          : global config dict
        model_alias  : key in config.yaml → llm.models
        retriever    : DocumentFinderAgent instance (optional, enables RAG)
    """

    AGENT_NAME = "ICD10CodingAgent"

    def __init__(self, cfg: dict, model_alias: str = None, retriever=None):
        self.cfg       = cfg
        self.agent_cfg = cfg["agents"]["icd10_coder"]
        self.max_codes = self.agent_cfg.get("max_codes_per_patient", 6)
        self.retriever = retriever

        self.model_alias = model_alias or self.agent_cfg.get("default_model", "claude-sonnet")
        model_cfg = cfg.get("llm", {}).get("models", {}).get(self.model_alias)
        if not model_cfg:
            available = list(cfg.get("llm", {}).get("models", {}).keys())
            raise ValueError(
                f"Model '{self.model_alias}' not found in config.yaml → llm.models\n"
                f"Available: {available}"
            )

        api_key = os.environ.get(model_cfg["api_key_env"])
        if not api_key:
            raise EnvironmentError(
                f"API key not set for model '{self.model_alias}'.\n"
                f"  Required: export {model_cfg['api_key_env']}='your-key'"
            )

        self.model_cfg   = model_cfg
        self.client      = OpenAI(api_key=api_key, base_url=model_cfg["base_url"])
        self.temperature = cfg["llm"]["temperature"]
        self.max_tokens  = cfg["llm"]["max_tokens"]

        logger.info(f"{self.AGENT_NAME} ready | alias={self.model_alias} | model={model_cfg['model']}")

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, record: dict) -> dict:
        """
        Process one patient record.
        Returns dict with: agent, model_alias, model, no,
                           predicted, usage, error, raw_output,
                           finder_result, rag_context_used
        """
        # Step 1 — Document Finder (RAG)
        finder_result = None
        rag_context   = ""

        if self.retriever is not None:
            collections = self.agent_cfg.get("collections_to_query", ["icd10"])
            top_k       = self.agent_cfg.get("top_k_context", 3)
            query       = record.get("llm_input", "")

            finder_result = (
                self.retriever.run(query=query, collection=collections[0],
                                   context_type="icd10_lookup", top_k=top_k)
                if len(collections) == 1 else
                self.retriever.run_multi(query=query, collections=collections,
                                         context_type="icd10_lookup", top_k=top_k)
            )

            # Extract relevant_codes from Document Finder LLM analysis
            analysis = (finder_result or {}).get("llm_analysis", {})
            codes    = analysis.get("relevant_codes", [])
            notes    = analysis.get("clinical_notes", "")

            if codes:
                lines = [f"  {c.get('code','')} — {c.get('description','')} | {c.get('match_reason','')}"
                         for c in codes]
                if notes:
                    lines.append(f"  Clinical note: {notes}")
                rag_context = "\n".join(lines)

            logger.debug(f"DocumentFinder | chunks={len((finder_result or {}).get('raw_chunks',[]))} | codes_found={len(codes)}")

        # Step 2 — LLM coding
        messages = build_messages(record, self.max_codes, rag_context)
        predicted, usage, raw, error = self._call_with_retry(messages)

        return {
            "agent":            self.AGENT_NAME,
            "model_alias":      self.model_alias,
            "model":            self.model_cfg["model"],
            "no":               record.get("no"),
            "predicted":        predicted,
            "usage":            usage,
            "error":            error,
            "raw_output":       raw,
            "finder_result":    finder_result,
            "rag_context_used": bool(rag_context),
        }

    def run_batch(self, records: list[dict],
                  delay_seconds: float = 0.5,
                  limit: int = None) -> list[dict]:
        """Batch inference. Output merged with original record fields for evaluator."""
        if limit:
            records = records[:limit]

        results = []
        total   = len(records)
        t_start = time.time()

        for i, record in enumerate(records, 1):
            agent_out = self.run(record)
            results.append({
                "no":           record.get("no"),
                "gender":       record.get("gender"),
                "usia":         record.get("usia"),
                "kelompok":     record.get("kelompok"),
                "llm_input":    record.get("llm_input"),
                "ground_truth": record.get("ground_truth", {}),
                **agent_out,
            })

            eta = ((time.time() - t_start) / i) * (total - i)
            logger.info(
                f"[{i}/{total}] #{record.get('no','?')} | "
                f"codes={agent_out['predicted']['diagnosis_codes']} | "
                f"rag={agent_out['rag_context_used']} | "
                f"ETA {eta:.0f}s"
            )
            if i < total:
                time.sleep(delay_seconds)

        logger.info(f"Batch done: {total} records in {time.time()-t_start:.1f}s")
        return results

    # ── Private ───────────────────────────────────────────────────────────────

    def _call_with_retry(self, messages: list[dict], max_retries: int = 3) -> tuple:
        last_error = None
        for attempt in range(max_retries):
            try:
                raw, usage = self._call_llm(messages)
                return self._parse(raw), usage, raw, None
            except Exception as e:
                last_error = str(e)
                wait = 2 ** attempt * 3
                logger.warning(f"Attempt {attempt+1}/{max_retries}: {e} — retry in {wait}s")
                time.sleep(wait)
        logger.error(f"All retries failed: {last_error}")
        return {"diagnosis_codes": [], "diagnosis_descriptions": [], "coding_notes": "LLM_ERROR"}, {}, "", last_error

    def _call_llm(self, messages: list[dict]) -> tuple:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model_cfg["model"],
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content.strip(), {
            "input_tokens":  resp.usage.prompt_tokens     if resp.usage else 0,
            "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
            "latency_ms":    round((time.perf_counter() - t0) * 1000),
        }

    def _parse(self, raw: str) -> dict:
        text = raw.strip()

        # Strip markdown fences
        if "```" in text:
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
            text = re.sub(r"\s*```\s*$", "",    text, flags=re.MULTILINE)
            text = text.strip()

        # Try parse → fallback extract → fallback fix brackets
        for candidate in [text, (re.search(r"\{[\s\S]*\}", text) or type('', (), {'group': lambda s: ''})()).group()]:
            if not candidate:
                continue
            fixed = candidate + "]" * (candidate.count("[") - candidate.count("]")) \
                              + "}" * (candidate.count("{") - candidate.count("}"))
            try:
                p = json.loads(fixed)
                return {
                    "diagnosis_codes":        [str(c).strip().upper() for c in p.get("diagnosis_codes", []) if c],
                    "diagnosis_descriptions": [str(d).strip()         for d in p.get("diagnosis_descriptions", []) if d],
                    "coding_notes":           p.get("coding_notes", ""),
                }
            except json.JSONDecodeError:
                continue

        logger.warning(f"JSON parse failed: {raw[:200]!r}")
        return {"diagnosis_codes": [], "diagnosis_descriptions": [], "coding_notes": "PARSE_ERROR"}
"""
build_knowledge_base.py
=======================
Builds ChromaDB vector collections from PDF/CSV/TXT source documents.

Collections (defined in config.yaml):
  • icd10             — ICD-10 reference codes
  • bpjs_regulations  — BPJS Kesehatan national regulations
  • inacbg            — INA-CBG grouper manual & tariffs
  • hospital_sops     — RSUD Gunung Jati internal SOPs

Usage:
  # Build all collections
  python build_knowledge_base.py

  # Build specific collections only
  python build_knowledge_base.py --collections icd10 bpjs_regulations

  # Force rebuild (drops existing data)
  python build_knowledge_base.py --force-rebuild

  # Use a different embedding model (overrides config.yaml)
  python build_knowledge_base.py --embedding-model sentence-transformers/all-MiniLM-L6-v2

  # Dry run: show what would be processed without writing
  python build_knowledge_base.py --dry-run
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

# ── Lazy imports (checked at runtime with clear error messages) ────────────
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except ImportError:
    sys.exit("❌  chromadb not installed. Run: pip install chromadb")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    sys.exit("❌  sentence-transformers not installed. Run: pip install sentence-transformers")

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

try:
    import pypdf
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False


# =============================================================================
# CONFIG
# =============================================================================

def load_config(config_path: str = "config.yaml") -> dict:
    """Load and validate config.yaml.

    Resolution order:
      1. Exact path as given
      2. Relative to this script's directory
      3. Relative to current working directory
    """
    candidates = [
        Path(config_path),
        Path(__file__).parent / config_path,
        Path.cwd() / config_path,
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        tried = "\n    ".join(str(p.resolve()) for p in candidates)
        sys.exit(
            f"Config file not found. Tried:\n    {tried}\n"
            "Make sure config.yaml is in the same folder as this script."
        )

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        sys.exit(
            f"Config file parsed as empty: {path}\n"
            "Common causes: empty file, tab indentation, or YAML syntax error.\n"
            f"Debug: python -c \"import yaml; print(yaml.safe_load(open(str({path!r}))))\"" 
        )
    return cfg


def get_collection_chunking(cfg: dict, collection_name: str) -> dict:
    """Merge default chunking settings with per-collection overrides."""
    defaults = cfg["chunking"]["default"].copy()
    overrides = cfg["chunking"].get("per_collection", {}).get(collection_name, {})
    return {**defaults, **overrides}


# =============================================================================
# LOGGING
# =============================================================================

def setup_logging(log_level: str = "INFO", log_dir: str = "logs") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"kb_build_{timestamp}.log"

    fmt = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("KB_Builder")
    logger.info(f"Log file: {log_file}")
    return logger


# =============================================================================
# EMBEDDING MODEL
# =============================================================================

class EmbeddingModel:
    """
    Wraps SentenceTransformer with ChromaDB-compatible embedding function.
    Swap models by changing config.yaml → embedding.model_name.
    """

    def __init__(self, model_name: str, device: str = "auto",
                 batch_size: int = 32, normalize: bool = True,
                 logger: logging.Logger = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.logger = logger or logging.getLogger(__name__)

        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else \
                     "mps" if torch.backends.mps.is_available() else "cpu"

        self.device = device
        self.logger.info(f"Loading embedding model: {model_name!r} on {device}")
        t0 = time.time()
        self.model = SentenceTransformer(model_name, device=device)
        self.logger.info(f"Model loaded in {time.time() - t0:.1f}s")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, returns list of float vectors."""
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return vectors.tolist()

    # ChromaDB expects a callable that takes texts → list[list[float]]
    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        return self.embed(input)

    def name(self) -> str:
        """Required by ChromaDB >= 0.5 for custom embedding functions."""
        return f"custom-{self.model_name.replace('/', '-')}"

    @property
    def dimension(self) -> int:
        try:
            return self.model.get_embedding_dimension()
        except AttributeError:
            return self.model.get_sentence_embedding_dimension()


# =============================================================================
# TEXT EXTRACTION
# =============================================================================

@dataclass
class ExtractedDoc:
    file_path: str
    text: str
    metadata: dict = field(default_factory=dict)
    pages: int = 0


def _extract_pdf_pdfplumber(path: Path, extract_tables: bool = True) -> str:
    """Extract text (and optionally tables) from PDF using pdfplumber."""
    parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text:
                parts.append(page_text)
            if extract_tables:
                for table in page.extract_tables():
                    if table:
                        rows = [" | ".join(str(c) if c else "" for c in row) for row in table]
                        parts.append("\n".join(rows))
    return "\n\n".join(parts)


def _extract_pdf_pymupdf(path: Path) -> str:
    doc = fitz.open(str(path))
    return "\n\n".join(page.get_text() for page in doc)


def _extract_pdf_pypdf(path: Path) -> str:
    reader = pypdf.PdfReader(str(path))
    return "\n\n".join(
        page.extract_text() or "" for page in reader.pages
    )


def extract_pdf(path: Path, cfg: dict, logger: logging.Logger) -> ExtractedDoc:
    """Extract text from PDF using configured engine with fallback."""
    engine = cfg["pdf"]["engine"]
    fallback = cfg["pdf"]["fallback_engine"]
    extract_tables = cfg["pdf"]["extract_tables"]

    text = ""
    pages = 0
    tried = []

    for eng in [engine, fallback]:
        if eng in tried:
            continue
        tried.append(eng)
        try:
            if eng == "pdfplumber" and PDFPLUMBER_AVAILABLE:
                text = _extract_pdf_pdfplumber(path, extract_tables)
                with pdfplumber.open(path) as pdf:
                    pages = len(pdf.pages)
                break
            elif eng == "pymupdf" and PYMUPDF_AVAILABLE:
                text = _extract_pdf_pymupdf(path)
                doc = fitz.open(str(path))
                pages = doc.page_count
                break
            elif eng == "pypdf2" and PYPDF_AVAILABLE:
                text = _extract_pdf_pypdf(path)
                reader = pypdf.PdfReader(str(path))
                pages = len(reader.pages)
                break
            else:
                logger.warning(f"Engine {eng!r} not available, skipping.")
        except Exception as e:
            logger.warning(f"PDF extraction with {eng!r} failed for {path.name}: {e}")

    return ExtractedDoc(
        file_path=str(path),
        text=text,
        pages=pages,
        metadata={"source": path.name, "engine": tried[0] if tried else "none"},
    )


def extract_csv(path: Path) -> ExtractedDoc:
    """Convert CSV rows to text chunks: 'col1: val1 | col2: val2'."""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            line = " | ".join(f"{k}: {v}" for k, v in row.items() if v and v.strip())
            if line:
                rows.append(line)
    return ExtractedDoc(
        file_path=str(path),
        text="\n".join(rows),
        metadata={"source": path.name, "row_count": len(rows)},
    )


def extract_txt(path: Path) -> ExtractedDoc:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return ExtractedDoc(
        file_path=str(path),
        text=text,
        metadata={"source": path.name},
    )


def extract_docx(path: Path) -> ExtractedDoc:
    """Basic DOCX text extraction (requires python-docx)."""
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return ExtractedDoc(
            file_path=str(path),
            text=text,
            metadata={"source": path.name},
        )
    except ImportError:
        raise RuntimeError("python-docx not installed. Run: pip install python-docx")


def extract_document(path: Path, cfg: dict, logger: logging.Logger) -> ExtractedDoc | None:
    """Route to correct extractor based on file extension."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            return extract_pdf(path, cfg, logger)
        elif suffix == ".csv":
            return extract_csv(path)
        elif suffix in (".txt", ".md"):
            return extract_txt(path)
        elif suffix == ".docx":
            return extract_docx(path)
        else:
            logger.warning(f"Unsupported file type: {path.suffix} — {path.name}")
            return None
    except Exception as e:
        logger.error(f"Failed to extract {path.name}: {e}")
        return None


# =============================================================================
# CHUNKING
# =============================================================================

def _split_by_sentence(text: str) -> list[str]:
    """Naive sentence splitter for multilingual text (EN + ID)."""
    # Split on sentence-ending punctuation followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def _split_by_character(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fixed-size character sliding window."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def chunk_text(text: str, chunking_cfg: dict) -> list[str]:
    """
    Split text into overlapping chunks.
    Respects chunking.split_by, chunk_size, chunk_overlap, min_chunk_size.
    """
    chunk_size   = chunking_cfg["chunk_size"]
    overlap      = chunking_cfg["chunk_overlap"]
    split_by     = chunking_cfg["split_by"]
    min_size     = chunking_cfg["min_chunk_size"]

    text = text.strip()
    if not text:
        return []

    if split_by == "sentence":
        sentences = _split_by_sentence(text)
        chunks = []
        current = ""
        for sent in sentences:
            if len(current) + len(sent) + 1 <= chunk_size:
                current = (current + " " + sent).strip()
            else:
                if current:
                    chunks.append(current)
                # Start new chunk with overlap from previous
                overlap_text = current[-overlap:] if overlap and current else ""
                current = (overlap_text + " " + sent).strip()
        if current:
            chunks.append(current)
    elif split_by in ("character", "token"):
        chunks = _split_by_character(text, chunk_size, overlap)
    else:
        chunks = _split_by_character(text, chunk_size, overlap)

    # Filter too-short chunks
    return [c for c in chunks if len(c) >= min_size]


# =============================================================================
# ID & METADATA HELPERS
# =============================================================================

def stable_chunk_id(file_path: str, chunk_index: int) -> str:
    """Deterministic, collision-resistant chunk ID."""
    raw = f"{file_path}::{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def build_chunk_metadata(doc: ExtractedDoc, chunk_index: int,
                         total_chunks: int, collection_name: str) -> dict:
    return {
        "source_file": doc.file_path,
        "source_name": Path(doc.file_path).name,
        "collection": collection_name,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "pages": doc.pages,
        **doc.metadata,
    }


# =============================================================================
# CHROMADB CLIENT
# =============================================================================

def get_chroma_client(kb_dir: str) -> chromadb.ClientAPI:
    Path(kb_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(kb_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_or_create_collection(client: chromadb.ClientAPI, name: str,
                              distance_metric: str,
                              embedding_fn,
                              force_rebuild: bool,
                              logger: logging.Logger):
    """Get existing collection or create new one. Drops if force_rebuild=True."""
    existing = [c.name for c in client.list_collections()]

    if name in existing and force_rebuild:
        logger.warning(f"force_rebuild=True — dropping collection: {name!r}")
        client.delete_collection(name)
        existing.remove(name)

    metadata = {"hnsw:space": distance_metric}

    if name not in existing:
        logger.info(f"Creating new collection: {name!r} (metric={distance_metric})")
        return client.create_collection(
            name=name,
            embedding_function=embedding_fn,
            metadata=metadata,
        )
    else:
        logger.info(f"Using existing collection: {name!r}")
        return client.get_collection(name=name, embedding_function=embedding_fn)


# =============================================================================
# CORE BUILD FUNCTION
# =============================================================================

def build_collection(
    collection_name: str,
    collection_cfg: dict,
    cfg: dict,
    client: chromadb.ClientAPI,
    embedding_fn: EmbeddingModel,
    force_rebuild: bool,
    dry_run: bool,
    logger: logging.Logger,
) -> dict:
    """
    Full pipeline for one collection:
      discover → extract → chunk → embed → upsert → report
    """
    report = {
        "collection": collection_name,
        "status": "pending",
        "files_found": 0,
        "files_processed": 0,
        "files_failed": 0,
        "chunks_total": 0,
        "chunks_upserted": 0,
        "duration_seconds": 0.0,
        "errors": [],
    }
    t_start = time.time()

    source_dir = Path(cfg["paths"]["data_dir"]).parent / collection_cfg["source_dir"]
    # Also support relative paths from project root
    if not source_dir.exists():
        source_dir = Path(collection_cfg["source_dir"])

    extensions = collection_cfg.get("source_extensions", [".pdf", ".txt"])
    distance_metric = collection_cfg.get("distance_metric", "cosine")
    chunking_cfg = get_collection_chunking(cfg, collection_name)

    logger.info(f"{'='*60}")
    logger.info(f"Collection: {collection_name!r}")
    logger.info(f"Source dir: {source_dir}")
    logger.info(f"Chunking:   {chunking_cfg}")

    # ── Discover files ──────────────────────────────────────────────────────
    if not source_dir.exists():
        logger.warning(f"Source dir not found: {source_dir}  — creating empty placeholder.")
        source_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for ext in extensions:
        files.extend(source_dir.rglob(f"*{ext}"))
    files = sorted(set(files))
    report["files_found"] = len(files)

    if not files:
        logger.warning(f"No source files found in {source_dir} — collection will be empty.")
        report["status"] = "empty"
        report["duration_seconds"] = round(time.time() - t_start, 2)
        return report

    logger.info(f"Found {len(files)} file(s) to process.")

    if dry_run:
        logger.info("[DRY RUN] Would process files:")
        for f in files:
            logger.info(f"  {f}")
        report["status"] = "dry_run"
        report["duration_seconds"] = round(time.time() - t_start, 2)
        return report

    # ── Get/create ChromaDB collection ──────────────────────────────────────
    chroma_col = get_or_create_collection(
        client, collection_name, distance_metric,
        embedding_fn, force_rebuild, logger
    )

    # Track already-indexed chunk IDs to skip re-embedding
    existing_ids = set(chroma_col.get()["ids"]) if not force_rebuild else set()
    logger.info(f"Existing chunks in collection: {len(existing_ids)}")

    # ── Process each file ───────────────────────────────────────────────────
    batch_ids, batch_docs, batch_metas = [], [], []
    BATCH_SIZE = 128

    def flush_batch():
        if not batch_ids:
            return
        chroma_col.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
        )
        report["chunks_upserted"] += len(batch_ids)
        batch_ids.clear()
        batch_docs.clear()
        batch_metas.clear()

    for file_path in files:
        logger.info(f"  Processing: {file_path.name}")
        doc = extract_document(file_path, cfg, logger)

        if doc is None or not doc.text.strip():
            logger.warning(f"  ⚠ Skipping {file_path.name} — no text extracted.")
            report["files_failed"] += 1
            report["errors"].append(f"No text: {file_path.name}")
            continue

        chunks = chunk_text(doc.text, chunking_cfg)
        report["chunks_total"] += len(chunks)
        logger.info(f"    → {len(chunks)} chunks from {doc.pages} pages")

        for i, chunk in enumerate(chunks):
            chunk_id = stable_chunk_id(str(file_path), i)
            if chunk_id in existing_ids:
                continue  # Already indexed — skip

            meta = build_chunk_metadata(doc, i, len(chunks), collection_name)
            batch_ids.append(chunk_id)
            batch_docs.append(chunk)
            batch_metas.append(meta)

            if len(batch_ids) >= BATCH_SIZE:
                flush_batch()

        report["files_processed"] += 1

    flush_batch()  # Final flush

    report["status"] = "success"
    report["duration_seconds"] = round(time.time() - t_start, 2)
    logger.info(
        f"✅  {collection_name}: {report['files_processed']} files, "
        f"{report['chunks_upserted']} chunks upserted "
        f"({report['duration_seconds']}s)"
    )
    return report


# =============================================================================
# SMOKE TEST (post-build verification)
# =============================================================================

def smoke_test(
    collection_name: str,
    client: chromadb.ClientAPI,
    embedding_fn: EmbeddingModel,
    cfg: dict,
    logger: logging.Logger,
) -> dict:
    """Run a quick retrieval test after building to verify the collection works."""
    query = cfg["build"]["smoke_test_queries"].get(collection_name, "health insurance claim")
    top_k = cfg["retrieval"]["top_k"]

    try:
        col = client.get_collection(name=collection_name, embedding_function=embedding_fn)
        results = col.query(query_texts=[query], n_results=min(top_k, col.count()))
        docs = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]

        logger.info(f"  Smoke test query: {query!r}")
        logger.info(f"  → {len(docs)} results returned")
        for i, (d, dist) in enumerate(zip(docs, distances)):
            logger.info(f"    [{i+1}] score={1-dist:.3f} | {d[:80]}…")

        return {"status": "passed", "query": query, "results": len(docs)}
    except Exception as e:
        logger.error(f"  Smoke test FAILED for {collection_name}: {e}")
        return {"status": "failed", "error": str(e)}


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build ChromaDB knowledge base for BPJS Agentic AI system"
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml (default: config.yaml)"
    )
    parser.add_argument(
        "--collections", nargs="+", default=None,
        help="Which collections to build (default: all defined in config)"
    )
    parser.add_argument(
        "--force-rebuild", action="store_true",
        help="Drop and rebuild collections from scratch"
    )
    parser.add_argument(
        "--embedding-model", default=None,
        help="Override embedding model (e.g. sentence-transformers/all-MiniLM-L6-v2)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be processed without writing anything"
    )
    parser.add_argument(
        "--no-smoke-test", action="store_true",
        help="Skip smoke test after build"
    )
    args = parser.parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.force_rebuild:
        cfg["build"]["force_rebuild"] = True
    if args.embedding_model:
        cfg["embedding"]["model_name"] = args.embedding_model

    # ── Logging ──────────────────────────────────────────────────────────────
    logger = setup_logging(cfg["project"]["log_level"], cfg["paths"]["logs_dir"])
    logger.info("="*60)
    logger.info("BPJS Agentic AI — Knowledge Base Builder")
    logger.info(f"Config: {args.config}")
    logger.info(f"Embedding model: {cfg['embedding']['model_name']}")
    logger.info(f"ChromaDB path: {cfg['paths']['kb_dir']}")
    logger.info(f"Force rebuild: {cfg['build']['force_rebuild']}")
    logger.info(f"Dry run: {args.dry_run}")
    logger.info("="*60)

    # ── Create output dirs ───────────────────────────────────────────────────
    for dir_key in ["kb_dir", "results_dir", "logs_dir"]:
        Path(cfg["paths"][dir_key]).mkdir(parents=True, exist_ok=True)

    # ── Embedding model ───────────────────────────────────────────────────────
    emb_cfg = cfg["embedding"]
    embedding_fn = EmbeddingModel(
        model_name=emb_cfg["model_name"],
        device=emb_cfg["device"],
        batch_size=emb_cfg["batch_size"],
        normalize=emb_cfg["normalize_embeddings"],
        logger=logger,
    )
    logger.info(f"Embedding dimension: {embedding_fn.dimension}")

    # ── ChromaDB client ───────────────────────────────────────────────────────
    client = get_chroma_client(cfg["paths"]["kb_dir"])

    # ── Determine which collections to build ─────────────────────────────────
    all_collections = cfg["collections"]
    target_collections = args.collections or list(all_collections.keys())

    unknown = [c for c in target_collections if c not in all_collections]
    if unknown:
        logger.error(f"Unknown collection(s): {unknown}. Available: {list(all_collections.keys())}")
        sys.exit(1)

    # ── Build each collection ─────────────────────────────────────────────────
    build_reports = {}
    for col_name in target_collections:
        col_cfg = all_collections[col_name]
        report = build_collection(
            collection_name=col_name,
            collection_cfg=col_cfg,
            cfg=cfg,
            client=client,
            embedding_fn=embedding_fn,
            force_rebuild=cfg["build"]["force_rebuild"],
            dry_run=args.dry_run,
            logger=logger,
        )
        build_reports[col_name] = report

        # Smoke test
        if (
            cfg["build"]["verify_after_build"]
            and not args.no_smoke_test
            and not args.dry_run
            and report["status"] == "success"
        ):
            logger.info(f"Running smoke test for {col_name!r}…")
            smoke_result = smoke_test(col_name, client, embedding_fn, cfg, logger)
            build_reports[col_name]["smoke_test"] = smoke_result

    # ── Final summary ─────────────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("BUILD SUMMARY")
    logger.info("="*60)
    total_chunks = 0
    for col_name, rep in build_reports.items():
        status_icon = "✅" if rep["status"] == "success" else \
                      "⚠️ " if rep["status"] == "empty" else "❌"
        logger.info(
            f"{status_icon} {col_name:<22} | "
            f"files={rep['files_processed']}/{rep['files_found']} | "
            f"chunks={rep['chunks_upserted']} | "
            f"{rep['duration_seconds']}s"
        )
        total_chunks += rep.get("chunks_upserted", 0)
    logger.info(f"\nTotal chunks indexed: {total_chunks}")

    # ── Save build report ─────────────────────────────────────────────────────
    if cfg["build"]["save_build_report"] and not args.dry_run:
        report_data = {
            "build_timestamp": datetime.now().isoformat(),
            "embedding_model": cfg["embedding"]["model_name"],
            "embedding_dimension": embedding_fn.dimension,
            "chromadb_path": cfg["paths"]["kb_dir"],
            "collections": build_reports,
        }
        report_path = Path(cfg["build"]["build_report_path"])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        logger.info(f"\nBuild report saved: {report_path}")

    # ── List all collections in ChromaDB ─────────────────────────────────────
    if not args.dry_run:
        existing_cols = client.list_collections()
        logger.info(f"\nAll collections in ChromaDB ({len(existing_cols)}):")
        for col in existing_cols:
            count = client.get_collection(col.name).count()
            logger.info(f"  • {col.name:<25} ({count} chunks)")

    logger.info("\n✅  Knowledge base build complete.")


if __name__ == "__main__":
    main()
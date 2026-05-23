"""
test_retrieval.py
=================
Testing tool for the ChromaDB knowledge base.

Modes:
  interactive  — REPL: ketik query, lihat hasil langsung
  batch        — jalankan predefined queries, simpan hasil ke JSON
  benchmark    — ukur latency per collection
  inspect      — lihat stats & sample chunks

Usage:
  python test_retrieval.py
  python test_retrieval.py --collection icd10
  python test_retrieval.py --mode batch
  python test_retrieval.py --mode benchmark
  python test_retrieval.py --mode inspect
  python test_retrieval.py --top-k 10
  python test_retrieval.py --embedding-model sentence-transformers/all-MiniLM-L6-v2
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from textwrap import shorten

import yaml

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
except ImportError:
    sys.exit("chromadb not installed. Run: pip install chromadb")


# =============================================================================
# CONFIG & LOGGING
# =============================================================================

def load_config(config_path: str = "config.yaml") -> dict:
    candidates = [
        Path(config_path),
        Path(__file__).parent / config_path,
        Path.cwd() / config_path,
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        tried = "\n    ".join(str(p.resolve()) for p in candidates)
        sys.exit(f"config.yaml not found. Tried:\n    {tried}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        sys.exit(f"config.yaml parsed as empty: {path}")
    return cfg


def setup_logging(level: str = "INFO") -> logging.Logger:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("KB_Test")


def make_embedding_fn(model_name: str, device: str = "auto"):
    """ChromaDB-compatible embedding function via built-in SentenceTransformer wrapper."""
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else \
                     "mps" if torch.backends.mps.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    return SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        device=device,
        normalize_embeddings=True,
    )


# =============================================================================
# RETRIEVER
# =============================================================================

class KnowledgeBaseRetriever:

    def __init__(self, cfg, embedding_fn, logger):
        self.cfg = cfg
        self.embedding_fn = embedding_fn
        self.logger = logger
        self.client = chromadb.PersistentClient(
            path=str(cfg["paths"]["kb_dir"]),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._cache = {}

    def list_collections(self):
        return [c.name for c in self.client.list_collections()]

    def _get_collection(self, name):
        if name not in self._cache:
            try:
                self._cache[name] = self.client.get_collection(
                    name=name,
                    embedding_function=self.embedding_fn,
                )
            except Exception as e:
                raise ValueError(f"Collection '{name}' not found: {e}")
        return self._cache[name]

    def collection_count(self, name):
        try:
            return self._get_collection(name).count()
        except Exception:
            return 0

    def query(self, query_text, collection_name, top_k=None, score_threshold=None):
        top_k = top_k or self.cfg["retrieval"]["top_k"]
        score_threshold = score_threshold if score_threshold is not None \
                          else self.cfg["retrieval"]["score_threshold"]

        col = self._get_collection(collection_name)
        count = col.count()
        if count == 0:
            self.logger.warning(f"Collection '{collection_name}' is empty.")
            return []

        t0 = time.perf_counter()
        raw = col.query(
            query_texts=[query_text],
            n_results=min(top_k, count),
            include=["documents", "distances", "metadatas"],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        ids       = raw.get("ids", [[]])[0]
        docs      = raw.get("documents", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        metas     = raw.get("metadatas", [[]])[0]

        results = []
        for rank, (cid, doc, dist, meta) in enumerate(
            zip(ids, docs, distances, metas), start=1
        ):
            score = round(1.0 - dist, 4)
            if score < score_threshold:
                continue
            results.append({
                "rank": rank,
                "score": score,
                "text": doc,
                "metadata": meta or {},
                "latency_ms": latency_ms,
            })
        return results

    def collection_stats(self, name):
        try:
            col = self._get_collection(name)
            count = col.count()
            if count == 0:
                return {"name": name, "count": 0, "sample": []}
            raw = col.get(limit=5, include=["documents", "metadatas"])
            sample = [
                {
                    "id": sid,
                    "preview": shorten(doc, 120, placeholder="..."),
                    "metadata": meta,
                }
                for sid, doc, meta in zip(
                    raw["ids"], raw["documents"], raw["metadatas"]
                )
            ]
            return {"name": name, "count": count, "sample": sample}
        except Exception as e:
            return {"name": name, "error": str(e)}


# =============================================================================
# DISPLAY
# =============================================================================

DIVIDER = "-" * 68
G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; C = "\033[96m"
B = "\033[1m";  D = "\033[2m";  RESET = "\033[0m"


def print_results(query, collection, results):
    print(f"\n{DIVIDER}")
    print(f"{C}{B}Collection:{RESET} {collection}  |  {C}{B}Query:{RESET} {query!r}")
    print(f"{C}{B}Results:{RESET} {len(results)}")
    if not results:
        print(f"  {R}No results above score threshold.{RESET}")
        return
    for r in results:
        color = G if r["score"] >= 0.6 else Y if r["score"] >= 0.4 else R
        print(f"\n  {B}[{r['rank']}]{RESET} score={color}{r['score']:.3f}{RESET}"
              f"  {D}{r['latency_ms']}ms{RESET}")
        text = r["text"]
        print(f"  {text[:400]}{'...' if len(text) > 400 else ''}")
        src  = r["metadata"].get("source_name", r["metadata"].get("source", "?"))
        cidx = r["metadata"].get("chunk_index", "?")
        tot  = r["metadata"].get("total_chunks", "?")
        print(f"  {D}source: {src}  chunk: {cidx}/{tot}{RESET}")
    print()


# =============================================================================
# MODES
# =============================================================================

def mode_interactive(retriever, cfg, model_name, target_collection, top_k):
    available = retriever.list_collections()
    if not available:
        print(f"{R}No collections found. Run build_knowledge_base.py first.{RESET}")
        return

    print(f"\n{'='*60}")
    print("BPJS Knowledge Base — Interactive Retrieval")
    print(f"{'='*60}")
    print(f"Embedding model : {model_name}")
    print(f"Collections     : {', '.join(available)}")
    print(f"Top-k           : {top_k}")
    print(f"\nCommands: :use <collection>  :list  :stats  :top <n>  :all <query>  :quit\n")

    current = target_collection or available[0]
    print(f"Active: {C}{current}{RESET}\n")

    while True:
        try:
            user_input = input(f"({current}) > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.startswith(":"):
            parts = user_input[1:].lower().split()
            cmd = parts[0] if parts else ""

            if cmd in ("quit", "exit", "q"):
                print("Bye!")
                break
            elif cmd == "list":
                for col in available:
                    n = retriever.collection_count(col)
                    mark = " <- active" if col == current else ""
                    print(f"  {col:<25} ({n} chunks){mark}")
            elif cmd == "use" and len(parts) > 1:
                if parts[1] in available:
                    current = parts[1]
                    print(f"Switched to: {C}{current}{RESET}")
                else:
                    print(f"{R}Unknown: {parts[1]}{RESET}")
            elif cmd == "stats":
                col_name = parts[1] if len(parts) > 1 else current
                stats = retriever.collection_stats(col_name)
                print(f"\n{col_name}: {stats.get('count', 'N/A')} chunks")
                for s in stats.get("sample", []):
                    print(f"  {s['preview']}")
            elif cmd == "top" and len(parts) > 1:
                try:
                    top_k = int(parts[1])
                    print(f"top-k = {top_k}")
                except ValueError:
                    print(f"{R}Invalid number{RESET}")
            elif cmd == "all" and len(parts) > 1:
                q = " ".join(parts[1:])
                for col in available:
                    results = retriever.query(q, col, top_k=top_k)
                    print_results(q, col, results)
            else:
                print("Commands: :use <col>  :list  :stats  :top <n>  :all <query>  :quit")
        else:
            results = retriever.query(user_input, current, top_k=top_k)
            print_results(user_input, current, results)


DEFAULT_QUERIES = [
    {"collection": "icd10",            "query": "coronary artery disease atherosclerosis"},
    {"collection": "icd10",            "query": "hypertensive heart disease without failure"},
    {"collection": "icd10",            "query": "chronic heart failure NYHA"},
    {"collection": "icd10",            "query": "atrial fibrillation"},
    {"collection": "bpjs_regulations", "query": "syarat pengajuan klaim rawat jalan BPJS"},
    {"collection": "bpjs_regulations", "query": "prosedur verifikasi klaim pelayanan kesehatan"},
    {"collection": "inacbg",           "query": "tarif INA-CBG penyakit jantung koroner"},
    {"collection": "inacbg",           "query": "grouping INA-CBG rawat jalan tingkat lanjut"},
    {"collection": "hospital_sops",    "query": "SOP pengajuan klaim BPJS poli jantung"},
]


def mode_batch(retriever, cfg, queries_file, top_k, output_path, logger):
    available = retriever.list_collections()

    if queries_file and Path(queries_file).exists():
        with open(queries_file, "r", encoding="utf-8") as f:
            queries = json.load(f)
    else:
        queries = [q for q in DEFAULT_QUERIES if q["collection"] in available]
        logger.info(f"Using {len(queries)} default queries.")

    out = {
        "timestamp": datetime.now().isoformat(),
        "embedding_model": cfg["embedding"]["model_name"],
        "top_k": top_k,
        "queries": [],
    }

    for i, q in enumerate(queries, 1):
        col, text = q.get("collection"), q.get("query")
        if not col or not text or col not in available:
            continue
        results = retriever.query(text, col, top_k=top_k)
        top_score = results[0]["score"] if results else None
        out["queries"].append({
            "id": i, "collection": col, "query": text,
            "n_results": len(results), "top_score": top_score,
            "results": results,
        })
        score_str = f"{top_score:.3f}" if top_score is not None else "  -  "
        print(f"  [{i:>2}] {col:<22} top={score_str}  n={len(results)}  {text[:50]}")

    scores = [q["top_score"] for q in out["queries"] if q["top_score"] is not None]
    out["summary"] = {
        "total_queries": len(out["queries"]),
        "avg_top_score": round(sum(scores) / len(scores), 4) if scores else None,
        "no_results": sum(1 for q in out["queries"] if q["n_results"] == 0),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {output_path}")
    print(f"Avg top score: {out['summary']['avg_top_score']}")


def mode_benchmark(retriever, cfg, top_k, n_repeats=5):
    available = retriever.list_collections()
    queries = ["coronary artery disease", "klaim BPJS rawat jalan",
               "tarif INA-CBG jantung", "prosedur poli jantung"]
    print(f"\nBenchmark — Retrieval Latency ({n_repeats} repeats)\n")
    for col in available:
        latencies = []
        for q in queries:
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                retriever.query(q, col, top_k=top_k)
                latencies.append((time.perf_counter() - t0) * 1000)
        avg = sum(latencies) / len(latencies)
        p95 = sorted(latencies)[int(len(latencies) * 0.95)]
        count = retriever.collection_count(col)
        print(f"  {col:<22} chunks={count:<6} avg={avg:.1f}ms  p95={p95:.1f}ms")


def mode_inspect(retriever, target_collection):
    available = retriever.list_collections()
    if not available:
        print("No collections found.")
        return
    targets = [target_collection] if target_collection else available
    print(f"\nCollection Inspection\n{DIVIDER}")
    for name in targets:
        if name not in available:
            print(f"Not found: {name}")
            continue
        stats = retriever.collection_stats(name)
        print(f"\n{C}{name}{RESET}  ({stats.get('count', 0)} chunks)")
        if "error" in stats:
            print(f"  {R}{stats['error']}{RESET}")
            continue
        for s in stats.get("sample", []):
            print(f"  {s['preview']}")
            meta = s.get("metadata", {})
            print(f"  {D}source={meta.get('source_name','?')} "
                  f"chunk={meta.get('chunk_index','?')}/{meta.get('total_chunks','?')}{RESET}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Test BPJS ChromaDB knowledge base")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["interactive", "batch", "benchmark", "inspect"],
                        default="interactive")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--queries-file", default=None)
    parser.add_argument("--output", default="results/retrieval_test_results.json")
    parser.add_argument("--benchmark-repeats", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging(cfg["project"]["log_level"])

    model_name = args.embedding_model or cfg["embedding"]["model_name"]
    device     = cfg["embedding"]["device"]
    top_k      = args.top_k or cfg["retrieval"]["top_k"]

    logger.info(f"Loading embedding model: {model_name!r}")
    embedding_fn = make_embedding_fn(model_name, device)
    logger.info("Model loaded.")

    retriever = KnowledgeBaseRetriever(cfg, embedding_fn, logger)

    if args.mode == "interactive":
        mode_interactive(retriever, cfg, model_name, args.collection, top_k)
    elif args.mode == "batch":
        mode_batch(retriever, cfg, args.queries_file, top_k, args.output, logger)
    elif args.mode == "benchmark":
        mode_benchmark(retriever, cfg, top_k, args.benchmark_repeats)
    elif args.mode == "inspect":
        mode_inspect(retriever, args.collection)


if __name__ == "__main__":
    main()
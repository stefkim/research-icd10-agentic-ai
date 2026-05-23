"""
run_icd10.py
============
Runner script untuk ICD-10 Coding Agent.

Modes:
  infer      — run satu model, simpan results
  evaluate   — evaluate results yang sudah ada
  benchmark  — jalankan & compare beberapa model sekaligus

Usage:
  # Infer dengan model default (dari config.yaml)
  python run_icd10.py --mode infer --input data/cppt_test_set.json

  # Infer dengan model spesifik
  python run_icd10.py --mode infer --model gemma-4 --input data/cppt_test_set.json

  # Infer + evaluate sekaligus
  python run_icd10.py --mode infer --model qwen-3.5 --evaluate

  # Benchmark: compare 3 model sekaligus
  python run_icd10.py --mode benchmark --models gemma-4 qwen-3.5 kimi-k2.5
  
  python run_icd10.py --mode benchmark --models gemma-4 qwen-3.5 deepseek-v3.2 --input data/cppt_labeled.json

  # Evaluate results yang sudah ada
  python run_icd10.py --mode evaluate --results results/icd10_gemma4.json

  # Dry run: lihat prompt tanpa call LLM
  python run_icd10.py --mode infer --model gemma-4 --dry-run --limit 2

  # List semua model yang tersedia
  python run_icd10.py --list-models
"""

import argparse
import os

# Load .env file jika ada (opsional, tidak error kalau tidak ada)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv tidak wajib, bisa pakai export manual


# HF_HUB_OFFLINE: set "1" hanya jika model sudah ter-cache lokal
# Default "0" = izinkan download jika belum ada cache
os.environ.setdefault("HF_HUB_OFFLINE", "0")
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml


# Suppress verbose HTTP logs dari httpx dan sentence_transformers
# (muncul saat SentenceTransformer cek HuggingFace setiap init)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
# =============================================================================
# BOOTSTRAP
# =============================================================================

def load_config(config_path: str = "config.yaml") -> dict:
    candidates = [
        Path(config_path),
        Path(__file__).parent / config_path,
        Path.cwd() / config_path,
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        sys.exit(f"config.yaml not found. Put it in the same folder as this script.")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        sys.exit("config.yaml is empty or invalid.")
    return cfg


def setup_logging(cfg: dict) -> logging.Logger:
    Path(cfg["paths"]["logs_dir"]).mkdir(parents=True, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    fmt = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
    logging.basicConfig(
        level=getattr(logging, cfg["project"]["log_level"], logging.INFO),
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                Path(cfg["paths"]["logs_dir"]) / f"icd10_run_{ts}.log",
                encoding="utf-8",
            ),
        ],
    )
    return logging.getLogger("ICD10_Runner")


def load_records(input_path: str, logger: logging.Logger) -> list[dict]:
    candidates = [
        Path(input_path),
        Path(__file__).parent / input_path,
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    logger.info(f"Loaded {len(records)} records from {path}")
    return records


def save_results(results: list[dict], output_path: str, logger: logging.Logger):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved → {path}")


# =============================================================================
# MODES
# =============================================================================

def mode_infer(args, cfg, logger):
    """Run inference with a single model."""
    from agents.icd10_coder import ICD10CodingAgent, build_messages
    from agents.document_finder import DocumentFinderAgent

    # Accept --model (singular) or first of --models, then fall back to config default
    model_alias = (
        args.model
        or (args.models[0] if args.models else None)
        or cfg["agents"]["icd10_coder"].get("default_model", "claude-sonnet")
    )
    records = load_records(args.input, logger)

    if args.dry_run:
        limit = args.limit or 3
        print(f"\n{'='*60}")
        print(f"DRY RUN — model={model_alias} | showing {limit} prompts")
        print("="*60)
        for record in records[:limit]:
            messages = build_messages(
                record,
                max_codes=cfg["agents"]["icd10_coder"].get("max_codes_per_patient", 6)
            )
            print(f"\n--- Record #{record.get('no')} ---")
            for m in messages:
                print(f"[{m['role'].upper()}]\n{m['content']}\n")
        return

    # ── Init Document Finder Agent ───────────────────────────────────────────
    finder = None
    if not args.no_rag:
        try:
            # DocumentFinderAgent pakai model yang sama dengan ICD10CodingAgent
            finder = DocumentFinderAgent(cfg, model_alias=model_alias)
            logger.info(f"DocumentFinderAgent ready | model={model_alias}")
        except EnvironmentError as e:
            logger.warning(f"DocumentFinderAgent: {e} — running WITHOUT RAG")
        except Exception as e:
            logger.warning(
                f"DocumentFinderAgent init failed: {e}\n"
                f"  Kemungkinan penyebab:\n"
                f"  1. Tidak ada koneksi internet (embedding model belum ter-cache)\n"
                f"  2. ChromaDB belum di-build (jalankan build_knowledge_base.py)\n"
                f"  → Running WITHOUT RAG"
            )
    else:
        logger.info("RAG disabled via --no-rag flag")

    # ── Init ICD-10 Coding Agent ─────────────────────────────────────────────
    agent   = ICD10CodingAgent(cfg, model_alias=model_alias, retriever=finder)
    results = agent.run_batch(records, delay_seconds=0.5, limit=args.limit)

    out_path = args.output or f"results/icd10_{model_alias.replace('-','_')}.json"
    save_results(results, out_path, logger)

    if args.evaluate:
        _run_evaluation(results, model_alias, cfg, logger,
                        eval_out=out_path.replace(".json", "_eval.json"))


def mode_evaluate(args, cfg, logger):
    """Evaluate existing results file."""
    from evaluators.icd10_evaluator import ICD10Evaluator

    res_path = Path(args.results)
    if not res_path.exists():
        sys.exit(f"Results file not found: {args.results}")
    with open(res_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    logger.info(f"Loaded {len(results)} results from {res_path}")

    run_label = results[0].get("model_alias", res_path.stem) if results else res_path.stem
    _run_evaluation(results, run_label, cfg, logger,
                    eval_out=args.eval_out or str(res_path).replace(".json", "_eval.json"))


def mode_benchmark(args, cfg, logger):
    """Run multiple models and compare results."""
    from agents.icd10_coder import ICD10CodingAgent
    from agents.document_finder import DocumentFinderAgent
    from evaluators.icd10_evaluator import ICD10Evaluator, compare_runs

    models  = args.models
    records = load_records(args.input, logger)

    logger.info(f"Benchmark: {len(models)} models × {args.limit or len(records)} records")
    logger.info(f"Models: {models}")

    evaluator  = ICD10Evaluator(cfg)
    all_results = {}
    all_reports = {}

    for model_alias in models:
        logger.info(f"\n{'─'*50}")
        logger.info(f"Running model: {model_alias}")
        logger.info(f"{'─'*50}")

        try:
            # Init Document Finder untuk RAG
            finder = None
            if not getattr(args, 'no_rag', False):
                try:
                    # DocumentFinderAgent pakai model yang sama dengan ICD10CodingAgent
                    finder = DocumentFinderAgent(cfg, model_alias=model_alias)
                except Exception as e:
                    logger.warning(f"DocumentFinderAgent init failed: {e} — no RAG")
            agent   = ICD10CodingAgent(cfg, model_alias=model_alias, retriever=finder)
            results = agent.run_batch(records, delay_seconds=0.5, limit=args.limit)

            out_path = f"results/icd10_{model_alias.replace('-','_')}.json"
            save_results(results, out_path, logger)
            all_results[model_alias] = results

            report = evaluator.evaluate(results, run_label=model_alias)
            evaluator.print_report(report, show_samples=2)

            eval_path = out_path.replace(".json", "_eval.json")
            evaluator.save_report(report, eval_path)
            all_reports[model_alias] = report

        except EnvironmentError as e:
            logger.error(f"Skipping {model_alias}: {e}")
            continue
        except Exception as e:
            logger.error(f"Failed {model_alias}: {e}", exc_info=True)
            continue

    if len(all_reports) > 1:
        comparison = compare_runs(all_reports)
        comp_path  = args.comparison_out or "results/icd10_benchmark_comparison.json"
        Path(comp_path).parent.mkdir(parents=True, exist_ok=True)
        # Save without per_record (too large) for comparison file
        slim = {k: {**v, "per_record": []} for k, v in comparison["reports"].items()}
        comparison_slim = {**comparison, "reports": slim}
        with open(comp_path, "w", encoding="utf-8") as f:
            json.dump(comparison_slim, f, indent=2, ensure_ascii=False)
        logger.info(f"Comparison saved → {comp_path}")
    elif len(all_reports) == 1:
        logger.warning("Only 1 model succeeded — no comparison generated.")
    else:
        logger.error("No models succeeded.")


# =============================================================================
# HELPER
# =============================================================================

def _run_evaluation(results, run_label, cfg, logger, eval_out):
    from evaluators.icd10_evaluator import ICD10Evaluator
    evaluator = ICD10Evaluator(cfg)
    report    = evaluator.evaluate(results, run_label=run_label)
    evaluator.print_report(report)
    evaluator.save_report(report, eval_out)
    logger.info(f"Evaluation report → {eval_out}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ICD-10 Coding Agent Runner — BPJS Agentic AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["infer", "evaluate", "benchmark"],
                        default="infer")

    # Infer args
    parser.add_argument("--model",  default=None,
                        help="Model alias (e.g. gemma-4, qwen-3.5, kimi-k2.5, claude-sonnet)")
    parser.add_argument("--input",  default="data/cppt_test_set.json")
    parser.add_argument("--output", default=None,
                        help="Output path for inference results JSON")
    parser.add_argument("--evaluate", action="store_true",
                        help="Run evaluation after inference")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print prompts without calling LLM")
    parser.add_argument("--no-rag", action="store_true",
                        help="Disable Document Finder RAG (run ICD-10 coder standalone)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable DEBUG logging to see full LLM response diagnostics")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N records")

    # Evaluate args
    parser.add_argument("--results", default=None,
                        help="Existing results JSON file (for --mode evaluate)")
    parser.add_argument("--eval-out", default=None,
                        help="Output path for evaluation report")

    # Benchmark args
    parser.add_argument("--models", nargs="+", default=["gemma-4", "qwen-3.5", "kimi-k2.5"],
                        help="Models to benchmark (space-separated aliases)")
    parser.add_argument("--comparison-out", default=None,
                        help="Output path for benchmark comparison JSON")

    # Info
    parser.add_argument("--list-models", action="store_true",
                        help="List all available model aliases and exit")

    args = parser.parse_args()

    if args.list_models:
        cfg = load_config(args.config)
        registry = cfg.get("llm", {}).get("models", {})
        print("\nAvailable model aliases (from config.yaml → llm.models):")
        print(f"  {'Alias':<18} {'Model':<45} {'Env Var'}")
        print(f"  {'-'*18} {'-'*45} {'-'*25}")
        for alias, conf in registry.items():
            env_set = "✅ set" if os.environ.get(conf['api_key_env']) else "❌ not set"
            print(f"  {alias:<18} {conf['model']:<45} {conf['api_key_env']} ({env_set})")
        return

    cfg    = load_config(args.config)
    if args.debug:
        cfg["project"]["log_level"] = "DEBUG"
    logger = setup_logging(cfg)
    Path(cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)

    logger.info(f"Mode: {args.mode}")

    if args.mode == "infer":
        mode_infer(args, cfg, logger)
    elif args.mode == "evaluate":
        mode_evaluate(args, cfg, logger)
    elif args.mode == "benchmark":
        mode_benchmark(args, cfg, logger)


if __name__ == "__main__":
    main()
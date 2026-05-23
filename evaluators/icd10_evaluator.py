"""
evaluators/icd10_evaluator.py
==============================
Evaluator untuk ICD-10 Coding Agent.

Metrics:
  1. CCR  — Coding Concordance Rate (exact / partial / any match)
  2. BLEU-4  — n-gram overlap pada code sequence, normalized 0-1
  3. Semantic Similarity — cosine similarity pada embeddings deskripsi

Design:
  - Sepenuhnya terpisah dari agent (tidak import dari agents/)
  - Input: list of result dicts dari ICD10CodingAgent.run_batch()
  - Output: structured evaluation report dict (bisa langsung di-JSON-kan)
  - Bisa dipakai untuk compare MULTIPLE model runs sekaligus

Usage (standalone):
  from evaluators.icd10_evaluator import ICD10Evaluator
  evaluator = ICD10Evaluator(cfg)
  report    = evaluator.evaluate(results, run_label="gemma-4")
  evaluator.print_report(report)
  evaluator.save_report(report, "results/icd10_eval_gemma4.json")

Usage (benchmark — compare multiple models):
  from evaluators.icd10_evaluator import ICD10Evaluator, compare_runs
  reports = {
      "gemma-4":  evaluator.evaluate(results_gemma,  "gemma-4"),
      "qwen-3.5": evaluator.evaluate(results_qwen,   "qwen-3.5"),
      "kimi-k2.5":evaluator.evaluate(results_kimi,   "kimi-k2.5"),
  }
  compare_runs(reports)
"""

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("Evaluator.ICD10")

try:
    from sacrebleu.metrics import BLEU
except ImportError:
    raise ImportError("sacrebleu not installed. Run: pip install sacrebleu")

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("sentence-transformers not installed. Run: pip install sentence-transformers")


# =============================================================================
# EVALUATOR
# =============================================================================

class ICD10Evaluator:
    """
    Evaluator untuk ICD-10 Coding Agent results.

    Args:
        cfg         : global config dict (dari load_config())
        embed_model : embedding model name (default: dari config)
    """

    def __init__(self, cfg: dict, embed_model: str = None):
        self.cfg        = cfg
        self.bleu_scorer = BLEU(max_ngram_order=4, effective_order=True)
        self.target_ccr  = cfg["evaluation"]["metrics"]["icd10_ccr_target"]

        # Embedding model untuk semantic similarity
        model_name = embed_model or cfg["embedding"]["model_name"]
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

        logger.info(f"Loading embedding model: {model_name!r} on {device}")
        self.embed_model = SentenceTransformer(model_name, device=device)
        self._embed_dim  = self.embed_model.get_sentence_embedding_dimension()
        logger.info(f"Evaluator ready | embed_dim={self._embed_dim}")

    # ─────────────────────────────────────────────────────────────────────────
    # PER-RECORD METRICS
    # ─────────────────────────────────────────────────────────────────────────

    def ccr_record(self, pred_codes: list[str], gt_codes: list[str]) -> dict:
        """
        Coding Concordance Rate variants:
          exact   : semua kode match persis (set equality) → 0 atau 1
          partial : fraksi GT codes yang ditemukan di prediction → 0.0–1.0
          any     : minimal 1 GT code ditemukan → 0 atau 1

        partial adalah metrik primer untuk thesis (target ≥ 80%).
        """
        pred_set = {c.upper().strip() for c in pred_codes}
        gt_set   = {c.upper().strip() for c in gt_codes}

        if not gt_set:
            return {
                "exact": 0.0, "partial": 0.0, "any": 0.0,
                "n_gt": 0, "n_pred": len(pred_set),
                "matched": [], "missed": [], "extra": list(sorted(pred_set)),
            }

        intersection = pred_set & gt_set
        return {
            "exact":   1.0 if pred_set == gt_set else 0.0,
            "partial": round(len(intersection) / len(gt_set), 4),
            "any":     1.0 if intersection else 0.0,
            "n_gt":    len(gt_set),
            "n_pred":  len(pred_set),
            "matched": sorted(intersection),
            "missed":  sorted(gt_set - pred_set),
            "extra":   sorted(pred_set - gt_set),
        }

    def bleu4_record(self, pred_codes: list[str], gt_codes: list[str]) -> float:
        """
        BLEU-4 pada code sequence.
        Kode diperlakukan sebagai token: ["I25.1", "I11.9"] → "I25.1 I11.9"
        Score dinormalisasi ke 0–1 (sacrebleu default 0–100).
        """
        hyp = " ".join(pred_codes) if pred_codes else ""
        ref = " ".join(gt_codes)   if gt_codes   else ""
        if not hyp or not ref:
            return 0.0
        try:
            score = self.bleu_scorer.sentence_score(hyp, [ref])
            return round(score.score / 100.0, 4)
        except Exception as e:
            logger.warning(f"BLEU computation error: {e}")
            return 0.0

    def semantic_sim_record(self, pred_descs: list[str], gt_descs: list[str]) -> float:
        """
        Semantic similarity antara deskripsi prediction dan ground truth.
        Menggunakan max-pooled cosine similarity:
          untuk setiap predicted description, cari GT description yang paling mirip,
          kemudian rata-ratakan similarity tersebut.
        Pendekatan ini lebih fair dari average-all karena tidak menghukum
        extra predictions yang tidak ada di GT.
        """
        if not pred_descs or not gt_descs:
            return 0.0
        emb_pred = self._embed(pred_descs)  # (n_pred, dim)
        emb_gt   = self._embed(gt_descs)    # (n_gt,   dim)
        sim_matrix = emb_pred @ emb_gt.T    # (n_pred, n_gt)
        max_sim_per_pred = np.max(sim_matrix, axis=1)  # best match for each pred
        return round(float(np.mean(max_sim_per_pred)), 4)

    # ─────────────────────────────────────────────────────────────────────────
    # FULL EVALUATION
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate(self, results: list[dict], run_label: str = "default") -> dict:
        """
        Evaluate semua results dari satu model run.

        Args:
            results   : output dari ICD10CodingAgent.run_batch()
            run_label : label untuk run ini, e.g. "gemma-4", "qwen-3.5"

        Returns:
            evaluation report dict dengan keys:
              run_label, eval_timestamp, model, model_alias,
              summary, per_record
        """
        logger.info(f"Evaluating {len(results)} records | run={run_label}")

        per_record = []
        for r in results:
            pred  = r.get("predicted", {})
            gt    = r.get("ground_truth", {})
            error = r.get("error")

            pred_codes = pred.get("diagnosis_codes", [])
            gt_codes   = gt.get("diagnosis_codes", [])
            pred_descs = pred.get("diagnosis_descriptions", [])
            gt_descs   = gt.get("diagnosis_descriptions", [])

            # Skip metric computation if LLM error
            if error:
                ccr = {"exact": 0.0, "partial": 0.0, "any": 0.0,
                       "n_gt": len(gt_codes), "n_pred": 0,
                       "matched": [], "missed": gt_codes, "extra": []}
                bleu    = 0.0
                sem_sim = 0.0
            else:
                ccr     = self.ccr_record(pred_codes, gt_codes)
                bleu    = self.bleu4_record(pred_codes, gt_codes)
                sem_sim = self.semantic_sim_record(pred_descs, gt_descs)

            # RAG audit info
            finder_result    = r.get("finder_result") or {}
            rag_context_used = r.get("rag_context_used", False)
            rag_chunks_n     = len(finder_result.get("raw_chunks", []))
            rag_confidence   = (finder_result.get("llm_analysis") or {}).get("confidence", None)

            per_record.append({
                "no":              r.get("no"),
                "gender":          r.get("gender"),
                "usia":            r.get("usia"),
                "kelompok":        r.get("kelompok"),
                "gt_codes":        gt_codes,
                "gt_descs":        gt_descs,
                "pred_codes":      pred_codes,
                "pred_descs":      pred_descs,
                "coding_notes":    pred.get("coding_notes", ""),
                "ccr":             ccr,
                "bleu4":           bleu,
                "semantic_sim":    sem_sim,
                "has_error":       bool(error),
                "error":           error,
                "usage":           r.get("usage", {}),
                # RAG audit fields
                "rag_context_used": rag_context_used,
                "rag_chunks_n":    rag_chunks_n,
                "rag_confidence":  rag_confidence,
            })

        # ── Aggregate ────────────────────────────────────────────────────────
        valid = [r for r in per_record if not r["has_error"]]
        n     = len(valid)

        def _mean(vals):
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        rag_used_count = sum(1 for r in per_record if r.get("rag_context_used"))

        summary = {
            "run_label":      run_label,
            "total_records":  len(results),
            "valid_records":  n,
            "error_records":  len(results) - n,
            "metrics": {
                "CCR_exact":    _mean([r["ccr"]["exact"]    for r in valid]),
                "CCR_partial":  _mean([r["ccr"]["partial"]  for r in valid]),
                "CCR_any":      _mean([r["ccr"]["any"]      for r in valid]),
                "BLEU4":        _mean([r["bleu4"]           for r in valid]),
                "semantic_sim": _mean([r["semantic_sim"]    for r in valid]),
            },
            "target": {
                "CCR_target": self.target_ccr,
                "CCR_met":    _mean([r["ccr"]["partial"] for r in valid]) >= self.target_ccr,
            },
            "token_usage": {
                "total_input":  sum(r["usage"].get("input_tokens",  0) for r in per_record),
                "total_output": sum(r["usage"].get("output_tokens", 0) for r in per_record),
                "avg_latency_ms": _mean(
                    [r["usage"].get("latency_ms", 0) for r in per_record if r["usage"]]
                ),
            },
            "rag": {
                "rag_enabled":     rag_used_count > 0,
                "records_with_rag": rag_used_count,
                "avg_chunks_retrieved": _mean(
                    [r.get("rag_chunks_n", 0) for r in per_record]
                ),
            },
        }

        # Distribution analysis
        summary["distribution"] = self._distribution(valid)

        return {
            "run_label":      run_label,
            "eval_timestamp": datetime.now().isoformat(),
            "model":          results[0].get("model", "unknown") if results else "unknown",
            "model_alias":    results[0].get("model_alias", "unknown") if results else "unknown",
            "summary":        summary,
            "per_record":     per_record,
        }

    def _distribution(self, valid_records: list[dict]) -> dict:
        """Breakdown CCR partial into score buckets untuk analisis."""
        buckets = {"1.00": 0, "0.50-0.99": 0, "0.01-0.49": 0, "0.00": 0}
        for r in valid_records:
            p = r["ccr"]["partial"]
            if p == 1.0:
                buckets["1.00"] += 1
            elif p >= 0.5:
                buckets["0.50-0.99"] += 1
            elif p > 0.0:
                buckets["0.01-0.49"] += 1
            else:
                buckets["0.00"] += 1
        n = len(valid_records)
        return {k: {"count": v, "pct": round(v/n*100, 1) if n else 0}
                for k, v in buckets.items()}

    # ─────────────────────────────────────────────────────────────────────────
    # DISPLAY & SAVE
    # ─────────────────────────────────────────────────────────────────────────

    def print_report(self, report: dict, show_samples: int = 5):
        s  = report["summary"]
        m  = s["metrics"]
        t  = s["target"]
        u  = s["token_usage"]
        d  = s.get("distribution", {})

        # RAG summary
        rag_info = s.get("rag", {})
        if rag_info:
            print()
            print("  ── RAG INFO ─────────────────────────────────────────────")
            rag_on = "✅ enabled" if rag_info.get("rag_enabled") else "❌ disabled"
            print(f"  RAG status    : {rag_on}")
            print(f"  Records w/ RAG: {rag_info.get('records_with_rag', 0)}/{s['total_records']}")
            print(f"  Avg chunks/rec: {rag_info.get('avg_chunks_retrieved', 0):.1f}")

        print("\n" + "="*65)
        print(f"  ICD-10 CODING EVALUATION — {report['run_label'].upper()}")
        print("="*65)
        print(f"  Model         : {report['model']}")
        print(f"  Records       : {s['total_records']}  "
              f"(valid={s['valid_records']}, error={s['error_records']})")
        print()
        print("  ── METRICS ──────────────────────────────────────────────")
        print(f"  CCR Exact     : {m['CCR_exact']:.4f}  ({m['CCR_exact']*100:.1f}%)")
        print(f"  CCR Partial   : {m['CCR_partial']:.4f}  ({m['CCR_partial']*100:.1f}%)"
              f"  ← primary | target ≥ {t['CCR_target']*100:.0f}%")
        print(f"  CCR Any       : {m['CCR_any']:.4f}  ({m['CCR_any']*100:.1f}%)")
        print(f"  BLEU-4        : {m['BLEU4']:.4f}")
        print(f"  Semantic Sim  : {m['semantic_sim']:.4f}")
        status = "✅  PASSED" if t["CCR_met"] else "❌  NOT MET"
        print(f"\n  Target CCR {t['CCR_target']*100:.0f}%  → {status}")

        print()
        print("  ── CCR DISTRIBUTION ─────────────────────────────────────")
        for bucket, info in d.items():
            bar = "█" * int(info["pct"] / 5)
            print(f"  {bucket:>10}  {bar:<20} {info['count']:>3} ({info['pct']}%)")

        print()
        print("  ── TOKEN USAGE ──────────────────────────────────────────")
        print(f"  Input tokens  : {u['total_input']:,}")
        print(f"  Output tokens : {u['total_output']:,}")
        print(f"  Avg latency   : {u['avg_latency_ms']:.0f}ms")

        if show_samples and report.get("per_record"):
            print()
            print(f"  ── SAMPLE PREDICTIONS (first {show_samples}) ────────────────────")
            for r in report["per_record"][:show_samples]:
                p = r["ccr"]["partial"]
                icon = "✅" if p == 1.0 else "🟡" if p > 0 else "❌"
                print(f"\n  {icon} Record #{r['no']}")
                print(f"     GT   : {r['gt_codes']}")
                print(f"     Pred : {r['pred_codes']}")
                print(f"     CCR={p:.2f}  BLEU4={r['bleu4']:.3f}  Sem={r['semantic_sim']:.3f}")
                if r["ccr"]["missed"]:
                    print(f"     Missed : {r['ccr']['missed']}")
                if r["ccr"]["extra"]:
                    print(f"     Extra  : {r['ccr']['extra']}")

        # RAG summary
        rag_info = s.get("rag", {})
        if rag_info:
            print()
            print("  ── RAG INFO ─────────────────────────────────────────────")
            rag_on = "✅ enabled" if rag_info.get("rag_enabled") else "❌ disabled"
            print(f"  RAG status    : {rag_on}")
            print(f"  Records w/ RAG: {rag_info.get('records_with_rag', 0)}/{s['total_records']}")
            print(f"  Avg chunks/rec: {rag_info.get('avg_chunks_retrieved', 0):.1f}")

        print("\n" + "="*65)

    def save_report(self, report: dict, output_path: str):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(f"Report saved → {path}")

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE
    # ─────────────────────────────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> "np.ndarray":
        return self.embed_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )


# =============================================================================
# MULTI-MODEL COMPARISON
# =============================================================================

def compare_runs(reports: dict[str, dict], show_top_n: int = 3) -> dict:
    """
    Compare evaluation reports dari beberapa model run.

    Args:
        reports : {"gemma-4": report_dict, "qwen-3.5": report_dict, ...}
        show_top_n : tampilkan top N records per model dalam summary

    Returns:
        comparison dict yang bisa di-save ke JSON

    Usage:
        reports = {
            "gemma-4":   evaluator.evaluate(results_gemma,  "gemma-4"),
            "qwen-3.5":  evaluator.evaluate(results_qwen,   "qwen-3.5"),
            "kimi-k2.5": evaluator.evaluate(results_kimi,   "kimi-k2.5"),
        }
        comparison = compare_runs(reports)
    """
    print("\n" + "="*65)
    print("  MULTI-MODEL BENCHMARK COMPARISON — ICD-10 CODING")
    print("="*65)
    print(f"  {'Model':<16} {'CCR_exact':>10} {'CCR_partial':>12} "
          f"{'CCR_any':>9} {'BLEU-4':>8} {'Sem.Sim':>8} {'Lat(ms)':>8}")
    print(f"  {'-'*16} {'-'*10} {'-'*12} {'-'*9} {'-'*8} {'-'*8} {'-'*8}")

    rows = []
    for label, report in reports.items():
        m = report["summary"]["metrics"]
        u = report["summary"]["token_usage"]
        met = "✅" if report["summary"]["target"]["CCR_met"] else "❌"
        print(
            f"  {label:<16} "
            f"{m['CCR_exact']:>10.4f} "
            f"{m['CCR_partial']:>11.4f}{met} "
            f"{m['CCR_any']:>9.4f} "
            f"{m['BLEU4']:>8.4f} "
            f"{m['semantic_sim']:>8.4f} "
            f"{u['avg_latency_ms']:>8.0f}"
        )
        rows.append({"model": label, **m, "avg_latency_ms": u["avg_latency_ms"]})

    # Best model per metric
    if rows:
        print()
        print("  ── BEST PER METRIC ──────────────────────────────────────")
        for metric in ["CCR_exact", "CCR_partial", "CCR_any", "BLEU4", "semantic_sim"]:
            best = max(rows, key=lambda r: r[metric])
            print(f"  {metric:<15} → {best['model']} ({best[metric]:.4f})")

    print("="*65)

    return {
        "comparison_timestamp": datetime.now().isoformat(),
        "models": list(reports.keys()),
        "rows": rows,
        "reports": reports,
    }
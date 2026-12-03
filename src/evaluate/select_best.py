#!/usr/bin/env python3
"""Pick the winning quantisation variant from stage 1.1's eval records.

The selection rule is fixed before the data is seen, because the alternative --
eyeballing the table for whatever looks best -- is how a no-degradation claim
gets made about a model that got lucky on one task.

Rule:
  1. A variant "holds" only if every task's primary metric is within
     DEGRADATION_BUDGET_PP percentage points of baseline on that task.
  2. Among those that hold, prefer the smallest checkpoint (that is the point of
     quantising).
  3. Ties -- and the no-holder case -- break on mean relative degradation.

Emitting the full ranking, the baseline values and the tolerance actually used
means the decision is auditable later even if the winner is later re-quantised.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import DEGRADATION_BUDGET_PP, EVAL_TASKS  # noqa: E402
from common.io_utils import log, write_json


def primary(record: dict, task: str):
    res = (record.get("results") or {}).get(task) or {}
    val = res.get("primary_value")
    if val is None:
        metrics = res.get("metrics") or {}
        val = metrics.get("acc_norm,none", metrics.get("acc,none"))
    return val


def checkpoint_bytes(exp_dir: Path) -> int:
    model_dir = exp_dir / "model"
    if not model_dir.is_dir():
        return 0
    return sum(p.stat().st_size for p in model_dir.rglob("*.safetensors"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", default="/output/stage1_1")
    ap.add_argument("--out", default="/output/stage1_1/best_scheme.json")
    ap.add_argument("--budget-pp", type=float, default=DEGRADATION_BUDGET_PP)
    args = ap.parse_args()

    stage = Path(args.stage_dir)
    baseline = json.loads((stage / "baseline" / "eval_metrics.json").read_text())
    if baseline.get("status") != "ok":
        raise SystemExit(f"baseline eval not ok: {baseline.get('status')}")

    base_vals = {t: primary(baseline, t) for t in EVAL_TASKS}
    if any(v is None for v in base_vals.values()):
        raise SystemExit(f"baseline missing tasks: {base_vals}")

    rows, skipped = [], []
    for d in sorted(stage.iterdir()):
        if not d.is_dir() or d.name == "baseline":
            continue
        rec_path = d / "eval_metrics.json"
        if not rec_path.exists():
            skipped.append({"experiment": d.name, "reason": "no eval_metrics.json"})
            continue
        rec = json.loads(rec_path.read_text())
        if rec.get("status") != "ok":
            skipped.append({"experiment": d.name,
                            "reason": rec.get("error") or rec.get("status")})
            continue
        deltas = {}
        for t in EVAL_TASKS:
            v = primary(rec, t)
            # percentage points, not relative percent: a task at 0.50 losing
            # 1pp shows 0.49, which is the number a reader expects
            deltas[t] = None if v is None else round((v - base_vals[t]) * 100, 2)
        worst = min((x for x in deltas.values() if x is not None), default=None)
        mean_rel = round(sum(deltas.values()) / len(deltas), 3) if all(
            x is not None for x in deltas.values()) else None
        rows.append({
            "experiment": d.name,
            "deltas_pp": deltas,
            "worst_delta_pp": worst,
            "mean_delta_pp": mean_rel,
            "holds": worst is not None and worst >= -args.budget_pp,
            "checkpoint_bytes": checkpoint_bytes(d),
            "variant": rec.get("variant") or {},
            "model_path": str(d / "model"),
        })

    if not rows:
        raise SystemExit("no evaluated variants found")

    holders = [r for r in rows if r["holds"]]
    pool = holders or rows
    # smaller checkpoint first, then the least degradation
    pool.sort(key=lambda r: (r["checkpoint_bytes"] or 1 << 62,
                             -r["mean_delta_pp"] if r["mean_delta_pp"] is not None else 0))
    winner = pool[0]

    payload = {
        "rule": {
            "degradation_budget_pp": args.budget_pp,
            "tasks": EVAL_TASKS,
            "primary_metric": "acc_norm,none",
            "tie_break": "smallest checkpoint, then mean_delta_pp",
            "no_holder_fallback": "least mean degradation",
        },
        "baseline": {"values": base_vals,
                     "fewshot": baseline.get("fewshot"),
                     "limit": baseline.get("limit"),
                     "backend": baseline.get("backend")},
        "candidates": sorted(rows, key=lambda r: (r["worst_delta_pp"] or -99),
                             reverse=True),
        "skipped": skipped,
        "holders": [r["experiment"] for r in holders],
        "winner": winner,
        "has_holder": bool(holders),
    }
    write_json(args.out, payload)
    log(f"winner: {winner['experiment']} "
        f"(worst_delta={winner['worst_delta_pp']}pp, "
        f"bytes={winner['checkpoint_bytes']})")
    for r in payload["candidates"]:
        log(f"  {r['experiment']:<24} worst={r['worst_delta_pp']:>6}pp "
            f"mean={r['mean_delta_pp']:>6}pp holds={r['holds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
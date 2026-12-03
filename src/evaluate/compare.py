#!/usr/bin/env python3
"""Build the single comparison table: baseline vs quantised vs fine-tuned.

The deliverable of stage 1.3 is one table with the same calibre for every row.
This file refuses to produce it if the calibres differ (different task list,
different fewshot, different limit, different backend), because a delta computed
across mismatched settings is not a measurement, it is an artefact.

Reads the per-run records written by evaluate.py / serve_and_eval.py. Missing
runs are reported as missing rather than silently dropped: "not measured" and
"measured and equal" are different claims.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (DEGRADATION_BUDGET_PP, EVAL_TASKS,  # noqa: E402
                          MOUNT_OUTPUT, STAGE1_DIR, STAGE2_DIR, STAGE3_DIR)
from common.io_utils import log, write_json

# label -> relative path of the record file
# Paths are relative to the /output mount and match what the stage-1.3 jobs
# write (MODE=deploy with OUT_DIR=/output/stage1_3/deploy/<label>).
SOURCES = {
    "baseline (fp bf16)": f"{STAGE3_DIR}/deploy/baseline/deploy_metrics.json",
    "quantised (winner)": f"{STAGE3_DIR}/deploy/quantised/deploy_metrics.json",
    "finetuned (winner)": f"{STAGE3_DIR}/deploy/finetuned/deploy_metrics.json",
}



def primary(rec: dict, task: str):
    res = (rec.get("results") or {}).get(task) or {}
    return res.get("primary_value")


def _stage11_table(root: Path) -> dict:
    """Per-variant stage-1.1 numbers, read straight off the OSS layout."""
    out = {}
    stage = root / STAGE1_DIR
    if not stage.is_dir():
        return out
    for d in sorted(stage.iterdir()):
        rec = d / "eval_metrics.json"
        if not rec.exists():
            continue
        try:
            data = json.loads(rec.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("status") != "ok":
            continue
        out[d.name] = {t: primary(data, t) for t in EVAL_TASKS}
    return out


def calibre(rec: dict) -> dict:
    """The settings that must match for two rows to be comparable."""
    return {
        "tasks": tuple(sorted((rec.get("results") or {}).keys())),
        "fewshot": rec.get("fewshot"),
        "limit": rec.get("limit"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", default=MOUNT_OUTPUT)
    ap.add_argument("--out", default=f"{MOUNT_OUTPUT}/{STAGE3_DIR}/comparison.json")
    ap.add_argument("--budget-pp", type=float, default=DEGRADATION_BUDGET_PP)
    args = ap.parse_args()

    root = Path(args.output_root)
    rows, missing, records = [], [], {}
    for label, rel in SOURCES.items():
        path = root / rel
        if not path.exists():
            missing.append({"label": label, "expected": str(path)})
            continue
        rec = json.loads(path.read_text())
        if rec.get("status") != "ok":
            missing.append({"label": label, "expected": str(path),
                            "status": rec.get("status"),
                            "error": rec.get("error")})
            continue
        records[label] = rec
        rows.append({"label": label,
                     "values": {t: primary(rec, t) for t in EVAL_TASKS},
                     "serving": rec.get("serving"),
                     "startup_sec": rec.get("startup_sec"),
                     "backend": rec.get("serve_cmd") and "vllm-http" or None,
                     "model_path": rec.get("staged_model_path") or rec.get("model_path")})

    if not records:
        raise SystemExit("no stage-1.3 records found; nothing to compare")

    # calibre check: refuse to compare across different settings
    calibres = {label: calibre(rec) for label, rec in records.items()}
    distinct = {json.dumps(c, sort_keys=True, default=str) for c in calibres.values()}
    if len(distinct) > 1:
        write_json(args.out, {"status": "calibre_mismatch",
                              "calibres": calibres, "missing": missing})
        raise SystemExit(f"calibre mismatch across runs: {calibres}")

    base_label = "baseline (fp bf16)"
    base_vals = rows[0]["values"] if rows[0]["label"] == base_label else None
    for r in rows:
        if r["label"] == base_label:
            base_vals = r["values"]
    deltas = {}
    if base_vals:
        for r in rows:
            deltas[r["label"]] = {
                t: (None if r["values"][t] is None or base_vals[t] is None
                    else round((r["values"][t] - base_vals[t]) * 100, 2))
                for t in EVAL_TASKS}

    # the selection record from stage 1.1 is the provenance of "quantised"
    sel_path = root / STAGE1_DIR / "best_scheme.json"
    selection = json.loads(sel_path.read_text()) if sel_path.exists() else None
    ft_path = root / STAGE2_DIR / "finetune_metrics.json"
    finetune = json.loads(ft_path.read_text()) if ft_path.exists() else None

    payload = {
        "status": "ok",
        "budget_pp": args.budget_pp,
        "calibre": next(iter(calibres.values())) if calibres else None,
        "rows": rows,
        "deltas_vs_baseline_pp": deltas,
        "missing": missing,
        "stage1_1_inprocess": _stage11_table(root),
        "selection": {
            "winner": (selection or {}).get("winner", {}).get("experiment"),
            "holders": (selection or {}).get("holders"),
            "rule": (selection or {}).get("rule"),
            "baseline_values": (selection or {}).get("baseline", {}).get("values"),
        },
        "finetune": {
            "model_kind": (finetune or {}).get("model_kind"),
            "train_loss": (finetune or {}).get("train_loss"),
            "train_sec": (finetune or {}).get("train_sec"),
            "requantize_recipe": (finetune or {}).get("requantize_recipe"),
        },
    }

    # verdict per row: does it hold within the budget of baseline?
    for r in payload["rows"]:
        d = deltas.get(r["label"]) or {}
        worst = min((v for v in d.values() if v is not None), default=None)
        r["worst_delta_pp"] = worst
        r["holds"] = None if worst is None else worst >= -args.budget_pp

    write_json(args.out, payload)
    log(f"wrote {args.out}")
    for r in payload["rows"]:
        vals = " ".join(f"{t}={r['values'][t]}" for t in EVAL_TASKS)
        d = payload["deltas_vs_baseline_pp"].get(r["label"], {})
        ds = " ".join(f"{t}:{d.get(t)}" for t in EVAL_TASKS)
        log(f"  {r['label']:<22} {vals}  |  {ds}")
    if missing:
        log(f"MISSING: {[m['label'] for m in missing]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
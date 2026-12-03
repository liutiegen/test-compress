#!/usr/bin/env python3
"""Validate every SFTConfig/TrainingArguments kwarg against the real signatures.

This exists because a bad kwarg costs an 11-minute image build, a GPU node start,
and a failed training run -- for a typo that is decidable statically. `warmup_ratio`
was removed in transformers 5.x and the failure surfaced only at runtime inside
the cluster.

Reads the library sources (no imports, so it runs on a machine without torch) and
AST-parses the call sites in src/. Exit 1 on any unknown kwarg.

Usage:
  python3 scripts/precheck_kwargs.py --transformers ~/compress/transformers \
      --trl ~/compress/trl
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def dataclass_fields(path: Path) -> set[str]:
    """Field names declared on the dataclass in `path` (annotations only)."""
    if not path.exists():
        return set()
    tree = ast.parse(path.read_text())
    fields: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fields.add(stmt.target.id)
    return fields


def call_kwargs(path: Path, callee: str) -> list[tuple[int, str]]:
    """Keyword names passed to `callee(...)` in `path`, with line numbers."""
    tree = ast.parse(path.read_text())
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = getattr(fn, "id", None) or getattr(fn, "attr", None)
        if name == callee:
            for kw in node.keywords:
                if kw.arg:                       # **kwargs expansions are skipped
                    out.append((node.lineno, kw.arg))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transformers", default=str(Path.home() / "compress/transformers"))
    ap.add_argument("--trl", default=str(Path.home() / "compress/trl"))
    args = ap.parse_args()

    ta = Path(args.transformers) / "src/transformers/training_args.py"
    sft = Path(args.trl) / "trl/trainer/sft_config.py"
    if not ta.exists() or not sft.exists():
        print(f"missing sources: {ta} exists={ta.exists()}, {sft} exists={sft.exists()}")
        return 2

    base = dataclass_fields(ta)               # TrainingArguments fields
    own = dataclass_fields(sft)               # SFTConfig's own fields
    allowed = base | own

    # A handful of names are dunder/property helpers, not real kwargs.
    allowed -= {"Parameters"}

    problems = 0
    for src in sorted((ROOT / "src").rglob("*.py")):
        for lineno, kw in call_kwargs(src, "SFTConfig"):
            mark = "ok " if kw in allowed else "BAD"
            if kw not in allowed:
                problems += 1
                print(f"{mark} {src.relative_to(ROOT)}:{lineno} SFTConfig({kw}=...)")
    # Report the count so a clean run is visibly a clean run.
    checked = sum(len(call_kwargs(p, "SFTConfig"))
                  for p in (ROOT / "src").rglob("*.py"))
    print(f"checked {checked} SFTConfig kwargs against {len(allowed)} accepted names")
    if problems:
        print(f"FAIL: {problems} unknown kwarg(s)")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
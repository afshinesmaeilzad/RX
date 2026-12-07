#!/usr/bin/env python3
"""Seed repeats and controls next to the reported run — one table, no GPU.

Reads stored evaluation files and writes, for each run, the headline row the
learning-curve table uses (F1@0.5, precision, recall, hallucination, number of
boxes), the number of reports that fell into a repetition loop, and the mean
and sample standard deviation over a named group of runs (the seed repeats).

    python3 scripts/seed_summary.py \\
        --run v1=../cxr_gui/outputs/compare_test604/per_model/cure.json \\
        --run v3=<RUN>/rxvar/evals/v3.json --run v6=<RUN>/rxvar/evals/v6.json \\
        --run v7=<RUN>/rxvar/evals/v7.json --run v8=<RUN>/rxvar/evals/v8.json \\
        --group "150 corrections=v3,v6,v7" \\
        --expect v1=0.2226 --expect v3=0.2321 \\
        --out <RUN>/seeds_and_control/summary

Aggregates come from `compare_models.aggregate_model` over the stored per-image
payloads, exactly as in `compare_versions.py`; nothing is re-parsed or
re-scored. Paired statistics are left to `compare_versions.py`.

A report "loops" when one sentence appears five or more times in it, the rule
behind the repetition table of the thesis (v1 0, v2 1, v3 16, v4 64 reports).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import compare_models as cm      # noqa: E402  (path set above)

LOOP_REPEATS = 5
COLUMNS = (("f1", "F1@0.5", 4), ("precision", "precision", 3), ("recall", "recall", 3),
           ("hallucination", "halluc.", 3), ("mean_iou", "mean IoU", 3),
           ("boxes", "boxes", 0), ("loops", "looping reports", 0),
           ("keyword_f1", "keyword F1", 3))


def looping(text: str) -> bool:
    counts = Counter(f["sentence"] for f in cm.parse_grounded_report_cxcywh(text))
    return bool(counts) and max(counts.values()) >= LOOP_REPEATS


def row(path: Path) -> dict[str, Any]:
    per_image = {i: p for i, p in json.loads(path.read_text())["per_image"].items()
                 if cm._per_image_ok(p)}
    agg = cm.aggregate_model(per_image)
    t5 = agg["thresholds"]["0.50"]
    kw_tp = sum(p["keyword"].get("tp", 0) for p in per_image.values())
    kw_fp = sum(p["keyword"].get("fp", 0) for p in per_image.values())
    kw_fn = sum(p["keyword"].get("fn", 0) for p in per_image.values())
    kw_p, kw_r = cm._safe_div(kw_tp, kw_tp + kw_fp), cm._safe_div(kw_tp, kw_tp + kw_fn)
    return {
        "n_images": agg["n_images"],
        "f1": t5["f1_micro"], "precision": t5["precision_micro"],
        "recall": t5["recall_micro"], "hallucination": t5["hallucination_rate"],
        "mean_iou": agg["mean_iou_micro"],
        "boxes": sum(p["detection"].get("n_pred_boxes", 0) for p in per_image.values()),
        "loops": sum(looping(p["report_text"]) for p in per_image.values()),
        "keyword_f1": cm._f1(kw_p, kw_r),
        "mean_latency_s": statistics.mean(p.get("latency_s", 0.0) for p in per_image.values()),
    }


def fmt(value: float, digits: int) -> str:
    return f"{value:,.0f}" if digits == 0 else f"{value:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], help="label=path, repeatable")
    ap.add_argument("--group", action="append", default=[],
                    help="name=label,label,... — mean and SD over these runs")
    ap.add_argument("--expect", action="append", default=[],
                    help="label=f1 — published F1@0.5 the recomputation must match")
    ap.add_argument("--out", type=Path, help="write <out>.json and <out>.md")
    args = ap.parse_args()

    rows: dict[str, dict[str, Any]] = {}
    for item in args.run:
        label, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected label=path, got {item!r}")
        rows[label] = row(Path(path))

    ok = True
    for item in args.expect:
        label, _, value = item.partition("=")
        match = abs(round(rows[label]["f1"], 4) - round(float(value), 4)) < 1e-4
        ok &= match
        print(f"check {label}: F1@0.5 {rows[label]['f1']:.4f} vs published "
              f"{float(value):.4f} {'ok' if match else 'MISMATCH'}")
    if not ok:
        print("recomputation does not match the published numbers — not reporting",
              file=sys.stderr)
        return 2

    groups: dict[str, dict[str, Any]] = {}
    for item in args.group:
        name, _, labels = item.partition("=")
        members = [l for l in labels.split(",") if l]
        stats = {}
        for key, _, _ in COLUMNS:
            values = [rows[m][key] for m in members]
            stats[key] = {"mean": statistics.mean(values),
                          "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                          "min": min(values), "max": max(values)}
        groups[name] = {"members": members, "stats": stats}

    lines = ["# Seed repeats and controls — stored runs", "",
             f"Micro-averaged at IoU >= 0.5. A looping report has one sentence "
             f"{LOOP_REPEATS} or more times. SD is the sample standard deviation.", "",
             "| run | n | " + " | ".join(title for _, title, _ in COLUMNS) + " |",
             "|---|---|" + "---|" * len(COLUMNS)]
    for label, r in rows.items():
        lines.append(f"| {label} | {r['n_images']} | "
                     + " | ".join(fmt(r[k], d) for k, _, d in COLUMNS) + " |")
    for name, g in groups.items():
        s = g["stats"]
        lines.append(f"| **{name}** ({', '.join(g['members'])}) mean ± SD | | "
                     + " | ".join(f"{fmt(s[k]['mean'], d)} ± {fmt(s[k]['sd'], d)}"
                                  for k, _, d in COLUMNS) + " |")
    report = "\n".join(lines)
    print("\n" + report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(
            {"loop_rule": f"a sentence repeated {LOOP_REPEATS} or more times",
             "runs": rows, "groups": groups}, indent=2))
        args.out.with_suffix(".md").write_text(report + "\n")
        print(f"\nwrote {args.out.with_suffix('.md')} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

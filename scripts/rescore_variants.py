#!/usr/bin/env python3
"""Two re-scorings of stored runs that the thesis has to be able to answer — no GPU.

1. **Label-aware F1.** The published box F1 is class-agnostic: a predicted box
   that overlaps a ground-truth box at IoU >= 0.5 is a hit whatever it is called.
   Here a pair may only be matched if the names also agree, using the keyword
   matcher the benchmark already uses (`compare_models._keyword_match`).

2. **A subset of the evaluation list**, e.g. without the 20 test studies the
   pilot looked at (`--exclude-list`).

    python3 scripts/rescore_variants.py \\
        --gt ../grounded_reports_20240819.json \\
        --run v1=../cxr_gui/outputs/compare_test604/per_model/cure.json \\
        --run maira2=../cxr_gui/outputs/compare_test604/per_model/maira2.json \\
        --run v3=<RUN>/rxvar/evals/v3.json \\
        --expect v1=0.2226 --expect maira2=0.2379 --expect v3=0.2321 \\
        --pair v1:maira2 --pair v3:v1 \\
        --out <RUN>/rescore_label/label_aware

Nothing is reimplemented: matching is `compare_models.greedy_match_boxes` (with
its `allowed` filter for the label-aware variant), names are compared with
`_norm_text` / `_keyword_match`, and the statistics are `_paired_bootstrap`.

Boxes are taken from the stored `keyword_findings[*].box_px`, which are already
in original-image pixels for both models (CURE is cxcywh and MAIRA-2 xyxy in
their raw text, so one text parser cannot serve both).

Guard: the class-agnostic F1@0.5 recomputed here from those boxes must equal the
stored aggregate *and* every `--expect label=f1` to four decimals, on the full
list, before anything else is reported. `--dedup` re-parses CURE's stored text
through `rescore_offline.rule_dedup` and so applies to CURE runs only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import compare_models as cm      # noqa: E402  (path set above)
import rescore_offline as ro     # noqa: E402

THRESHOLD = 0.5


def gt_boxes(entry: dict[str, Any], orig_size: tuple[int, int]) -> tuple[list[list[float]], list[list[str]]]:
    """Ground-truth boxes in pixels, and for each the names it may be called.

    Same naming rule as `evaluate_keywords`: the finding's labels, or its
    English sentence when it has none.
    """
    boxes: list[list[float]] = []
    names: list[list[str]] = []
    for f in entry.get("findings", []) or []:
        labels = [cm._norm_text(l) for l in (f.get("labels") or []) if cm._norm_text(l)]
        if not labels:
            sentence = cm._norm_text(f.get("sentence_en", ""))
            labels = [sentence] if sentence else []
        for box in f.get("boxes") or []:
            boxes.append(cm.norm_xyxy_to_px([float(x) for x in box], orig_size))
            names.append(labels)
    return boxes, names


def pred_boxes(payload: dict[str, Any], dedup: bool) -> tuple[list[list[float]], list[str]]:
    """Predicted boxes in pixels with the text of the finding each belongs to."""
    if dedup:
        if payload.get("box_format") != "cxcywh":
            raise SystemExit("--dedup re-parses CURE text; it cannot be used on this run")
        findings = ro.rule_dedup(cm.parse_grounded_report_cxcywh(payload["report_text"]))
        entries = cm.build_keyword_findings(findings, "cxcywh", tuple(payload["orig_size"]))
    else:
        entries = payload["keyword_findings"]
    boxes, names = [], []
    for e in entries:
        if e.get("box_px") is None:
            continue
        boxes.append([float(v) for v in e["box_px"]])
        names.append(cm._norm_text(e.get("keyword", "")))
    return boxes, names


def score_image(payload: dict[str, Any], gt_entry: dict[str, Any], dedup: bool) -> dict[str, dict[str, int]]:
    size = tuple(payload["orig_size"])
    g_boxes, g_names = gt_boxes(gt_entry, size)
    p_boxes, p_names = pred_boxes(payload, dedup)

    def same_name(i: int, j: int) -> bool:
        return any(cm._keyword_match(p_names[i], g) for g in g_names[j])

    out = {}
    for key, allowed in (("agnostic", None), ("label", same_name)):
        matches = cm.greedy_match_boxes(p_boxes, g_boxes, allowed)
        tp = sum(1 for _, _, iou in matches if iou >= THRESHOLD)
        out[key] = {"tp": tp, "fp": len(p_boxes) - tp, "fn": len(g_boxes) - tp}
    return out


def summarise(cells: dict[str, dict[str, int]]) -> dict[str, Any]:
    tp = sum(c["tp"] for c in cells.values())
    fp = sum(c["fp"] for c in cells.values())
    fn = sum(c["fn"] for c in cells.values())
    precision, recall = cm._safe_div(tp, tp + fp), cm._safe_div(tp, tp + fn)
    per_image = {}
    for iid, c in cells.items():
        p_i = cm._safe_div(c["tp"], c["tp"] + c["fp"])
        r_i = cm._safe_div(c["tp"], c["tp"] + c["fn"])
        per_image[iid] = cm._f1(p_i, r_i)
    return {"tp": tp, "fp": fp, "fn": fn, "n_pred": tp + fp,
            "precision": precision, "recall": recall,
            "f1": cm._f1(precision, recall), "hallucination": 1.0 - precision if tp + fp else 0.0,
            "per_image_f1": per_image}


def score_run(path: Path, gt: dict[str, dict[str, Any]], keep: set[str] | None,
              dedup: bool) -> dict[str, Any]:
    run = json.loads(path.read_text())
    per_image = {i: p for i, p in run["per_image"].items() if cm._per_image_ok(p)}
    stored = cm.aggregate_model(per_image)["thresholds"]["0.50"]["f1_micro"]

    cells: dict[str, dict[str, dict[str, int]]] = {"agnostic": {}, "label": {}}
    full_agnostic: dict[str, dict[str, int]] = {}
    for iid, payload in per_image.items():
        # The guard is on the published data: full list, no dedup.
        full_agnostic[iid] = score_image(payload, gt[iid], False)["agnostic"]
        if keep is not None and iid not in keep:
            continue
        scored = score_image(payload, gt[iid], dedup)
        for key in cells:
            cells[key][iid] = scored[key]
    return {
        "n_images": len(cells["agnostic"]),
        "stored_f1_full": round(stored, 4),
        "recomputed_f1_full": round(summarise(full_agnostic)["f1"], 4),
        "agnostic": summarise(cells["agnostic"]),
        "label": summarise(cells["label"]),
    }


def parse_pairs(items: list[str], sep: str) -> list[tuple[str, str]]:
    out = []
    for item in items:
        a, _, b = item.partition(sep)
        if not b:
            raise SystemExit(f"expected a{sep}b, got {item!r}")
        out.append((a, b))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path, help="grounded_reports_20240819.json")
    ap.add_argument("--run", action="append", default=[], help="label=path, repeatable")
    ap.add_argument("--expect", action="append", default=[],
                    help="label=f1 — published class-agnostic F1@0.5 on the full list")
    ap.add_argument("--pair", action="append", default=[],
                    help="a:b — paired bootstrap of per-image F1, a minus b")
    ap.add_argument("--exclude-list", type=Path,
                    help="image_list.json whose `selected` images are left out")
    ap.add_argument("--dedup", action="append", default=[],
                    help="label of a CURE run to score with exact repeats removed "
                         "(added as <label>+dedup next to the unmodified run)")
    ap.add_argument("--out", type=Path, help="write <out>.json and <out>.md")
    args = ap.parse_args()

    gt = cm.load_gt_index(str(args.gt))
    runs = [(a, Path(b)) for a, b in parse_pairs(args.run, "=")]
    expect = {a: round(float(b), 4) for a, b in parse_pairs(args.expect, "=")}

    keep = None
    excluded: set[str] = set()
    if args.exclude_list:
        excluded = set(json.loads(args.exclude_list.read_text())["selected"])

    results: dict[str, dict[str, Any]] = {}
    ok = True
    for label, path in runs:
        all_ids = set(json.loads(path.read_text())["per_image"])
        keep = (all_ids - excluded) if excluded else None
        res = score_run(path, gt, keep, False)
        results[label] = res
        checks = [("stored aggregate", res["stored_f1_full"])]
        if label in expect:
            checks.append(("published", expect[label]))
        for what, value in checks:
            match = abs(res["recomputed_f1_full"] - value) < 1e-4
            ok &= match
            print(f"check {label}: recomputed {res['recomputed_f1_full']:.4f} vs {what} "
                  f"{value:.4f} {'ok' if match else 'MISMATCH'}")
        if label in args.dedup:
            results[f"{label}+dedup"] = score_run(path, gt, keep, True)
    if not ok:
        print("class-agnostic F1 does not reproduce — not reporting", file=sys.stderr)
        return 2

    paired = {}
    for a, b in parse_pairs(args.pair, ":"):
        entry = {}
        for key in ("agnostic", "label"):
            pa, pb = results[a][key]["per_image_f1"], results[b][key]["per_image_f1"]
            common = sorted(set(pa) & set(pb))
            st = cm._paired_bootstrap([pa[i] for i in common], [pb[i] for i in common])
            st["significant"] = bool(st["ci_low"] > 0 or st["ci_high"] < 0)
            entry[key] = st
        paired[f"{a}-{b}"] = entry

    n = next(iter(results.values()))["n_images"]
    lines = [f"# Re-scoring of stored runs — {n} studies"
             + (f" ({len(excluded)} excluded)" if excluded else ""), "",
             "F1 at IoU >= 0.5, micro-averaged. *Class-agnostic* is the published "
             "metric; *label-aware* also requires the predicted finding text to match "
             "a label of the ground-truth box.", "",
             "| run | boxes | F1 agnostic | prec. | recall | halluc. | "
             "F1 label-aware | prec. | recall | TP agnostic | TP label-aware |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, res in results.items():
        a, l = res["agnostic"], res["label"]
        lines.append(f"| {label} | {a['n_pred']} | {a['f1']:.4f} | {a['precision']:.3f} | "
                     f"{a['recall']:.3f} | {a['hallucination']:.3f} | {l['f1']:.4f} | "
                     f"{l['precision']:.3f} | {l['recall']:.3f} | {a['tp']} | {l['tp']} |")
    if paired:
        lines += ["", "Paired bootstrap on per-study F1 (2000 resamples, 95% CI, two-sided p).", "",
                  "| pair | Δ F1 agnostic [95% CI] | p | Δ F1 label-aware [95% CI] | p |",
                  "|---|---|---|---|---|"]
        for name, entry in paired.items():
            cells = []
            for key in ("agnostic", "label"):
                st = entry[key]
                cells.append(f"{st['diff']:+.3f} [{st['ci_low']:+.3f}, {st['ci_high']:+.3f}]"
                             f"{' *' if st['significant'] else ''} | {st['p_value']:.3f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", "`*` = 95% CI excludes zero."]
    report = "\n".join(lines)
    print("\n" + report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        slim = {label: {k: ({kk: vv for kk, vv in v.items() if kk != "per_image_f1"}
                            if isinstance(v, dict) else v)
                        for k, v in res.items()} for label, res in results.items()}
        args.out.with_suffix(".json").write_text(json.dumps(
            {"n_images": n, "excluded": sorted(excluded), "runs": slim, "paired": paired},
            indent=2))
        args.out.with_suffix(".md").write_text(report + "\n")
        print(f"\nwrote {args.out.with_suffix('.md')} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

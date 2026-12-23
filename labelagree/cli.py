"""labelagree: inter-annotator agreement, annotator quality and disputed items for labelled data."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .metrics import fleiss_kappa, krippendorff_alpha, landis_koch, pairwise_kappa, percent_agreement
from .quality import annotator_stats, confusions, consensus, disputed


def load(path, item_col, ann_col, label_col):
    r: dict[str, dict[str, str]] = {}
    dupes = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        missing = {item_col, ann_col, label_col} - set(rd.fieldnames or [])
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        for row in rd:
            lab = (row[label_col] or "").strip()
            if not lab:
                continue
            item, ann = row[item_col].strip(), row[ann_col].strip()
            if ann in r.setdefault(item, {}):
                dupes += 1  # the last label from an annotator wins
            r[item][ann] = lab
    return r, dupes


def load_gold(path, item_col, label_col):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {row[item_col].strip(): row[label_col].strip() for row in csv.DictReader(f) if row[label_col].strip()}


def flags(st: dict, a) -> list[str]:
    out = []
    if st["kappa_vs_others"] is not None and st["kappa_vs_others"] < a.min_annotator_kappa:
        out.append(f"low agreement (kappa {st['kappa_vs_others']})")
    if st["gold_accuracy"] is not None and st["gold_n"] >= 10 and st["gold_accuracy"] < a.min_gold_accuracy:
        out.append(f"gold accuracy {st['gold_accuracy']:.0%}")
    if abs(st["skew"]) >= a.max_skew:
        out.append(f"{'over' if st['skew'] > 0 else 'under'}-uses '{st['most_skewed_label']}' ({st['skew']:+.0%})")
    return out


def analyse(r, gold, a):
    fk, fk_n = fleiss_kappa(r)
    cons = consensus(r)
    stats = annotator_stats(r, gold)
    res = {"items": len(r), "ratings": sum(len(l) for l in r.values()),
           "multi_rated_items": sum(1 for l in r.values() if len(l) >= 2),
           "percent_agreement": round(percent_agreement(r), 4), "krippendorff_alpha": round(krippendorff_alpha(r), 4),
           "fleiss_kappa": round(fk, 4), "fleiss_items": fk_n,
           "pairwise_kappa": {f"{x}|{y}": {"kappa": round(k, 3), "shared": n}
                              for (x, y), (k, n) in pairwise_kappa(r, a.min_shared).items()},
           "annotators": {k: {**v, "flags": flags(v, a)} for k, v in stats.items()},
           "confusions": [{"labels": [x, y], "splits": n} for x, y, n in confusions(r)],
           "disputed": [{"item": i, **c} for i, c in disputed(cons, a.dispute_support, a.top)]}
    bad = {k for k, v in res["annotators"].items() if v["flags"]}
    if bad:
        kept = {i: {x: l for x, l in labs.items() if x not in bad} for i, labs in r.items()}
        res["alpha_without_flagged"] = {"excluded": sorted(bad), "alpha": round(krippendorff_alpha(kept), 4)}
    if gold:
        scored = [(cons[i]["label"], g) for i, g in gold.items() if i in cons and cons[i]["raters"] >= 2]
        res["consensus_gold_accuracy"] = round(sum(c == g for c, g in scored) / len(scored), 4) if scored else None
        res["gold_items"] = len(scored)
    return res, cons


def gold_n(s: dict) -> str:
    return f" (n={s['gold_n']})" if s["gold_n"] else ""


def to_markdown(res) -> str:
    a = res["krippendorff_alpha"]
    L = ["# Annotation agreement report", "",
         f"{res['items']} items, {res['ratings']} labels, {res['multi_rated_items']} items labelled by 2+ annotators.", "",
         "| Measure | Value | Reading |", "|---|---:|---|",
         f"| Krippendorff's alpha (nominal) | {a:.3f} | {landis_koch(a)} |",
         f"| Fleiss' kappa ({res['fleiss_items']} items) | {res['fleiss_kappa']:.3f} | {landis_koch(res['fleiss_kappa'])} |",
         f"| Raw pairwise agreement | {res['percent_agreement']:.1%} | inflated by chance; prefer alpha |"]
    if "alpha_without_flagged" in res:
        w = res["alpha_without_flagged"]
        L.append(f"| Alpha without flagged annotators ({', '.join(w['excluded'])}) | {w['alpha']:.3f} | "
                 f"{landis_koch(w['alpha'])} |")
    if "consensus_gold_accuracy" in res and res["consensus_gold_accuracy"] is not None:
        L.append(f"| Majority label vs gold ({res['gold_items']} items) | {res['consensus_gold_accuracy']:.1%} | |")
    L += ["", "Alpha of 0.8 or more is usually wanted for training or evaluation labels; 0.667-0.8 supports only "
              "tentative conclusions (Krippendorff).", "", "## Annotators", "",
          "| Annotator | Labels | Agrees with others | Kappa vs others | Gold accuracy | Flags |", "|---|---:|---:|---:|---:|---|"]
    pct = lambda v: "-" if v is None else f"{v:.0%}"
    for name, s in res["annotators"].items():
        L.append(f"| {name} | {s['n']} | {pct(s['agree_with_others'])} | "
                 f"{'-' if s['kappa_vs_others'] is None else s['kappa_vs_others']} | "
                 f"{pct(s['gold_accuracy'])}{gold_n(s)} | "
                 f"{'; '.join(s['flags']) or '-'} |")
    if res["pairwise_kappa"]:
        L += ["", "## Pairwise Cohen's kappa", "", "| Pair | Kappa | Shared items |", "|---|---:|---:|"]
        for pair, v in sorted(res["pairwise_kappa"].items(), key=lambda kv: kv[1]["kappa"]):
            L.append(f"| {pair.replace('|', ' / ')} | {v['kappa']:.3f} | {v['shared']} |")
    if res["confusions"]:
        L += ["", "## Labels annotators split on", "", "| Labels | Splits |", "|---|---:|"]
        L += [f"| {c['labels'][0]} vs {c['labels'][1]} | {c['splits']} |" for c in res["confusions"]]
        L += ["", "Frequent splits usually mean the guideline doesn't separate those labels clearly; add examples."]
    if res["disputed"]:
        L += ["", f"## Items to re-label ({len(res['disputed'])} shown)", "", "| Item | Votes | Majority |", "|---|---|---|"]
        for d in res["disputed"]:
            votes = ", ".join(f"{k} {v}" for k, v in sorted(d["votes"].items(), key=lambda kv: -kv[1]))
            L.append(f"| {d['item']} | {votes} | {d['label'] or 'tie'} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="labelagree", description=__doc__)
    ap.add_argument("labels", help="long CSV: one row per (item, annotator, label)")
    ap.add_argument("--item", default="item_id")
    ap.add_argument("--annotator", default="annotator")
    ap.add_argument("--label", default="label")
    ap.add_argument("--gold", help="CSV with item and label columns for known-answer items")
    ap.add_argument("--min-shared", type=int, default=10, help="min shared items for a pairwise kappa")
    ap.add_argument("--min-annotator-kappa", type=float, default=0.4)
    ap.add_argument("--min-gold-accuracy", type=float, default=0.7)
    ap.add_argument("--max-skew", type=float, default=0.12, help="flag annotators whose label mix differs this much")
    ap.add_argument("--dispute-support", type=float, default=0.5, help="majority share at or below which an item is disputed")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--md")
    ap.add_argument("--json")
    ap.add_argument("--consensus", metavar="OUT_CSV", help="write item, majority label, support, raters, disputed")
    ap.add_argument("--min-alpha", type=float, help="exit 1 if Krippendorff's alpha is below this")
    a = ap.parse_args(argv)
    try:
        r, dupes = load(a.labels, a.item, a.annotator, a.label)
        gold = load_gold(a.gold, a.item, a.label) if a.gold else None
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not r:
        print("error: no labels", file=sys.stderr)
        return 2
    res, cons = analyse(r, gold, a)
    res["duplicate_labels_overwritten"] = dupes
    md = to_markdown(res)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if a.consensus:
        disputed_ids = {d[0] for d in disputed(cons, a.dispute_support, len(cons))}
        with open(a.consensus, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "label", "support", "raters", "disputed"])
            for item, c in cons.items():
                w.writerow([item, c["label"] or "", f"{c['support']:.3f}", c["raters"], item in disputed_ids])
    if not a.md and not a.json:
        print(md)
    return 1 if a.min_alpha is not None and res["krippendorff_alpha"] < a.min_alpha else 0


if __name__ == "__main__":
    raise SystemExit(main())

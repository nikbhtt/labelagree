"""Annotator quality, label confusion, consensus labels and disputed items."""
from __future__ import annotations

from collections import Counter, defaultdict

from .metrics import Ratings, cohen_kappa


def consensus(r: Ratings) -> dict[str, dict]:
    out = {}
    for item, labels in r.items():
        votes = Counter(labels.values())
        (top, n), *rest = votes.most_common()
        tie = bool(rest) and rest[0][1] == n
        out[item] = {"label": None if tie else top, "support": n / len(labels), "raters": len(labels),
                     "votes": dict(votes)}
    return out


def annotator_stats(r: Ratings, gold: dict[str, str] | None = None) -> dict[str, dict]:
    """Per annotator: volume, agreement with the others' majority (leave-one-out), accuracy on gold, label mix."""
    overall = Counter(l for labels in r.values() for l in labels.values())
    total = sum(overall.values())
    stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "loo_agree": 0, "loo_n": 0, "labels": Counter(),
                                                 "gold_n": 0, "gold_correct": 0, "mine": [], "theirs": []})
    for item, labels in r.items():
        for a, lab in labels.items():
            s = stats[a]
            s["n"] += 1
            s["labels"][lab] += 1
            others = Counter(v for b, v in labels.items() if b != a)
            if others:
                (top, n), *rest = others.most_common()
                if not rest or rest[0][1] < n:  # the others have a clear majority
                    s["loo_n"] += 1
                    s["loo_agree"] += lab == top
                    s["mine"].append(lab)
                    s["theirs"].append(top)
            if gold and item in gold:
                s["gold_n"] += 1
                s["gold_correct"] += lab == gold[item]
    out = {}
    for a, s in sorted(stats.items()):
        mix = {k: v / s["n"] for k, v in s["labels"].items()}
        skew = max(((k, mix.get(k, 0) - overall[k] / total) for k in overall), key=lambda kv: abs(kv[1]))
        out[a] = {"n": s["n"],
                  "agree_with_others": round(s["loo_agree"] / s["loo_n"], 3) if s["loo_n"] else None,
                  "kappa_vs_others": round(cohen_kappa(s["mine"], s["theirs"]), 3) if s["loo_n"] >= 10 else None,
                  "gold_accuracy": round(s["gold_correct"] / s["gold_n"], 3) if s["gold_n"] else None,
                  "gold_n": s["gold_n"],
                  "most_skewed_label": skew[0], "skew": round(skew[1], 3)}
    return out


def confusions(r: Ratings, top: int = 8) -> list[tuple[str, str, int]]:
    """Unordered label pairs that annotators most often split on."""
    c: Counter = Counter()
    for labels in r.values():
        vals = list(labels.values())
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                if vals[i] != vals[j]:
                    c[tuple(sorted((vals[i], vals[j])))] += 1
    return [(a, b, n) for (a, b), n in c.most_common(top)]


def disputed(cons: dict[str, dict], max_support: float = 0.5, limit: int = 25) -> list[tuple[str, dict]]:
    rows = [(i, c) for i, c in cons.items() if c["raters"] >= 2 and (c["label"] is None or c["support"] <= max_support)]
    return sorted(rows, key=lambda x: (x[1]["support"], -x[1]["raters"], x[0]))[:limit]

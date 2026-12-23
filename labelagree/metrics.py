"""Agreement statistics for nominal labels. Input: {item: {annotator: label}}."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

Ratings = dict[str, dict[str, str]]


def percent_agreement(r: Ratings) -> float:
    """Share of agreeing annotator pairs, over items with 2+ labels."""
    agree = total = 0
    for labels in r.values():
        vals = list(labels.values())
        for a, b in combinations(vals, 2):
            agree += a == b
            total += 1
    return agree / total if total else float("nan")


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def pairwise_kappa(r: Ratings, min_shared: int = 10) -> dict[tuple[str, str], tuple[float, int]]:
    annotators = sorted({a for labels in r.values() for a in labels})
    out = {}
    for x, y in combinations(annotators, 2):
        shared = [(l[x], l[y]) for l in r.values() if x in l and y in l]
        if len(shared) >= min_shared:
            out[(x, y)] = (cohen_kappa([s[0] for s in shared], [s[1] for s in shared]), len(shared))
    return out


def krippendorff_alpha(r: Ratings) -> float:
    """Nominal Krippendorff's alpha; handles any number of raters per item and missing ratings."""
    o: dict[tuple[str, str], float] = defaultdict(float)
    for labels in r.values():
        vals = list(labels.values())
        m = len(vals)
        if m < 2:
            continue
        for i, c in enumerate(vals):
            for j, k in enumerate(vals):
                if i != j:
                    o[(c, k)] += 1 / (m - 1)
    n_c: dict[str, float] = defaultdict(float)
    for (c, _), v in o.items():
        n_c[c] += v
    n = sum(n_c.values())
    if n <= 1:
        return float("nan")
    d_o = sum(v for (c, k), v in o.items() if c != k)
    d_e = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k) / (n - 1)
    return 1.0 if d_e == 0 else 1 - d_o / d_e


def fleiss_kappa(r: Ratings) -> tuple[float, int]:
    """Fleiss' kappa over the items that have the most common number of raters."""
    counts = Counter(len(l) for l in r.values() if len(l) >= 2)
    if not counts:
        return float("nan"), 0
    m = counts.most_common(1)[0][0]
    items = [list(l.values()) for l in r.values() if len(l) == m]
    cats = sorted({c for it in items for c in it})
    N = len(items)
    p_j = {c: sum(it.count(c) for it in items) / (N * m) for c in cats}
    P_i = [(sum(it.count(c) ** 2 for c in cats) - m) / (m * (m - 1)) for it in items]
    P_bar, P_e = sum(P_i) / N, sum(v * v for v in p_j.values())
    return (1.0 if P_e == 1 else (P_bar - P_e) / (1 - P_e)), N


def landis_koch(k: float) -> str:
    if k != k:  # nan
        return "n/a"
    for lim, word in [(0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k <= lim:
            return word
    return "almost perfect"

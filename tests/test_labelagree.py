import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from labelagree.cli import main
from labelagree.metrics import cohen_kappa, fleiss_kappa, krippendorff_alpha, landis_koch, percent_agreement
from labelagree.quality import annotator_stats, consensus, disputed

EX = Path(__file__).parent.parent / "examples"


def from_counts(rows):
    """Build ratings from per-item category counts (the Fleiss 1971 / Wikipedia layout)."""
    r = {}
    for i, counts in enumerate(rows):
        labels = [str(c) for c, n in enumerate(counts) for _ in range(n)]
        r[f"i{i}"] = {f"r{j}": lab for j, lab in enumerate(labels)}
    return r


def test_cohen_kappa_textbook_value():
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_fleiss_kappa_textbook_value():
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
             [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    k, n = fleiss_kappa(from_counts(table))
    assert n == 10 and k == pytest.approx(0.210, abs=0.001)


def test_alpha_perfect_random_and_missing_data():
    perfect = {f"i{i}": {"a": str(i % 3), "b": str(i % 3), "c": str(i % 3)} for i in range(50)}
    assert krippendorff_alpha(perfect) == pytest.approx(1.0)
    rng = random.Random(0)
    noise = {f"i{i}": {a: rng.choice("xyz") for a in "abc"} for i in range(3000)}
    assert abs(krippendorff_alpha(noise)) < 0.03
    gappy = {k: dict(list(v.items())[: 2 + (i % 2)]) for i, (k, v) in enumerate(perfect.items())}
    gappy["single"] = {"a": "0"}  # one rating: ignored, not an error
    assert krippendorff_alpha(gappy) == pytest.approx(1.0)


def test_alpha_close_to_fleiss_on_complete_data():
    rng = random.Random(3)
    r = {}
    for i in range(2000):
        t = rng.choice("abc")
        r[f"i{i}"] = {x: (t if rng.random() < 0.8 else rng.choice("abc")) for x in "pqr"}
    assert krippendorff_alpha(r) == pytest.approx(fleiss_kappa(r)[0], abs=0.005)
    assert 0 < percent_agreement(r) < 1


def test_consensus_ties_and_disputes():
    r = {"a": {"x": "pos", "y": "pos", "z": "neg"}, "b": {"x": "pos", "y": "neg"},
         "c": {"x": "pos", "y": "neg", "z": "neu"}, "d": {"x": "neu"}}
    c = consensus(r)
    assert c["a"]["label"] == "pos" and c["a"]["support"] == pytest.approx(2 / 3)
    assert c["b"]["label"] is None and c["c"]["label"] is None
    assert [i for i, _ in disputed(c)] == ["c", "b"]  # single-rated d is never "disputed"


def test_annotator_leave_one_out_and_gold():
    r = {f"i{i}": {"good1": "a" if i % 2 else "b", "good2": "a" if i % 2 else "b", "bad": "a"} for i in range(40)}
    st = annotator_stats(r, gold={f"i{i}": ("a" if i % 2 else "b") for i in range(40)})
    assert st["good1"]["agree_with_others"] == 1.0 and st["good1"]["gold_accuracy"] == 1.0
    assert st["bad"]["agree_with_others"] == 0.5 and st["bad"]["gold_accuracy"] == 0.5
    assert st["bad"]["most_skewed_label"] in ("a", "b") and abs(st["bad"]["skew"]) > 0.3


def test_landis_koch_bands():
    assert [landis_koch(v) for v in (-0.1, 0.1, 0.3, 0.5, 0.7, 0.9)] == \
        ["poor", "slight", "fair", "moderate", "substantial", "almost perfect"]


def test_example_end_to_end(tmp_path):
    subprocess.run([sys.executable, str(EX / "make_labels.py")], check=True, capture_output=True)
    js, cons = tmp_path / "r.json", tmp_path / "c.csv"
    assert main([str(EX / "labels.csv"), "--gold", str(EX / "gold.csv"), "--json", str(js),
                 "--consensus", str(cons)]) == 0
    r = json.loads(js.read_text())
    flagged = {k for k, v in r["annotators"].items() if v["flags"]}
    assert flagged == {"ann_e", "ann_f"}
    assert any("neutral" in f for f in r["annotators"]["ann_f"]["flags"])
    assert r["alpha_without_flagged"]["alpha"] > r["krippendorff_alpha"] + 0.1
    assert r["confusions"][0]["labels"] == ["negative", "neutral"]
    with cons.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 600 and any(row["disputed"] == "True" for row in rows)
    assert main([str(EX / "labels.csv"), "--min-alpha", "0.8", "--md", str(tmp_path / "r.md")]) == 1
    bad = tmp_path / "bad.csv"
    bad.write_text("item,who,label\n1,a,x\n")
    assert main([str(bad)]) == 2

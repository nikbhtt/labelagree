"""Write examples/labels.csv and examples/gold.csv: synthetic support-ticket sentiment labels.

600 tickets with a hidden true label; each is labelled by 3 of 6 annotators. Four annotators are
careful (85-92% accurate), one clicks almost at random (45%), one marks anything unclear as 'neutral'.
'neutral' vs 'negative' is the hard boundary. 60 tickets have a gold answer.
"""
import csv
import random
from pathlib import Path

rng = random.Random(11)
LABELS = ["positive", "negative", "neutral"]
ACC = {"ann_a": 0.92, "ann_b": 0.9, "ann_c": 0.87, "ann_d": 0.85, "ann_e": 0.45, "ann_f": 0.7}
HERE = Path(__file__).parent
rows, gold = [], []
for i in range(600):
    true = rng.choices(LABELS, weights=[0.35, 0.4, 0.25])[0]
    hard = rng.random() < 0.25          # ambiguous wording
    for ann in rng.sample(sorted(ACC), 3):
        acc = ACC[ann] - (0.15 if hard else 0)
        if rng.random() < acc:
            lab = true
        elif ann == "ann_f":
            lab = "neutral"
        elif true == "negative" and hard:
            lab = "neutral"
        else:
            lab = rng.choice([l for l in LABELS if l != true])
        rows.append({"item_id": f"tkt-{i:04d}", "annotator": ann, "label": lab})
    if i % 10 == 0:
        gold.append({"item_id": f"tkt-{i:04d}", "label": true})
for name, data, cols in [("labels.csv", rows, ["item_id", "annotator", "label"]), ("gold.csv", gold, ["item_id", "label"])]:
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(data)
print(f"wrote {len(rows)} labels and {len(gold)} gold items")

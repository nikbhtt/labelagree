# labelagree

[![CI](https://github.com/nikbhtt/labelagree/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/labelagree/actions/workflows/ci.yml)

**Know whether your labels are good enough to train or evaluate on.** Before a labelled set goes into fine-tuning or becomes an eval benchmark, you need to know three things:
- whether the annotators actually agree;
- which annotators are dragging quality down;
- which labels the guideline fails to separate.

labelagree answers these from a plain CSV of labels.

- **Agreement**: Krippendorff's alpha (nominal; handles any number of annotators and missing labels), Fleiss' kappa, pairwise Cohen's kappa for every annotator pair, and raw agreement.
- **Annotator quality**:
  - each annotator's agreement and kappa against the *other* annotators' majority (leave-one-out, so nobody agrees with themselves);
  - accuracy on gold items;
  - the label each one over- or under-uses compared with everyone else.

  Annotators below the thresholds are flagged, and alpha is recomputed without them.
- **Guideline gaps**: the label pairs annotators most often split on.
- **Re-label queue**: the items with tied or weak majorities. `--consensus` writes majority labels with support for every item.
- **A gate**: `--min-alpha` fails CI when agreement is too low.

## Input

Long format: one row per label.

```csv
item_id,annotator,label
tkt-0000,ann_c,negative
tkt-0000,ann_a,negative
tkt-0000,ann_f,neutral
```

The column names are configurable with `--item`, `--annotator` and `--label`. Gold answers, if you have them, go in a separate `item_id,label` CSV passed with `--gold`.

## Use

```bash
pip install -e .
labelagree labels.csv                                   # report to stdout
labelagree labels.csv --gold gold.csv --md report.md --json report.json
labelagree labels.csv --consensus consensus.csv         # majority label, support, raters, disputed
labelagree labels.csv --min-alpha 0.667                 # exit 1 below the threshold
```

The default flags are:
- kappa against others below 0.4;
- gold accuracy below 70% (with at least 10 gold items);
- a label used 12 or more points more or less often than by everyone else.

Change them with `--min-annotator-kappa`, `--min-gold-accuracy` and `--max-skew`.

## Example

`python examples/make_labels.py` writes **synthetic** sentiment labels: 600 support tickets, each labelled by 3 of 6 annotators, with 60 gold items. Four annotators are careful. `ann_e` clicks almost at random. `ann_f` marks anything unclear as neutral. A quarter of the tickets are worded ambiguously.

[examples/report.md](examples/report.md) shows the result:
- Alpha is 0.43 (moderate), which is not good enough to train on.
- `ann_e` is flagged for low kappa and 33% gold accuracy.
- `ann_f` is flagged for over-using `neutral`.
- Without those two, alpha rises to 0.62.
- `negative` vs `neutral` is the most common split, so that's where the guideline needs better examples.
- The tickets with three-way ties are queued for re-labelling.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

The tests check the metrics against published values: Cohen's kappa 0.4 on the textbook 2×2 table, and Fleiss' kappa 0.210 on the classic 10-item, 14-rater table. They also cover:
- alpha of 1 for perfect agreement and about 0 for random labels;
- missing data;
- alpha matching Fleiss on complete data;
- ties and disputes;
- leave-one-out annotator scores and gold accuracy;
- the Landis-Koch bands;
- the example end to end.

MIT licensed. Pure standard library.

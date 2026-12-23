# Annotation agreement report

600 items, 1800 labels, 600 items labelled by 2+ annotators.

| Measure | Value | Reading |
|---|---:|---|
| Krippendorff's alpha (nominal) | 0.433 | moderate |
| Fleiss' kappa (600 items) | 0.432 | moderate |
| Raw pairwise agreement | 62.2% | inflated by chance; prefer alpha |
| Alpha without flagged annotators (ann_e, ann_f) | 0.619 | substantial |
| Majority label vs gold (60 items) | 81.7% | |

Alpha of 0.8 or more is usually wanted for training or evaluation labels; 0.667-0.8 supports only tentative conclusions (Krippendorff).

## Annotators

| Annotator | Labels | Agrees with others | Kappa vs others | Gold accuracy | Flags |
|---|---:|---:|---:|---:|---|
| ann_a | 311 | 87% | 0.805 | 76% (n=34) | - |
| ann_b | 297 | 83% | 0.747 | 80% (n=25) | - |
| ann_c | 287 | 80% | 0.699 | 93% (n=29) | - |
| ann_d | 314 | 78% | 0.676 | 78% (n=32) | - |
| ann_e | 299 | 46% | 0.182 | 33% (n=33) | low agreement (kappa 0.182); gold accuracy 33% |
| ann_f | 292 | 73% | 0.601 | 85% (n=27) | over-uses 'neutral' (+16%) |

## Pairwise Cohen's kappa

| Pair | Kappa | Shared items |
|---|---:|---:|
| ann_a / ann_e | 0.099 | 124 |
| ann_d / ann_e | 0.111 | 121 |
| ann_e / ann_f | 0.125 | 115 |
| ann_c / ann_e | 0.153 | 122 |
| ann_b / ann_e | 0.181 | 116 |
| ann_c / ann_f | 0.441 | 106 |
| ann_d / ann_f | 0.497 | 130 |
| ann_c / ann_d | 0.512 | 115 |
| ann_b / ann_f | 0.536 | 121 |
| ann_b / ann_d | 0.565 | 125 |
| ann_a / ann_d | 0.596 | 137 |
| ann_a / ann_f | 0.617 | 112 |
| ann_b / ann_c | 0.663 | 107 |
| ann_a / ann_b | 0.675 | 125 |
| ann_a / ann_c | 0.694 | 124 |

## Labels annotators split on

| Labels | Splits |
|---|---:|
| negative vs neutral | 276 |
| neutral vs positive | 244 |
| negative vs positive | 160 |

Frequent splits usually mean the guideline doesn't separate those labels clearly; add examples.

## Items to re-label (10 shown)

| Item | Votes | Majority |
|---|---|---|
| tkt-0035 | positive 1, negative 1, neutral 1 | tie |
| tkt-0050 | positive 1, negative 1, neutral 1 | tie |
| tkt-0077 | negative 1, positive 1, neutral 1 | tie |
| tkt-0099 | positive 1, negative 1, neutral 1 | tie |
| tkt-0113 | negative 1, neutral 1, positive 1 | tie |
| tkt-0127 | negative 1, positive 1, neutral 1 | tie |
| tkt-0142 | neutral 1, positive 1, negative 1 | tie |
| tkt-0152 | neutral 1, positive 1, negative 1 | tie |
| tkt-0178 | positive 1, neutral 1, negative 1 | tie |
| tkt-0221 | negative 1, neutral 1, positive 1 | tie |

# Open-Vocabulary Superclass Gate

Zero-shot superclass novelty detection using frozen CLIP ViT-H/14 (DFN-5B) scored against
the full ImageNet-1k label set. No training. Produced `../submission_gate_v1.csv`.

## Why

The trained Energy+ViM novelty score reached only **86.68% unseen-superclass accuracy** on the
leaderboard, while superclass overall accuracy is the ranked metric. The 87 training subclass
names in `subclass_mapping.csv` are verbatim ImageNet-1k class names, so an image can be matched
against the whole 1k vocabulary instead: if its best-matching name is not a bird, dog, or reptile,
it belongs to a novel superclass. This is a semantic test rather than a geometric one.

Note: this competition labels **amphibians (ImageNet 25-32) as `reptile`** — subclasses 29, 34, 50,
61, 63, 69 and 72 are salamanders, frogs, newts and an axolotl, all with `superclass_index=2`.
Grouping them as `other` costs ~27% of reptile accuracy.

## Pipeline

```bash
python vocab_gate.py --split train     # validate the gate on labelled training images
python vocab_gate.py --split test      # score the 11,180 test images
python combine.py                      # gate superclass + existing ensemble subclass -> CSV
```

`vocab_gate.py` caches the 1000x80-prompt text classifier to `textclf_*.pt`; the first run takes
~15 min to build it, later runs reuse it. `reanalyze.py` re-scores cached logits with corrected
group/name mappings without re-embedding. `featdump.py` caches ViT-H image embeddings.

## Measured results

| Check | Result |
|---|---|
| Superclass accuracy on 6,288 training images | **99.92%** (bird 100.00, dog 100.00, reptile 99.79) |
| False-novel rate on knowns | **0.08%** |
| Novel-superclass rate on the test set | **28.30%** vs 28.27% implied by the official baseline |
| Superclass labels changed vs the previous submission | 534 (431 seen->novel, 98 novel->seen) |

The 28.27% target is derived from the baseline table, not given to the gate:
`80.42 = (1-f)*99.14 + f*32.91` -> f = 3160/11180. The gate independently lands within 4 images.

## Experiments that did NOT work

Kept for the report; each is a measured negative result.

- `subprobe.py` — a ViT-H logistic probe is better closed-set (**98.11%** vs 96.65% ConvNeXt-S) but
  much worse open-set (68.42/82.29 seen/novel vs the ensemble's 76.86/97.52). The trained subclass
  head is kept; the gate is used for superclass only.
- `frozen_test.py` — freezing both backbones loses on 6 of 7 metrics, most sharply on
  unseen-superclass accuracy (74.26% vs 91.56%). Fine-tuning earns its keep.
- `priormatch_val.py` — forcing the predicted novel rate onto the true rate improves cross-entropy
  (super CE 0.4242 -> 0.3621) but costs accuracy (super overall -2.63, unseen -24.05). Rate matching
  is a CE optimisation, not an accuracy one, and the leaderboard ranks on accuracy.
- `--cal_balance --cal_seen_weight 1.25` — raises seen-subclass accuracy by +9.89 but drops unseen
  by -15.86. Weighted to the test mix (21.25% seen / 78.75% novel) that is a ~10 point net loss.

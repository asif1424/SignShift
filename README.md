# SignShift

**Detecting and removing sign-reversing directions in frozen pretrained representations.**

Classifiers trained on frozen embeddings often rely on directions whose relationship with the
label holds in most training data but reverses in a minority of it. SignShift does three things:

1. It estimates each direction's label effect separately in each training environment.
2. It flags directions whose effect is significant with **opposite signs** in different environments.
3. It projects those directions out and refits a linear classifier.

The idea comes from cross-study sign reversals in multi-study gene-expression data
([Cross-study-sign-](https://github.com/asif1424/Cross-study-sign-)).

📓 **Notebook (with outputs):** [`SignShift.ipynb`](SignShift.ipynb)

## Status

| | |
|---|---|
| Implemented | SignShift and 4 variants; baselines ERM, GroupDRO, JTT, IRM, ISR-Mean, DFR; paired bootstrap tests; ablations |
| Datasets supported | Waterbirds, CelebA, CivilComments, MultiNLI, Camelyon17, ACS Income, FMoW |
| **Results so far** | **Waterbirds only** (CLIP ViT-B/32 and ResNet-50 embeddings) |
| Not yet run | Datasets with several environments (Camelyon17, ACS Income): these are the ones that can tell SignShift apart from ISR-Mean |

## Results on Waterbirds

Test accuracy (%), mean ± s.d. over 5 seeds. Each seed fits every method on a random 90% of the
training set. *Average* is weighted by training group proportions, the standard convention for Waterbirds.

| Method | CLIP worst-group | CLIP average | ResNet-50 worst-group | ResNet-50 average |
|---|---|---|---|---|
| ERM | 51.3 ± 2.1 | 95.6 ± 0.5 | 63.1 ± 0.4 | 96.4 ± 0.3 |
| GroupDRO | 79.3 ± 1.1 | 92.3 ± 0.3 | 81.8 ± 0.6 | 95.0 ± 0.3 |
| JTT | 56.4 ± 1.5 | 92.1 ± 0.1 | 65.9 ± 2.1 | 95.4 ± 0.9 |
| IRM | 67.2 ± 0.8 | 94.4 ± 0.1 | 73.4 ± 0.5 | 95.5 ± 0.1 |
| ISR-Mean | 70.0 ± 1.0 | 94.1 ± 0.2 | 73.9 ± 0.8 | 95.3 ± 0.4 |
| DFR | 84.0 ± 0.7 | 84.2 ± 0.6 | **87.3 ± 0.9** | 91.0 ± 1.7 |
| SignShift-proj | 70.1 ± 1.0 | 94.0 ± 0.2 | 73.7 ± 0.9 | 95.2 ± 0.4 |
| SignShift-pen | 66.3 ± 0.9 | 95.2 ± 0.2 | 73.7 ± 0.5 | 95.9 ± 0.1 |
| SignShift+DFR | **85.1 ± 1.1** | 85.7 ± 1.5 | 87.2 ± 1.1 | 91.2 ± 1.4 |
| SignShift-coord (ablation) | 47.1 ± 1.0 | 94.8 ± 0.2 | 64.9 ± 1.6 | 96.2 ± 0.2 |
| ERM (no group labels) | 51.1 ± 2.8 | 95.9 ± 0.4 | 62.6 ± 0.5 | 96.9 ± 0.0 |
| SignShift (no group labels) | — | — | 43.5 ± 0.5 | 92.8 ± 0.4 |

The last row has no CLIP result because SignShift (no group labels) found no sign-reversing direction with CLIP.

**Paired comparisons** (difference in test worst-group accuracy, A − B, in points). Each 95% interval
comes from resampling test examples within each group. It covers test-set uncertainty only, not
variation across seeds.

| Backbone | A − B | Difference | 95% interval | Seeds where A is better |
|---|---|---|---|---|
| CLIP | SignShift+DFR − DFR | +1.2 | [0.6, 1.6] | 3/5 |
| CLIP | SignShift-proj − ISR-Mean | +0.1 | [−0.3, 0.6] | 2/5 |
| CLIP | SignShift-proj − ERM | +18.8 | [16.2, 21.5] | 5/5 |
| ResNet-50 | SignShift+DFR − DFR | −0.1 | [−0.3, 0.2] | 1/5 |
| ResNet-50 | SignShift-proj − ISR-Mean | −0.2 | [−0.6, 0.2] | 1/5 |
| ResNet-50 | SignShift-proj − ERM | +10.6 | [8.7, 12.6] | 5/5 |

### What these results show

- **One direction, large effect.** SignShift finds one sign-reversing direction per backbone. It
  carries only 4.6% (CLIP) and 3.2% (ResNet-50) of ERM's squared weight. Removing it raises
  worst-group accuracy over ERM by 18.8 and 10.6 points, in every seed.
- **No difference from ISR-Mean.** With two environments, SignShift and ISR-Mean remove essentially
  the same direction, as expected: with two environments the variation of the label effect is
  one-dimensional, so both methods remove it. Waterbirds therefore checks the
  implementation but cannot test the reversal criterion.
- **Small, not established gain over DFR.** SignShift+DFR exceeds DFR by 1.2 points with CLIP, but
  only in 3 of 5 seeds. With ResNet-50 there is no difference.
- **Negative results:**
  - Scoring principal coordinates one by one does not work, because PCA mixes spurious and
    predictive features.
  - Environments inferred from ERM errors do not work: no direction was found with CLIP, and the
    one found with ResNet-50 was harmful.

  For now, the method needs group or environment labels.

<p align="center">
  <img src="figures/figure1_measurement.png" width="80%"><br>
  <img src="figures/ablations.png" width="95%">
</p>

## Method in brief

For environment *e* and class *c*, the label effect is δ<sub>e</sub> = mean(x | y = c, e) − mean(x | y ≠ c, e).

- **Stability.** For a direction *u*, s(u) = |Σ<sub>e</sub> d<sub>e</sub>(u)| / Σ<sub>e</sub> |d<sub>e</sub>(u)|,
  where d<sub>e</sub> is the standardised effect. s = 1 means the same sign in every environment;
  s ≈ 0 means the signs cancel.
- **Candidate directions** are the top singular vectors of the centred δ<sub>e</sub>.
- **Sign-reversing directions** are candidates with s < 0.5 and |t| ≥ 3 with opposite signs in two
  environments. They are projected out, the effects are recomputed, and this repeats for up to *R* rounds.

Variants:

| Variant | What it does |
|---|---|
| SignShift-proj | Projects the sign-reversing directions out and retrains |
| SignShift-pen | Keeps all directions but penalises each candidate by λ(1 − s) |
| SignShift+DFR | Runs DFR after the projection |
| SignShift-coord | Ablation: scores each principal coordinate separately |
| SignShift (no group labels) | Uses environments inferred from ERM's errors |

## Reproducing

1. Open `SignShift.ipynb` in Google Colab and select a GPU runtime (results above: T4).
2. Set `DATASETS` in Section 0 (default `["waterbirds"]`).
3. Run all cells.

Embeddings and results are cached in Google Drive (`MyDrive/SignShift/`).

- **Run time:** once embeddings are extracted, each Waterbirds backbone takes about 5 minutes for
  5 seeds.
- **First step:** Section 7 always runs a synthetic check first. With one planted spurious subspace,
  SignShift finds exactly one direction and reaches 89.2% worst-group accuracy, against 60.9% for ERM.

`signshift.py` is the same code as a plain script (jupytext percent format).

## Repository layout

```
SignShift.ipynb          Colab notebook with outputs (the run reported here)
signshift.py             same code as a script
results/                 main table, paired tests, synthetic check (copied from the notebook output)
figures/                 measurement, ablation and diagnosis figures
```

`figures/diagnosis.png` has only two points (one per backbone) and is not interpreted.

## Limitations

- **One dataset with two environments.** The main claim, that the reversal criterion helps when
  there are many environments, is untested.
- **Last-layer linear classifiers on frozen embeddings.** The numbers are not comparable with methods
  that fine-tune the backbone.
- **Validation group labels.** Hyperparameter selection uses them for all group-aware methods, as is
  standard for this benchmark.

## License

MIT

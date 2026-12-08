# Experiments

All runs are tracked in MLflow on DagsHub, experiment **`waste-classifier`**:
https://dagshub.com/yorgobf/waste-classifier-mlops.mlflow/#/experiments/1

## Primary metric: eval macro-F1

**Macro-F1 on the held-out eval split** (712 images, identical in every data version) is the single number used
to compare and promote models. Higher is better.

**Why macro-F1 and not accuracy:**
- **The classes are uneven.** Plastic has 921 images and Textile Trash has 318. Accuracy is dominated by the big
  classes: a model could be poor on Textile Trash and still have high accuracy.
- **Macro-F1 averages the F1 of the 9 classes with equal weight**, so a weak class pulls the score down visibly.
  F1 itself balances precision and recall, so it punishes both missing a class and over-predicting it.
- **The app's users care about every bin.** A Textile Trash item put in recycling contaminates it just as much as
  a misplaced plastic bottle. Every class matters equally to the user, and macro-F1 matches that.

Per-class F1 (`eval_f1_<Class>`) is logged too, so a regression in one class is visible even when the average
looks fine.

## Quality gates

Defined **before** any continuous-training comparison and kept in one place, [`ml/config.py`](config.py), which CT
reads. Each value can be overridden with an environment variable of the same name.

| Gate | Value | Env var | Meaning |
|---|---|---|---|
| Quality floor | **0.80** | `QUALITY_FLOOR` | A candidate below 0.80 eval macro-F1 is never promoted, even when there is no champion (initial release). |
| Minimum improvement | **+0.02** | `MIN_IMPROVEMENT` | A candidate must beat the champion's eval macro-F1 by at least 0.02, measured on the same eval set. |

**Why 0.80 for the floor:** the baseline (run A: frozen backbone, head only, v1 data) scored **0.821**. Any normal
training run of this setup should clear 0.80. A run below it means something went wrong: bad data that slipped
past validation, a broken preprocessing change, or a training bug. The floor sits about 0.02 under the baseline,
so normal run-to-run noise doesn't trip it.

**Why +0.02 for the improvement:** retraining always produces a slightly different score. Requiring a real margin
avoids swapping the production model for one that is only better by chance, which would make every deployment
a coin flip.

## Retraining rule

Implemented in `ml.config.should_retrain`. CT retrains when **any** of these holds:

1. **There is no champion yet**: initial release.
2. **The selected dataset version differs from the champion's `dataset_version` tag**: there is new data.
3. **The champion has degraded**: re-scored on the current eval set, its macro-F1 is more than
   **0.05** (`RETRAIN_DROP_THRESHOLD`) below the `eval_macro_f1` logged when it was trained.

Otherwise CT keeps the champion and stops without training.

## Runs

Both runs use the same code (`git_sha` `d46c4ee`, `git_dirty=false`) and the same data: **v1**
(`dvc_md5` `7c62cc1de8d88a2bd257d8747d000f2d.dir`). The training set is 2,182 images, the validation set 242
(10% of the v1 train split) and the eval set 712. Both use seed 42, batch size 32, at most 8 epochs, and early
stopping with patience 3 on val macro-F1.

| Run | Setup | Trainable params | Best epoch | Eval macro-F1 | Eval accuracy | Train time |
|---|---|---:|---:|---:|---:|---:|
| [A: baseline](https://dagshub.com/yorgobf/waste-classifier-mlops.mlflow/#/experiments/1/runs/1a9058df31e34088850710c0155751ad) | head only, lr 1e-3 | 1.24 M | 3 (early stop at 6) | 0.8214 | 0.8174 | 7.8 min |
| [B: tuned](https://dagshub.com/yorgobf/waste-classifier-mlops.mlflow/#/experiments/1/runs/3b127c2de6ed47e384ea4b2740961da9) | last 2 blocks unfrozen, lr 3e-4 | 2.19 M | 8 | **0.8604** | **0.8525** | 14.1 min |

Per-class eval F1:

| Class | A | B |
|---|---:|---:|
| Cardboard | 0.720 | 0.819 |
| Food Organics | 0.926 | 0.938 |
| Glass | 0.759 | 0.886 |
| Metal | 0.812 | 0.821 |
| Miscellaneous Trash | 0.757 | 0.773 |
| Paper | 0.877 | 0.878 |
| Plastic | 0.786 | 0.828 |
| Textile Trash | 0.796 | 0.848 |
| Vegetation | 0.961 | 0.955 |

**What the runs show:**
- **A overfits quickly.** After epoch 3, train loss keeps falling but val loss rises, and early stopping keeps
  the epoch-3 weights. With the backbone frozen, the head alone cannot adapt the ImageNet features to waste photos.
- **B's settings target that.** Unfreezing the last 2 blocks lets the highest-level features adapt. The lower
  learning rate (3e-4) avoids wrecking the pretrained weights. B gains **+0.039 macro-F1**, and every class except
  Vegetation (already at 0.96) improves, most of all Cardboard (+0.10) and Glass (+0.13). Miscellaneous Trash
  stays the weakest class (0.77), which makes sense: it's a catch-all with no consistent look.
- **B was still improving at epoch 8**, so more epochs might help. That is held back by the time budget below.

**Dev champion:** run B is registered as **`waste-classifier-dev` version 1** with alias **`@champion`**. It has the
higher eval macro-F1 and is above the 0.80 floor. Re-scoring it through the alias with
`python -m ml.evaluate --model-uri models:/waste-classifier-dev@champion` reproduces 0.8604 exactly. The
production name `waste-classifier` stays empty until the CT workflow does the initial release.

## Training time (CPU budget)

Measured on a 10-core Apple-silicon Mac (PyTorch CPU build, which has no oneDNN acceleration on macOS):

| | Epoch time on v1 | Full run on v1 | Estimate on v2 (1.67× the images) |
|---|---:|---:|---:|
| A (head only) | ~77 s | 7.8 min (stopped at 6 epochs) | ~13 min for 6 epochs |
| B (2 blocks) | ~105 s | 14.1 min (8 epochs) | ~23 min for 8 epochs |

Data loading is not the bottleneck (about 2.5 s per epoch). **About 89% of the time goes to the frozen part of the
backbone**, which computes the same features every epoch. The plan targets about 15 minutes on a GitHub Actions
CPU runner. Linux x86 runners do have oneDNN, so their speed has to be measured once the CT workflow exists.
If they are too slow, the options in order are:
1. Compute the frozen layers' output once per dataset version and train only the unfrozen blocks and head on it
   (the biggest win; it loses the random augmentation)
2. Fewer epochs or a lower patience
3. Head-only training (setup A) in CT

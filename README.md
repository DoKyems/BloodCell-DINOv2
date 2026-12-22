# Blood cell classification with DINOv2

**Individual course project · Hansung University · Sep – Dec 2025**

How much of a model’s response to a small perturbation survives when the image is saved to disk? I trained two classifiers on eight peripheral blood cell classes and compared the original FGSM evaluation with a second test using the archived PNG files.

[Training](src/train.py) · [Results](#two-ways-to-test-the-same-checkpoints) · [Per-class accuracy](results/class_accuracy.csv) · [Check the numbers](#check-the-numbers) · [Run locally](#run-locally)

| FGSM at 1/255 | FGSM at 8/255 |
| :---: | :---: |
| [![Original terminal output at 1/255 with a breakdown by blood cell class](docs/fgsm-1.png)](docs/fgsm-1.png) | [![Original terminal output at 8/255 with a breakdown by blood cell class](docs/fgsm-8.png)](docs/fgsm-8.png) |

*Original terminal captures from my course report, pages 6–7. These are the fine-tuned model’s floating-point evaluations. Select a panel to read the class counts.*

The average hides a large difference between classes. When ε increases from 1/255 to 8/255, basophil accuracy drops from 78.77% to 21.23%, while platelet accuracy changes from 98.93% to 94.31%. Both panels use the same 146 basophils and 281 platelets.

## Experiment design

I used a pretrained **DINOv2 ViT-S/14** as the feature extractor. Each PBC image is converted to RGB, resized to 224 × 224 and normalized with ImageNet channel statistics. A linear head maps the representation to eight class scores.

| Stage | Trainable layers | Training signal | Checkpoint selection in this code |
| :--- | :--- | :--- | :--- |
| Baseline | Eight-class head | Cross-entropy on clean images | Lowest validation loss |
| Adversarial fine-tuning | Head, last two transformer blocks and final normalization | Equal weights on clean and FGSM cross-entropy | Highest FGSM validation accuracy |

The second stage starts from the clean checkpoint. For each batch, I use the sign of the loss gradient with respect to the normalized image to create a second view at ε = 1/255. Both views keep the original class label. The code computes the gradient in evaluation mode, then switches back to training mode for the parameter update.

Two things change together here, the training examples and the number of trainable layers. Isolating the effect of FGSM would require another clean run with the same layers unfrozen.

### Training curves from the original runs

[![Training and validation loss and accuracy for the clean baseline](docs/clean_training_plot.png)](docs/clean_training_plot.png)

The frozen-backbone run recorded a minimum validation loss of 0.1144. [Inspect the clean training log](results/clean_log.csv).

<details>
<summary><b>Adversarial fine-tuning loss</b> · 14 epochs</summary>

[![Original fine-tuning loss figure from page 6 of the report](docs/fgsm-loss.png)](docs/fgsm-loss.png)

The loss rises briefly around epochs 10–11. The archived [epoch log](results/adv_log.csv) records clean and perturbed validation accuracy separately. The figure above is the loss panel from the submitted report. The [original plot export](docs/adv_training_plot.png) left its accuracy panel blank.

</details>

## Two ways to test the same checkpoints

**Original evaluation.** Each classifier saw floating-point inputs perturbed using its own gradients. Epsilon is measured after normalization. The first two columns below come from the [course report](results/reported_accuracy.csv).

**PNG replay.** Both classifiers saw the same saved 8-bit images, generated with the fine-tuned model. The baseline therefore sees a perturbation transferred from another model. The [replay table](results/accuracy.csv) covers 2,048 test images per condition.

| ε | Original · baseline | Original · fine-tuned | PNG replay · baseline | PNG replay · fine-tuned |
| :--- | ---: | ---: | ---: | ---: |
| Clean | 96.04% | 98.00% | 95.95% | 98.00% |
| 0.5/255 | 31.79% | 94.43% | 96.04% | 98.00% |
| **1/255** | **1.70%** | **90.04%** | **96.04%** | **98.00%** |
| 2/255 | 0.39% | 80.66% | 96.04% | 98.00% |
| 4/255 | — | 68.21% | 68.70% | 66.11% |
| 8/255 | 0.29% | 56.10% | 60.25% | 55.08% |

The dash marks an unreported value. The clean baseline differs by 0.09 percentage points between the two records. The cause remains unresolved.

### Why do three rows repeat?

The [input audit](results/pixel_audit.json) pairs each saved file with its sample index. **All 2,048 PNGs at 1/255 and 2/255 are byte-for-byte identical to their counterparts at 0.5/255.** Of those, 1,895 also match the resized clean images pixel for pixel. Conversion to 8-bit RGB can discard small changes. The audit cannot establish why the other 153 images differ from their clean counterparts.

At 8/255 the checkpoints disagree on 688 images. The baseline gets 1,234 correct and the fine-tuned model gets 1,128. That reversal illustrates why the source of the perturbation and the stored representation matter. The replay measures performance on one fixed archive. It cannot establish which model is more robust to a fresh attack.

## Check the numbers

With Python 3.10+ and the standard library, run this from the repository root.

```sh
python verify_results.py
```

The [checker](verify_results.py) reconciles all 96 class rows with the 12 model totals and checks the five PNG audit summaries. It operates on the published aggregates. Repeating inference or comparing the actual pixels requires the original files.

## Run locally

The scripts are a cleaned-up version of the course code. The original images, predictions for individual samples and trained weights are excluded. A new training run will produce its own checkpoints and may give different results.

```sh
python -m pip install -r requirements.txt
python src/train.py --clean-root PBC --out runs/clean
python src/train.py --clean-root PBC --fgsm --init runs/clean/best.pth --out runs/adv
```

Use a fresh output directory for each run. The first stage downloads the pretrained backbone through `timm`. Under each of `PBC/Train`, `PBC/Val` and `PBC/Test`, use the [class names and order](src/models.py) below.

```text
basophil  eosinophil  erythroblast  ig  lymphocyte  monocyte  neutrophil  platelet
```

To compare checkpoints, copy the two `best.pth` files into `weights/` as `clean_model.pth` and `robust_model.pth` respectively. Replace `sample.png` with an image of your own.

```sh
python src/compare.py sample.png --weights weights --device cpu
```

<details>
<summary>Replay an existing archive and check its pixel values</summary>

[Evaluation](src/evaluate.py) expects the same eight class folders under each of `data/eps_0.5-255`, `data/eps_1-255`, `data/eps_2-255`, `data/eps_4-255` and `data/eps_8-255`. The [pixel audit](src/audit_inputs.py) additionally expects the original `adv_BATCH_OFFSET.png` convention, a batch size of 64 and the same sorted test order. Keep the original 224 × 224 RGB PNGs for this check.

```sh
python src/evaluate.py --data data --clean-dir PBC/Test --weights weights --out runs/replay
python src/audit_inputs.py --data data --clean-dir PBC/Test --out runs/replay/pixel_audit.json
```

These commands evaluate pre-existing files. They do not recreate the original floating-point sweep.

</details>

[Baseline training log](results/clean_log.csv) · [Fine-tuning log](results/adv_log.csv) · [Model definitions](src/models.py)

This is a classification experiment on a course dataset. It has no clinical validation.

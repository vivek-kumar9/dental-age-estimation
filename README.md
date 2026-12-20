# Dental age estimation from panoramic radiographs

Predicting a child's chronological age from one panoramic dental radiograph, with a ConvNeXt-Tiny backbone and a label-distribution head.

B.Tech project (TXD 401) at IIT Delhi, supervised by Prof. Sourabh Ghosh, done with Nikhil Mishra. The radiographs came from Lady Hardinge Medical College through Dr. Pravesh Mehra.

## Where it got to

36 radiographs, children aged 6 to 16, 18 girls and 18 boys. Every number here is out-of-fold: 5 folds by 5 seeds, the same folds for every model, final weights fixed in advance, nothing chosen by looking at the validation fold.

| model | MAE (y) | sd over seeds | within 1 y | CCC |
|---|---|---|---|---|
| predict the mean | 2.87 | - | - | - |
| predict the mean for that sex | 2.87 | - | - | - |
| A0, the model I started from | 1.44 | 0.13 | 39% | 0.82 |
| A2, clean crops + retuned training | 1.01 | 0.06 | 57% | 0.92 |
| **E, A2 pre-trained on a public set** | **0.92** | **0.03** | **62%** | **0.94** |

E is the one I kept. Against A0 it is worth 0.52 years (95% CI 0.25 to 0.82, p = 0.0002), and the gap is well clear of the seed-to-seed noise.

Against the Demirjian chart it is a draw, and I want to be straight about that. On the 26 images that have a chart age, E gets 0.96 y and the chart gets 1.01 y. The difference is +0.046 y, CI -0.32 to +0.39, p = 0.81. With errors this variable I would need roughly 114 images to detect a 0.25-year difference at 80% power. 36 images cannot settle it. "Matches the chart without needing a trained examiner" is as far as this data goes.

![predicted vs true, Bland-Altman, bias by age](results/figures/E_figures.png)

The model is close to unbiased overall (+0.02 y) but it still reads the oldest children young: mean signed error is about -0.5 y in the oldest third and around +0.4 y in the youngest third. Weighting rare ages up in the loss (rung E_w) barely moved it, +0.008 y, p = 0.43.

## How it works

Each film is cropped by hand to the teeth and jaws, so no border, patient header, clinic footer or scale bar reaches the network. Then grayscale, long side capped at 1400 px, CLAHE, back to three channels.

The network predicts a distribution over age bins (4 to 22 years in 0.25-year steps) rather than a single number. Loss is KL divergence against a Gaussian soft label plus an L1 term on the distribution's mean. Sex goes in through a small MLP branch and is concatenated to the pooled image features. Training is 40 epochs of AdamW with cosine schedule, 3 frozen epochs first, mixup, EMA weights, and horizontal-flip TTA at prediction time.

Rung E adds one step before all of that: pre-train the same network on [Zenodo record 16745408](https://zenodo.org/records/16745408), 296 public panoramic radiographs aged 9 to 19 (CC BY 4.0). Those images are much smaller than ours and visibly blurrier once upscaled, so whether the outside data helps at all was the open question. It does, and it is the single largest gain in the whole ladder.

The Demirjian age is never an input. It is only ever a comparator.

## What is in here

```
notebooks/model1_v4_kaggle.ipynb   the full run, as executed on Kaggle
data/labels.csv                    age, sex, Demirjian age, batch
data/crops.csv                     hand-drawn crop boxes, midline, occlusal line
results/report.txt                 the printed report from the run
results/ladder.csv                 every model, every metric
results/splits.csv                 the exact folds, so the comparisons stay paired
results/figures/                   plots only
```

## What is not in here, and why

The radiographs are paediatric patient images from a hospital. They are not in this repository and will not be, regardless of how convenient that would make reproduction. The same goes for any figure that renders them: the crop contact sheet and the Grad-CAM overlays were in the notebook when it ran and have been stripped from the committed copy.

The labels stay because they carry no identifiers, just an image number, sex, age and Demirjian age.

Trained weights are also kept out. They were fitted on 36 patient radiographs and I would rather not publish a model that was, even faintly, shaped by images I cannot publish.

See [docs/data-policy.md](docs/data-policy.md).

## Caveats I would raise before anyone cites this

- 36 images. Everything above is a small-sample result and the confidence intervals say so.
- Rung E was picked as primary from the previous run, on these same 36 images. Its numbers here are a confirmation, not an independent test.
- The 10 newest images have no Demirjian age, so every chart comparison runs on 26.
- The old and new images differ in how they were captured, scanned film against digital screenshots. The model does slightly better on the new ones (0.82 y against 0.95 y), which may be image quality rather than anything about the children.

## Running it

The notebook runs as-is on Kaggle or Colab and will tell you what it is missing. It needs a GPU; on CPU a full run takes over a day. It expects `XRayImages.zip` (not distributed) and optionally the Zenodo zip for rung E. Results are written per seed, so an interrupted run picks up where it stopped.

A proper Python package is being pulled out of the notebook, module by module. That work is in progress.

## Licence

MIT for the code. The data is not mine to licence.

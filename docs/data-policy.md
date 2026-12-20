# Data policy

## The radiographs are not here

The 36 panoramic radiographs are paediatric patient images, shared for this project by
Lady Hardinge Medical College through Dr. Pravesh Mehra. They are not in this repository,
they will not be added, and no issue or pull request asking for them will be accepted.

This also rules out two figures the notebook produces when it runs:

- `crops_check.png`, the contact sheet of all 36 crops
- `E_gradcam.png` and `E_w_gradcam.png`, Grad-CAM heatmaps drawn over the radiographs

Both were present in the notebook output and have been stripped from the committed copy.
If you run the notebook yourself with your own images, they will reappear locally. Check
your `.gitignore` before committing anything from `runs/`.

## What is here

`data/labels.csv` and `data/crops.csv`.

Labels carry an image number, sex, age as written on the film, chronological age in decimal
years, Demirjian age where it exists, and which batch the image came from. No names, no
patient IDs, no dates of birth, no clinic references. An age in years and months is not an
identifier on its own.

Crop boxes are fractions of each image plus two line positions. They describe geometry and
nothing about a patient.

Ten of the 36 images have no Demirjian age. The hospital did not supply a chart reading for
the newer batch, so every comparison against the chart runs on the 26 that have one.

## Trained weights

Also kept out. Three checkpoints exist from the final model, one per seed, around 55 MB each
at half precision. They were fitted on patient radiographs. The risk of recovering a training
image from a 28M-parameter regression model is low, but it is not zero and there is no good
reason to take it for a project that gains nothing by publishing them.

If you want to reproduce the model, the notebook trains it from scratch.

## Using this on your own data

The pipeline is not tied to this dataset. Point it at your own radiographs with a labels CSV
in the same shape and crop boxes drawn around the teeth and jaws. Nothing in the code assumes
36 images, though the fold logic will complain if a stratum ends up smaller than the fold count.

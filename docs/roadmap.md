# Roadmap

The work lives in one Kaggle notebook, which is fine for running experiments on a GPU and bad
for everything else. Nothing is importable, nothing is testable, and changing the fold logic
means scrolling past the model definition to find it.

So the notebook is being pulled apart into `src/dental_age/`, one module at a time. The rule for
every step: behaviour does not change. The module is lifted out, given a signature that does not
depend on notebook globals, and the notebook keeps working. Where a function silently depended on
`AGES`, `SEX`, `N` or `RUNS`, those become arguments.

Order matters. Each module below only depends on ones above it.

- [x] **1. Initial import.** Notebook as run, labels, crop boxes, results, README, data policy.
- [x] **2. Package skeleton and config.** `pyproject.toml`, `src/dental_age/__init__.py`, and `config.py` holding the settings dict and path resolution that cells 0 to 2 do inline.
- [ ] **3. `labels.py`.** `parse_age` and label loading, from cell 5. The two assertions in that cell become real checks that raise with a useful message.
- [ ] **4. `preprocess.py`.** `open_photo`, `shrink`, `clahe_gray`, `clahe_rgb`, `clean_crop`, `jaw_halves`, from cell 8. Build the four image variants through a function instead of a module-level loop.
- [ ] **5. `metrics.py`.** `lin_ccc`, `agreement_metrics`, `boot_ci`, `paired_test_from_d`, `paired_from_seeds`, `power_t`, `n_required`, `interval_coverage`, `pred_sd`, from cell 11.
- [ ] **6. `baselines.py`.** The leave-one-out mean baselines and `loo_chart_baselines`, from cells 11 and 13.
- [ ] **7. `splits.py`.** `make_strata`, fold generation, `fold_idx`, from cell 15. Splits must stay reproducible from a seed alone.
- [ ] **8. `datasets.py`.** `soft_labels`, `build_tf` and the three augmentation profiles, `WholeDS`, `HalvesDS`, from cells 17.
- [ ] **9. `model.py`.** `AgeNet`, `LDLLoss`, `EMA`, `age_weighter`, `cosine_warmup`, from cell 17.
- [ ] **10. `train.py`.** `fit` and `train_fold`, from cell 17. The longest one. Keep the EMA-at-last-epoch rule and do not add any validation-based selection.
- [ ] **11. `rungs.py` and `configs/`.** Rung definitions from cell 19, moved to YAML so a new experiment is a config file rather than a dict literal.
- [ ] **12. `runners.py`.** `run_finetune`, `run_ridge`, `load_rung`, `finish`, from cell 21, including the resume-from-saved-seed behaviour.
- [ ] **13. `zenodo.py`.** The pre-training stage from cells 22 and 23, including the held-out sanity check.
- [ ] **14. `report.py`.** The ladder table, `group_report`, `bland_altman` and the figure code, from cells 29 and 31.
- [ ] **15. `predict.py` and `scripts/predict_one.py`.** `load_final` and `predict_new` from cell 27, as a command-line tool that takes one image, a sex and a crop box.
- [ ] **16. Tests, part one.** Age parsing against the awkward strings in the labels, metric identities (CCC against a known case, bootstrap CI covering), and the permutation test on data with no real difference.
- [ ] **17. Tests, part two.** Folds are reproducible and every image appears exactly once per seed, soft labels sum to one, crop geometry stays inside the image, and a two-epoch smoke run on synthetic images completes.
- [ ] **18. `docs/methods.md` and a final README pass.** Write up the method properly, with the ladder and the power calculation, and point the README at it.

## Not on this list

Model 2, the residual model that predicts the gap between chronological and Demirjian age,
is on hold. It needs a Demirjian reading for each image and the newest ten do not have one.
It picks back up in BTP Part 2 if the chart ages arrive.

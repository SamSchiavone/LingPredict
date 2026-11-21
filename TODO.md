# LingPredict extension: TODO

Goal: extend the Erdős Fall 2025 team project with a statistically validated comparison of models, then PyTorch models (a feature model and a knowledge-tracing sequence model), all evaluated on the official SLAM 2018 split.

## Before you start

- [ ] Fork the team repository on GitHub and name the fork LingPredict.
- [ ] Add a line at the top of the README: this repository extends the Erdős Institute Fall 2025 team project, with a link to the original and credit to the team.
- [ ] Add generated data to `.gitignore`. Some files under `data/` are tracked (the Wordbank CSVs and fits), so ignore the generated files rather than the whole folder:
  ```
  data/raw/data_*/
  data/raw/*.zip
  data/processed/*_slam*.parquet
  data/processed/*_subset_*
  data/processed/tokens_*.parquet
  ```

## Task 1: validate the improvement with bootstrapping

The current comparison: the "enhanced" gradient-boosted model has AUC 0.799 against 0.787 for the base model. Find out whether that gap is real.

### 1a. Fix the data splits first

Two problems in the current pipeline make the reported numbers in-sample:

- [ ] `src/models/dataset_subsets.py` reads only `train_slam_with_features.parquet` and writes it out as the train, dev, and test subsets. The three `*_subset_l1-en_l2-es_plus.parquet` files are byte-identical, so the models are evaluated on their own training data (which is also why the dev and test AUCs match exactly). Fix: load each split's own `{split}_slam_with_features.parquet` inside the loop.
- [ ] `src/models/edit_distance.py` keeps a pilot sample of `N_PILOT = 50` unique tokens. Models trained on 50 words can memorize word-level features such as AoA. Fix: run on all tokens, or at least on a much larger sample, and apply the same filter to every split.
- [ ] Rerun `run_all.sh` and record the new dev and test AUCs for both models. The 0.787 vs 0.799 numbers may change a lot.

### 1b. Save predictions

- [ ] Have `LG_model.py` and `HGB_model.py` write per-token predictions for dev and test: `user`, token ID, `token_wrong`, and the predicted probability for each model. One parquet file per model and split, under `results/predictions/`.

### 1c. Paired cluster bootstrap

- [ ] Write `src/eval/bootstrap.py`. For B = 2000 resamples (fixed seed):
  1. Resample **users** with replacement, keeping all of each sampled user's tokens. Tokens from the same learner are correlated, so resampling individual tokens gives intervals that are too narrow.
  2. On each resample compute AUC for both models and the difference ΔAUC, using the same resample for both (paired).
  3. Report the point estimate and 95% percentile interval for each AUC and for ΔAUC.
- [ ] The improvement holds up if the interval for ΔAUC excludes 0.
- [ ] Also run a token-level bootstrap and DeLong's test, and show how much narrower they are. That makes the case for the cluster bootstrap.
- [ ] Do the same for AP (threshold-free, like AUC), and for F1 and recall at the threshold chosen on dev. These are the four metrics the mentor named (AUC, AP, recall, F1).

### 1d. Isolate AoA

The enhanced model adds five features (`category`, `median_aoa_p`, `levdistfrac`, `src_freq_lm`, `dest_freq_lm`), so its gain is not the gain from AoA alone.

- [ ] Add an "enhanced without AoA" run that drops `median_aoa_p` (and `category`, if it comes from Wordbank).
- [ ] Bootstrap ΔAUC between the enhanced model and that run. This answers the project's research question directly: do developmental norms help?

### 1e. Threshold choice

Both models are fit with `class_weight="balanced"`, so their predicted probabilities are shifted upward and 0.5 is not a natural cutoff. The current rule (both models): on dev, take the threshold with the highest recall among those with precision ≥ `TARGET_PRECISION` = 0.30. The mentor asked whether the threshold was tuned.

- [ ] On dev, plot precision, recall, and F1 against the threshold for both models.
- [ ] Compare the current rule with (a) the F1-maximizing threshold and (b) a few other precision targets (0.25, 0.35, 0.40). Pick one rule, justify it in the README, and use it everywhere. Test stays untouched until the final run.
- [ ] Optional: check calibration (reliability curve) to show what the class weighting does to the probabilities, and compare with an unweighted fit plus a tuned threshold.

**Done when:** `results/bootstrap_auc.csv` and a figure of the intervals exist, and the README states each comparison with its 95% interval.

## Task 2: baselines on the official split

- [ ] Run the fixed logistic and gradient-boosted models on all three language pairs (en_es, es_en, fr_en), not only en_es.
- [ ] Report AUC and F1, the shared task's metrics, next to the published 2018 results from Settles et al. (2018).

## Task 3: PyTorch feature model

- [ ] Learned embeddings for tokens, users, and exercise format, concatenated with the numeric features (including AoA), into a small feed-forward network.
- [ ] Write the training loop yourself: `Dataset` and `DataLoader`, optimizer, learning-rate schedule, early stopping on dev AUC, checkpoints. Run on Apple Silicon with the MPS backend.
- [ ] Log runs with Weights & Biases or MLflow.

## Task 4: sequence model (knowledge tracing)

- [ ] Order each user's exercises by time. A GRU or small transformer reads the history (tokens, correctness, time since last exposure) and predicts which tokens in the next exercise will be wrong.
- [ ] Compare with the feature model and the baselines.

## Task 5: evaluation

- [ ] Reuse `bootstrap.py` for every comparison: each PyTorch model against the gradient-boosted baseline, and each model with and without AoA features.
- [ ] Tune on dev only. Run the test set once per final model.

## Task 6: write-up

- [ ] Read and cite Settles et al. (2018), the top shared-task system papers, and Piech et al. (2015), *Deep Knowledge Tracing*.
- [ ] README methods: explain the logistic regression setup (`solver="saga"`, L2, `C=0.2`, `class_weight="balanced"`). SAGA is a stochastic solver that scales well to many rows and handles the sparse one-hot features. Check that claim by timing one fit against `lbfgs`, and report the result.
- [ ] Examples for the presentation: using the saved predictions from 1b, group tokens by word (L2 token with its L1 translation) and compute each word's mean log-loss improvement of the enhanced model over the base model (and over "enhanced without AoA"). Show the top 5–10 words where AoA and category help most, with their AoA values, and a few where they hurt. Do this only after the 1a fix: with the 50-word pilot, these examples would be memorized words.
- [ ] README results section: a table of AUC and F1 with 95% intervals, the AoA ablation, and a short discussion of what the models get wrong.
- [ ] Cite the SLAM dataset (CC BY-NC 4.0). Commit scripts that download and process the data, never the data itself.

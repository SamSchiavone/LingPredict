# LingPredict extension: TODO

Goal: extend the Erdős Fall 2025 team project with a statistically validated comparison of models, then PyTorch models (a feature model and a knowledge-tracing sequence model), all evaluated on the official SLAM 2018 split.

## Before you start

- [x] Fork the team repository on GitHub and name the fork LingPredict.
- [ ] Add a line at the top of the README: this repository extends the Erdős Institute Fall 2025 team project, with a link to the original and credit to the team.
- [x] Add generated data and script outputs to `.gitignore`.

## Current state (December 2026)

The pipeline runs end to end (`run_all.sh`, with `set -e`) in a trimmed environment (pandas < 3, scikit-learn 1.9). It reproduces the team's reported results: the logistic baseline matches exactly, and the gradient-boosted baseline is within 0.002 AUC (the team used scikit-learn 1.7.2).

Data: English speakers learning Spanish (en_es track), restricted to tokens with a Wordbank entry (281 words; train 450,916, dev 64,526, test 64,326 tokens). Cognate features use the Wordbank translation table, not Google Translate.

Test-set results (threshold chosen on dev for precision ≥ 0.30):

| Model | AUC | AP | Recall | F1 |
|---|---|---|---|---|
| Logistic, base | 0.594 | 0.221 | 5.6% | 0.095 |
| Logistic, enhanced | 0.616 | 0.235 | 10.0% | 0.150 |
| HGB, base | 0.636 | 0.278 | 19.6% | 0.243 |
| HGB, enhanced | 0.679 | 0.325 | 39.0% | 0.344 |

The base models use only part of speech, morphology, dependency edges, response time, and days in course: no user ID, no word ID, no learner history.

## Task 1: validate the improvement

The comparison to validate: the enhanced gradient-boosted model has test AUC 0.679 against 0.636 for the base model, and about twice the recall at 30% precision.

### 1a. Fix the data pipeline (done)

- [x] `dataset_subsets.py` wrote the training data out as train, dev, and test. Each split now loads its own file.
- [x] `edit_distance.py` kept a 50-word pilot sample. Removed.
- [x] Restrict to tokens with a Wordbank entry (`process_add_features.py` uses a left join, so other tokens had imputed AoA).
- [x] Replace Google Translate (the `googletrans` scraper silently returned the untranslated word) with the Wordbank translation table.
- [x] Fix the random column order in the Wordbank fits CSVs.
- [x] Pin pandas < 3 and scikit-learn 1.9; replace the deprecated `penalty` argument with `l1_ratio`.

### 1b. Save predictions

- [ ] Have `LG_model.py` and `HGB_model.py` write per-token predictions for dev and test: `user`, token ID, `token`, `token_wrong`, and the predicted probability. One parquet file per model and split, under `results/predictions/`. Save `p_dev` and `p_te` right after they are computed, next to the existing `joblib.dump`.
- [ ] The trained models from the last run are in `outputs_notebook/*_pipeline.joblib` and `Gradient_boosting_outputs_notebook/*_pipeline.joblib`, so predictions can also be produced without retraining.

### 1c. Threshold choice

Both models use `class_weight="balanced"`, so 0.5 is not a natural cutoff. The current rule: on dev, take the threshold with the highest recall among those with precision ≥ 0.30. The 0.30 was never compared against alternatives; neither Settles et al. (2018) nor Rich et al. (2018) use a fixed precision target (the shared task uses AUC, plus F1 at threshold 0.5).

- [ ] On dev, plot precision, recall, and F1 against the threshold for each model.
- [ ] Report recall and F1 at precision targets of 0.20, 0.25, 0.30, 0.35, and 0.40, and at the F1-maximizing threshold. About 16% of tokens are errors, so targets below that are meaningless. Check whether "doubled recall" holds across targets or only at 0.30.
- [ ] Pick one rule, justify it in the README, and use it everywhere. Test stays untouched until the final run.
- [ ] Optional: report log-loss or Brier score, and check calibration (reliability curve) to show what the class weighting does to the probabilities.

### 1d. Paired cluster bootstrap

- [ ] Write `src/eval/bootstrap.py`. For B = 2000 resamples (fixed seed):
  1. Resample **users** with replacement, keeping all of each sampled user's tokens. Tokens from the same learner are correlated, so resampling individual tokens gives intervals that are too narrow.
  2. On each resample compute the metric for both models and the difference, using the same resample for both (paired).
  3. Report the point estimate and 95% percentile interval for each model and for the difference.
- [ ] Metrics: AUC and AP (threshold-free), and recall and F1 at the threshold rule from 1c.
- [ ] The improvement holds up if the interval for the difference excludes 0.
- [ ] Also run a token-level bootstrap and DeLong's test (Settles et al. use DeLong for ties), and show how much narrower they are. That makes the case for the cluster bootstrap.

### 1e. What do the new features add?

The enhanced model adds five features at once: `median_aoa_p` and `category` (from Wordbank), and `levdistfrac`, `src_freq_lm`, `dest_freq_lm` (not from Wordbank). With only 281 words, these features together nearly identify each word, so the gain may come from knowing which word it is rather than from AoA.

- [ ] **AoA ablation:** "enhanced without AoA" (drop `median_aoa_p`, and separately `category`). Bootstrap the difference against enhanced. This answers the research question directly: do developmental norms help?
- [ ] **Word-ID control:** base + `token` as a categorical feature, compared with enhanced. If enhanced does not beat it, the new features mostly act as a word ID.
- [ ] **Strong baseline:** add `user` and `token` IDs (SLAM's split is by time within each learner, so every test user appears in train and user ID is legitimate; all top shared-task teams used it). Compare with and without AoA. Rich et al. (2018) found user and word IDs carried most of their model's power.
- [ ] **Other Wordbank features:** the models use only `median_aoa_p` (Produces). Try adding `median_aoa_u` (Understands) and the growth rates (`growth_rate_p`, `growth_rate_u`). `median_aoa_u` covers only 66% of training rows (Understands is measured only on the Words & Gestures form), so add a missing-value flag rather than relying on median imputation. For English, `median_aoa_u` has Spearman ρ = 0.80 with `median_aoa_p` and averages 6.5 months earlier, so check whether it adds anything beyond `median_aoa_p`.
- [ ] Rerun the bootstrap for each comparison.

**Done when:** `results/bootstrap.csv` and a figure of the intervals exist, and the README states each comparison with its 95% interval.

## Task 2: generalization and other tracks

- [ ] **Held-out words:** split so that some words never appear in train. Word IDs are useless there, so this is where AoA and cognate features should matter most (Rich et al. make this argument).
- [ ] **Held-out learners:** split so that some learners never appear in train. This is the setting the article's reason for dropping user ID describes; SLAM's split does not test it.
- [ ] **Other language tracks:** generalize `edit_distance.py`, which is hard-coded to en_es. Wordbank has English and Spanish L1 norms, so es_en and fr_en are both possible (fr_en learners have English L1). Report AUC and F1 next to Settles et al. (2018), noting the restriction to Wordbank words.

## Task 3: PyTorch feature model

- [ ] Learned embeddings for tokens, users, and exercise format, concatenated with the numeric features (including AoA), into a small feed-forward network. This is the neural version of the strong baseline in 1e.
- [ ] Write the training loop yourself: `Dataset` and `DataLoader`, optimizer, learning-rate schedule, early stopping on dev AUC, checkpoints. Run on Apple Silicon with the MPS backend.
- [ ] Log runs with Weights & Biases or MLflow.

## Task 4: sequence model (knowledge tracing)

- [ ] Order each user's exercises by time. A GRU or small transformer reads the history (tokens, correctness, time since last exposure) and predicts which tokens in the next exercise will be wrong. Note that test predictions must not use test labels.
- [ ] Compare with the feature model and the baselines.

## Task 5: evaluation

- [ ] Reuse `bootstrap.py` for every comparison: each PyTorch model against the gradient-boosted baseline, and each model with and without AoA features.
- [ ] Tune on dev only. Run the test set once per final model.

## Task 6: write-up

- [ ] Read and cite Settles et al. (2018), Rich et al. (2018), the other top shared-task system papers, and Piech et al. (2015), *Deep Knowledge Tracing*.
- [ ] Lead with the novelty: Wordbank's parent-reported developmental norms, versus the adult-recollection ratings (Kuperman et al., 2012) that Rich et al. used.
- [ ] Fix the dataset size: 7.1M words from 6.4k learners (Settles et al.), not "2 million words, 6,000 learners." Also fix it in the article and the CV.
- [ ] State the restriction to Wordbank words, and explain why AUCs (0.6–0.7) are far below the shared task's (~0.86): no user or word IDs, no learner history, a narrow word set.
- [ ] Revisit the article's reasons for omitting user ID ("generalize across users") and token ("did not account for much variance"); see 1e and Task 2.
- [ ] README methods: explain the logistic regression setup (`solver="saga"`, L2 via `l1_ratio=0`, `C=0.2`, `class_weight="balanced"`). SAGA is a stochastic solver that scales well to many rows and handles the sparse one-hot features. Check that claim by timing one fit against `lbfgs`, and report the result.
- [ ] Define the metrics once: precision (positive predictive value), recall (true positive rate), ROC AUC, and AP (area under the precision-recall curve; a random model scores the error rate, about 0.16).
- [ ] Note the reproduction: the logistic baseline matches the article exactly; HGB is within 0.002 AUC.
- [ ] Examples for the presentation: using the saved predictions from 1b, group tokens by word (L2 token with its L1 translation) and compute each word's mean log-loss improvement of the enhanced model over the base model (and over "enhanced without AoA"). Show the top 5–10 words where AoA and category help most, with their AoA values, and a few where they hurt.
- [ ] README results section: a table of AUC, AP, recall, and F1 with 95% intervals, the AoA ablation and word-ID control, and a short discussion of what the models get wrong.
- [ ] Cite the SLAM dataset (CC BY-NC 4.0). Commit scripts that download and process the data, never the data itself.

## Task 7: inference (lower priority)

The subtitle asks an inferential question ("Do developmental norms predict L2 difficulty?"), but most results are predictive. This task estimates the association between AoA and error rate, with honest uncertainty. It is statistical inference (an association, adjusted for confounders), not causal inference: AoA cannot be assigned, so the write-up should say "associated with," not "causes."

Current state of `inference_final.py` (last run):

- Word-level Spearman ρ = 0.21 (p = 0.0004) between AoA and error rate, across 286 words with ≥ 100 attempts.
- Within part of speech the correlation mostly disappears (nouns ρ = 0.05, verbs 0.12, adjectives 0.08; none significant).
- A word-level binomial GLM gives an AoA coefficient of 0.032 with z = 43, but it treats all 1.7M attempts as independent (1.7M residual degrees of freedom from 286 words; Pearson χ² 53,500 on about 270 real degrees of freedom). The standard errors are far too small.
- The article reports a different model (AoA × POS interactions, β = 0.016), so the script has changed since the article.

To do:

- [ ] Check the data: the script loads the full `train_slam_with_features.parquet`, which pools all three language tracks (different L1s). Run per track, starting with en_es.
- [ ] Interim fix: refit the GLM with `scale="X2"` (quasi-binomial) and report how much the z-value shrinks.
- [ ] Main analysis: mixed-effects logistic regression at the token level, e.g. in R with lme4: `glmer(token_wrong ~ aoa + freq + length + levdistfrac + pos + (1 | word) + (1 | user), family = binomial)`. The random intercepts for word and user absorb the repeated measures, so the AoA effect is tested against variation between words.
- [ ] Controls: word frequency (AoA and frequency are strongly confounded), word length, cognate distance, part of speech. Standardize AoA or express it in years.
- [ ] Report the odds ratio per year of AoA with a 95% confidence interval, with and without controls.
- [ ] Optional: beta-binomial word-level model as a cross-check.
- [ ] Optional, "slower learning": model attempts until a word is reliably correct for each learner (a survival-type analysis; the geometric distribution is the simplest form) as a function of AoA.
- [ ] Reconsider the subtitle once the results are in, so it matches what was actually shown.

## Code cleanup (does not change current results)

- [ ] Count `token_count` and `token_freq` on train only and merge into dev and test; they are currently counted within each split, so test features use test data.
- [ ] `word_count`/`word_freq` duplicate `token_count`/`token_freq` (because `ROOT_COL = "token"`). Count per `uni_lemma` instead, or drop them.
- [ ] `make_wordbank_fits_*.py` compute every fit twice (the first set of calls is unused). Remove it to halve the runtime and the duplicate warnings.
- [ ] Remove dead code in `edit_distance.py`: `OUT_TXT`, `CLEAN_SKIP_APOSTROPHE`, `API_SLEEP_SEC`, `import time`, the token-cleaning step (a no-op on Wordbank tokens), and the unused prompt-distance block. Drop `aoa_lookup` from `NUM_COLS_ALL` in `LG_model.py`.
- [ ] Drop the `fastparquet` fallback in `LG_model.py` (deprecated in pandas), then remove `fastparquet` from `environment.yml`.

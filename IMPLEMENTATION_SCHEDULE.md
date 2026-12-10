# FixFirst implementation schedule

Deadline: 21 November 2026.  Start with a small, correct pipeline and only then add model comparison and the dashboard.  Do every task in order; each day ends with something runnable and worth committing.

## The project in one picture

`Restaurant review -> sentences -> aspect detector -> sentiment model for each detected aspect -> owner dashboard`

The five aspect categories are `food`, `service`, `price`, `ambience`, and `miscellaneous/anecdotes`.  A sentence can have more than one category, so aspect detection is **multi-label classification**.  Sentiment is a separate, category-specific classification task with `positive`, `negative`, `neutral`, and `conflict` labels.

Important rule: XML labels, aspect spans, offsets, IDs, and the official test labels are only for training/evaluation.  They must never become inputs to a live prediction.

## Target repository structure

```text
FixFirst_project/
  data/raw/                 # downloaded XML; do not edit it
  data/processed/           # parsed CSV/Parquet made by your code
  notebooks/                # numbered learning notebooks
  src/
    data.py                 # XML parsing and cleaning
    features.py             # TF-IDF and numeric features
    models.py               # model factories and training
    evaluate.py             # metrics, plots, error tables
    predict.py              # reusable two-stage prediction
  artifacts/                # fitted pipeline, metrics, plots
  app.py                    # Streamlit interface
  requirements.txt
  README.md
```

## 16 November - data, labels, and a trustworthy baseline

**Goal:** Understand exactly what one record means and produce a parsed training table.

1. Download the SemEval 2014 Task 4 restaurant training and test XML from the official source. Record the exact file/release and its use terms in `README.md`. Keep the official test file untouched and out of all tuning.
2. Create `notebooks/01_data_understanding.ipynb`. Parse each XML sentence into one row with: `sentence_id`, `text`, `split`, and a list of `(category, polarity)` pairs. Flatten it into:
   - an **aspect table**: one row per sentence with five 0/1 category columns;
   - a **sentiment table**: one row per annotated sentence-category pair.
3. Audit the data: record empty text, exact duplicate sentences, duplicate sentence-category labels, category counts, and polarity counts per category. Remove only duplicates according to a written rule; do not silently discard anything.
4. Make a reproducible train/validation split (fixed random seed). The official test set remains unopened for modelling decisions. Keep all labels from a sentence together.
5. Implement three deliberately simple baselines:
   - training-frequency aspect predictor;
   - fixed keyword aspect rule;
   - majority sentiment per category.

**Learn:** XML parsing, multi-label targets, class imbalance, why a baseline is needed.

**End-of-day evidence:** `data/processed/train_*.csv`, an EDA table/chart, baseline metrics, and a Git commit such as `parse SemEval restaurant data and add baselines`.

## 17 November - feature pipeline and Naive Bayes

**Goal:** Build a leak-free, reusable text-feature pipeline and the first real model.

1. Write `src/data.py` to normalize whitespace while retaining negations (`not`, `never`, `no`) and `!`/`?`. Do not remove information casually.
2. In `notebooks/02_features_and_nb.ipynb`, build word TF-IDF features (unigrams + bigrams). Then add character TF-IDF (for spelling variants and short expressions). Keep vectorizers inside a scikit-learn `Pipeline` so vocabulary and IDF are learned from training folds only.
3. The current implementation uses five small numeric features: token count, character count, negation count, exclamation count, and question-mark count. Average token length is not currently implemented. Use a `ColumnTransformer`/`FeatureUnion`; scale only where the chosen model needs it.
4. Train one-vs-rest Multinomial Naive Bayes for the five aspect labels. Train a separate Multinomial Naive Bayes sentiment classifier for each category, using only that category's annotated examples.
5. Evaluate aspect micro/macro precision, recall, F1 and per-category F1. Evaluate sentiment macro-F1 and confusion matrix using known categories (gold categories) first.

**Learn:** TF-IDF, train-only fitting, one-vs-rest, why category-specific sentiment is simpler than one giant label space.

**End-of-day evidence:** a saved Naive Bayes pipeline, metrics JSON/CSV, one confusion matrix, and 5 manually inspected predictions.

## 18 November - Logistic Regression, Linear SVM, and validation

**Goal:** Compare all requested classical models fairly.

1. Create shared model factories in `src/models.py` so Naive Bayes, Logistic Regression, and Linear SVM use identical data splits and features.
2. Run three-fold cross-validation only on the training partition. Use the same folds for every model. Tune a very small documented grid (for example, TF-IDF `min_df`, n-gram range, and `C`) to avoid spending the day on blind search.
3. Train Logistic Regression (regularized log loss) and LinearSVC (maximum-margin classifier) for aspects and per-category sentiment. For SVM, decide thresholds from validation scores only, not from the official test set.
4. Compare: word TF-IDF versus word + character TF-IDF; then best text features versus best text + six numeric features. Keep an experiment table with configuration, seed, folds, and metrics.
5. Make a leakage checklist: no test labels in tuning, no IDs/spans/offsets as features, no vectorizer fit outside training folds, and no keyword rules refined after viewing test labels.

**Learn:** regularization, margins, cross-validation, and why an experiment table is more credible than a single best score.

**End-of-day evidence:** model-comparison table, selected configuration with a reason, and a completed leakage checklist.

## 19 November - final evaluation and error analysis

**Goal:** Freeze the model and produce the evidence for the report.

1. Freeze one model/feature configuration based only on validation results. Refit it on the complete training data.
2. Audit exact duplicate text between train and official test. Remove matching training records before the final fit and record how many were removed. Do not change choices based on final test performance.
3. Run the official test set once. Save:
   - aspect micro/macro P/R/F1 and per-category scores;
   - sentiment macro-F1 and per-category confusion matrices on gold/known categories;
   - end-to-end category-sentiment pair metrics, using predicted categories.
4. Select 5-10 incorrect predictions and write one sentence explaining each: negation, implicit aspect, multiple aspects, conflict, rare label, or unfamiliar wording.
5. Save all plots/tables under `artifacts/` with clear titles and captions; these become report figures.

**Learn:** the distinction between a sentiment error and an aspect-missing error; why end-to-end performance is the honest user-facing number.

**End-of-day evidence:** final metrics, error-analysis table, reproducible training command, and a Git commit.

## 20 November - Streamlit dashboard and CSV workflow

**Goal:** Turn the model into FixFirst, without putting training code inside the interface.

1. Move the frozen prediction logic to `src/predict.py`. It must accept plain text, split it into sentences, return every predicted aspect and sentiment, and include an interpretable excerpt.
2. Build `app.py` with two inputs:
   - a text box for one live review;
   - CSV upload with one documented review-text column (for example `review_text`).
3. For uploaded reviews, calculate review-level category totals: a review counts at most once for a category, even if several sentences mention it. Show negative mention rate as `reviews with negative mention / reviews mentioning category` and show supporting excerpts.
4. Add an aspect complaint ranking, total mentions, negative counts, a small Plotly chart, and an expandable list of original excerpts. Keep mixed/conflict feedback visible rather than forcing it into positive or negative.
5. Test with the proposal example: “The food was excellent, but the service was slow.” Expect food-positive and service-negative. Also test blank text, a CSV with missing values, and multi-sentence reviews.

**Learn:** separation of training and inference, aggregation levels, and how metrics become a useful product view.

**End-of-day evidence:** a working local app (`streamlit run app.py`), sample CSV, screenshots or a <=3 minute demo recording.

## 21 November - polish, report-ready evidence, and submission

**Goal:** Submit a reproducible project that you can explain in a demo.

1. Do a clean-machine rehearsal: create an environment, install from `requirements.txt`, run the data preparation/training command, then start Streamlit. Fix every undocumented manual step.
2. Finish `README.md`: project purpose, dataset attribution/terms note, setup commands, folder layout, train command, app command, CSV format, model limitations, and AI-use disclosure.
3. Assemble the <=10-page report from the saved artifacts: task/dataset, preprocessing, EDA takeaways, baselines/models/validation, final results, error analysis, course links, limitations, and references. Number/caption figures; do not use screenshots of code or raw output tables.
4. Prepare six slides: problem, dataset/labels, pipeline, models/validation, results + error examples, live demo + limitations. Rehearse the six-minute talk plus four-minute demo/Q&A.
5. Make a final submission checklist: GitHub link works, app/recording works, report opens, requirements install, no API keys/raw data accidentally committed, and every number in the report matches a saved artifact.

**End-of-day evidence:** submitted repository, report, app link or recording, and presentation-ready demo.

## Build order and time protection

- Do not start Streamlit until the Naive Bayes pipeline can predict from a single string.
- If behind schedule, keep one feature set and all three required model families; skip large hyperparameter searches before skipping evaluation or error analysis.
- If a sentiment category lacks enough examples, report that limitation and use the documented majority baseline for it rather than inventing data.
- Commit after each day, tag the final evaluated version, and keep a plain `experiments.csv` so results can be reproduced.

## Minimum commands to aim for

```powershell
python -m src.data
python -m src.models --model linear_svm --seed 42
python -m src.evaluate --split test
streamlit run app.py
```

The exact commands can change, but by 21 November the README should give a new person an equally short route from clone to dashboard.

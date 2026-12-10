# FixFirst

FixFirst is an aspect-based sentiment analysis project for English restaurant feedback. It first predicts which of five categories a sentence discusses (`food`, `service`, `price`, `ambience`, or `anecdotes/miscellaneous`), then predicts the sentiment towards every detected category.

## Dataset and attribution

The intended source is the SemEval-2014 Task 4 restaurant data: corrected Train Data v2.0 and the gold test annotations. The official data page states that the collection was manual and within fair use and provider terms; no standard open-data licence is claimed here. Raw XML is kept locally in `data/raw/`, is not redistributed by this repository, and must retain its attribution.

The official legacy download host was unavailable during local setup. The checked-in code expects files named `Restaurants_Train_v2.xml` and `Restaurants_Test_Gold.xml`; their provenance and SHA-256 hashes must be recorded before final submission.

## Run the project

```powershell
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m src.baselines
.\.venv\Scripts\python.exe -m src.models
streamlit run app.py
```

This writes two processed tables:

- `data/processed/aspect_records.csv`: one sentence per row with five binary aspect targets.
- `data/processed/sentiment_records.csv`: one row per annotated sentence-category pair.

The fields `sentence_id`, split labels, category labels, polarities, annotation terms, and offsets are metadata or targets. They are not allowed as live model features.

`src.models` compares Multinomial Naive Bayes, Logistic Regression, and Linear SVM with three-fold grouped validation. It selects one model without using test labels, removes exact train-test text overlap before final training, evaluates the reserved test set, and writes `artifacts/final_metrics.json` plus `artifacts/fixfirst_model.joblib`.

The Streamlit app accepts one live review or a CSV file containing a `review_text` column. It reports predicted aspects/sentiments, review-level mention totals, complaint counts, negative rates, and supporting excerpts. Each uploaded CSV row receives a unique internal row key, so repeated external `review_id` values do not merge separate reviews. Multiple predicted clauses for one aspect are retained for evidence, while dashboard mention counts are deduplicated at the review-row/aspect level. The project is limited to English restaurant text; results should not be treated as financial-impact estimates.


## Evaluation

Run the classifier-level experiment from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.models
```

This compares Multinomial Naive Bayes, Logistic Regression, and Linear SVM with three-fold grouped cross-validation. The implementation selects using full-precision cross-validation means and rounds values only for the JSON report. It also records fold scores and fold standard deviations. Retraining overwrites the model and metrics in `artifacts/`.

To evaluate the complete deployed prediction path (clause splitting, aspect detection, rule/VADER sentiment handling, and model fallback) on the reserved test split:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_end_to_end
```

This writes:

- `artifacts/end_to_end_metrics.json`
- `artifacts/end_to_end_error_analysis.csv`

The end-to-end metric requires the correct sentence, aspect, and polarity. It is not directly comparable to the classifier-only sentiment macro-F1 in `final_metrics.json`.

## Implemented numerical features

The current `Stats` transformer extracts five numerical features:

1. Token count
2. Character count
3. Negation count (`not`, `no`, `never`, `without`)
4. Exclamation-mark count
5. Question-mark count

Average token length is not currently implemented.

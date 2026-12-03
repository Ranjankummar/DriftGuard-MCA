# Invalid example files

Each file is derived from `classification/new_stable.csv` (or is a broken model) and breaks one rule.
Use with model `classification/baseline_model.joblib` and reference `classification/reference.csv`.

| File | What is wrong -> expected result |
|------|------|
| `missing_column.csv` | credit_score column removed -> missing_columns (error) |
| `infinite_values.csv` | annual_income contains inf -> infinite_values (error) |
| `text_in_numeric.csv` | credit_score has 'unknown' text -> mixed_type_column (warning) + dtype_mismatch (error) |
| `duplicate_columns.csv` | two columns named 'age' -> duplicate_columns (file rejected) |
| `empty.csv` | zero-byte file -> empty_file (file rejected) |
| `header_only.csv` | header but no rows -> no_rows (error) |
| `malformed.csv` | rows with different numbers of fields -> invalid_csv (file rejected) |
| `unseen_category.csv` | region 'central' never seen in reference -> unseen_categories (warning) |
| `missing_values.csv` | age blank in 30 % of rows -> missing_values (warning); LogisticRegression cannot accept blanks -> prediction_failed (error) |
| `wrong_labels.csv` | default is 'yes'/'no' but model classes are 0/1 -> label_mismatch (error) |
| `extra_column.csv` | additional customer_id column -> unexpected_columns (warning, ignored) |
| `small_sample.csv` | only 20 rows -> small_dataset (warning) |
| `not_a_model.joblib` | a dict saved with joblib -> not_a_model (error) |
| `untrained_model.joblib` | LogisticRegression never fitted -> model_not_fitted (error) |
| `corrupt_model.joblib` | random bytes -> corrupt_model_file (file rejected) |

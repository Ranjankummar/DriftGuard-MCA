# Phase 3 — Data Validation (explained for the viva)

## 1. Why validation comes before drift detection

Drift detection compares two datasets statistically. If the inputs are wrong (a
column is missing, text sits in a number column, the labels use different codes),
the statistics are still computed, but they are **meaningless**. Worse, they *look*
authoritative. "Garbage in, garbage out."

So before any analysis DriftGuard answers four questions:

1. Is the **file** safe to store and readable?
2. Is the **model** a fitted scikit-learn classifier or regressor, and what does it expect?
3. Is each **dataset** well-formed?
4. Do the **model and datasets fit together**, and can the model *actually* predict on them?

## 2. The validation pipeline

```mermaid
flowchart TD
    U[Uploaded file] --> F{File checks<br/>extension, size, safe name}
    F -- rejected --> X1[Clear error, nothing stored]
    F --> M{Model?}
    M -- yes --> ML[Load joblib<br/>catch failures<br/>version check] --> MI[Inspect:<br/>classifier/regressor?<br/>fitted? features? classes?]
    M -- no, CSV --> CR[Read CSV<br/>encoding, format,<br/>duplicate headers] --> DS[Dataset checks<br/>rows, missing, inf, types]
    MI --> C[Compatibility<br/>columns, types, categories]
    DS --> C
    C --> T[Target checks<br/>labels exist, right type, known classes]
    T --> S[Smoke test<br/>model predicts on a sample]
    S --> R[[Validation report<br/>errors / warnings / info]]
```

## 3. Errors, warnings and info

Every finding is a structured **issue** with a code, severity, message and the
numbers behind it:

| Severity | Meaning | Example |
|----------|---------|---------|
| **Error** | Analysis cannot run, or would be wrong | Missing feature column; infinite values; labels don't match the model's classes |
| **Warning** | Analysis can run, but the user must know | Unseen category; 30 % missing values; only 20 rows |
| **Info** | Worth noting, no action needed | Constant column; duplicate rows; no labels supplied |

The machine-readable codes (`missing_columns`, `unseen_categories` …) let the frontend
show the right message and let tests check precise behaviour. The plain-English
messages are what the user reads.

## 4. Safe file handling (security)

| Threat | Protection |
|--------|-----------|
| Uploading an `.exe` renamed oddly, e.g. `data.csv.exe` | Only the *final* extension counts; must be `.csv` or `.joblib` |
| Huge file filling the disk | Size checked **while** streaming in 1 MB chunks; stopped and deleted once over the limit |
| **Path traversal**: filename `../../Windows/system32/x` | The user's filename is *never* used as a path. Files are saved as `<random-uuid>.csv`; every path is resolved and checked to stay inside `storage/` |
| Two users uploading `data.csv` | UUID names never collide |
| Leaking server details | Error messages never contain internal paths (tested) |
| Reserved Windows names (`CON.csv`) | Renamed in the display name |

## 5. The model security limitation (be ready for this question)

A `.joblib` file is a Python **pickle**. Loading a pickle can **run any code** the
file's author hid in it. No check after loading can undo that, and no simple check
before loading can make it safe.

So DriftGuard is explicitly **trusted-only**: it shows a notice on every model
upload and only expects models created by the user or their team. This is how real
tools like MLflow behave with pickled models too.

*Future improvement:* the `skops` format loads only an allow-listed set of types and
refuses anything unexpected.

## 6. What the model inspection discovers

| Fact | How | Why later phases need it |
|------|-----|-------------------------|
| Classifier or regressor | `sklearn.base.is_classifier / is_regressor` | Decides which metrics are valid (Phase 5) |
| Is it trained? | `check_is_fitted` | An untrained model can't predict |
| Feature names and order | `feature_names_in_` | Select the right columns in the right order |
| Classes | `classes_` | Check that labels match |
| Probabilities available? | `hasattr(model, "predict_proba")` | Confidence analysis and ROC-AUC only if supported |
| Built-in preprocessing? | Is it a multi-step `Pipeline` | If not, data must already be numeric |
| Trained with which scikit-learn? | Version warning captured while loading | A mismatch can change predictions |

## 7. "Ask the model, don't guess": the smoke test

Can the model handle blank values? It depends on the algorithm:
`LogisticRegression` crashes on blanks, while recent scikit-learn random forests
accept them. Instead of keeping a fragile list of rules, DriftGuard **asks the model**:
it predicts on up to 50 complete rows, then separately on up to 50 rows with blanks.

Real result from this phase, using the same kind of blank values:

| Model | Result |
|-------|--------|
| Credit model (Logistic Regression) | **Error**: "cannot handle missing values: 90 rows contain blanks" |
| Energy model (Random Forest) | Passes (handles blanks natively) |

Testing complete rows and blank rows *separately* means the message names the real
cause.

## 8. Not silently changing data

A project rule: *do not silently change data in ways that could alter predictions.*

- DriftGuard never fills in, scales, encodes or converts feature values.
  Preprocessing belongs to the model's own Pipeline.
- It only selects the model's columns, in the model's order. A test confirms the
  values are untouched.
- Extra columns are **ignored with a warning**, never fed to the model.
- When data is suspicious (e.g. text in a number column), it is **reported**, not "fixed".

One thing to know about pandas: it reads `N/A`, `NA`, `null` and empty cells as
*missing values* automatically. While building this phase, a test file I meant to
contain text (`"N/A"`) was really read as missing values. The behaviour is now
documented and covered by a test (`test_na_strings_become_missing`).

## 9. Key decisions

| Decision | Reason |
|----------|--------|
| Target column that is also a feature → **error** | It would leak the answer into the inputs |
| Labels selected but absent from the new file → **error**; absent from reference → **warning** | The user claimed the new data is labelled; reference labels are optional extras |
| Some labels missing → those rows skip only the *performance* step | They are still valid for drift and prediction analysis |
| Fewer than 50 rows → warning, not error | Tests still run but have little statistical power; Phase 4 will report "insufficient data" where needed |
| `"1"` vs `1` labels → error with a data-type hint | A very common cause of confusing mismatches |

## 10. Files created

| File | Purpose |
|------|---------|
| `app/ml/validation_report.py` | Issue / report structure (error, warning, info) |
| `app/utils/file_utils.py` | Safe names, extension/size limits, traversal protection, streaming save |
| `app/ml/model_loader.py` | Loading with clear failure messages, version check, model inspection |
| `app/ml/preprocessing.py` | Feature resolution and order, numeric/categorical typing, no value changes |
| `app/ml/data_validation.py` | CSV reading, dataset checks, compatibility, target, smoke test, orchestration |
| `scripts/validate_inputs.py` | Command-line validator (same checks as the web app will use) |
| `scripts/make_invalid_examples.py` | Builds 15 deliberately broken files for demos |
| `tests/test_file_utils.py` (23), `test_model_loader.py` (12), `test_data_validation.py` (44), `conftest.py` | Tests |

## 11. Demo for your guide

```powershell
cd D:\DriftGuard_New
set PY=backend\.venv\Scripts\python.exe
set C=data\sample\classification

REM valid inputs
%PY% scripts\validate_inputs.py --model %C%\baseline_model.joblib --reference %C%\reference.csv --new %C%\new_stable.csv --target default

REM a broken one (try any file in data\sample\invalid_examples\)
%PY% scripts\validate_inputs.py --model %C%\baseline_model.joblib --reference %C%\reference.csv --new data\sample\invalid_examples\missing_values.csv --target default
```

## 12. Likely viva questions

1. **Why can't you just make model uploads safe?** Pickle runs code *during* loading,
   so any check after loading is too late. The honest answer is to restrict uploads
   to trusted sources and consider a safe format like skops.
2. **What is path traversal?** Using `../` in a filename to write outside the
   intended folder. We prevent it by never using the user's filename as a path,
   and by verifying every resolved path stays inside the storage folder.
3. **Why not automatically fill missing values?** It would change what the model sees,
   and so change its predictions, without the user knowing. Missing-value handling
   belongs to the model's own pipeline.
4. **Difference between a warning and an error?** An error makes the analysis
   impossible or misleading. A warning means results are still valid but need context.
5. **Why test on a sample instead of the whole dataset?** It's fast (50+50 rows) and
   catches format problems early. Full prediction happens in Phase 5.

# Phase 11 — Report generation (explained for the viva)

## 1. What Phase 11 delivers

Every analysis now produces one **comprehensive report** that can be downloaded in three ways:

| Output | Where | Built by |
|---|---|---|
| **PDF report** | *Report (PDF)* button on the analysis page and in History; `GET /api/analyses/{id}/report?format=pdf` | `backend/app/services/pdf_report.py` (ReportLab) |
| **JSON report** | *Report (JSON)* button; `GET /api/analyses/{id}/report` (add `?download=true` for a file) | `backend/app/services/report_service.py` |
| **Predictions CSV** | *Predictions CSV* button; `GET /api/analyses/{id}/predictions` | saved during the analysis (Phase 8) |
| Command-line export | `python scripts/export_report.py [id] [--all]` → `reports/exports/` | `scripts/export_report.py` |

A real example generated from the sample data is in `docs/samples/sample_analysis_report.pdf`, with the
matching `.json` beside it.

## 2. The eight sections (from the project brief)

| # | Section | What the PDF shows |
|---|---|---|
| — | Summary (page 1) | Recommendation with its priority and headline, and a one-line result for drift, predictions, performance and retraining |
| 1 | Model information | Name, task, version and status, upload date, estimator, pipeline steps, features, classes, scikit-learn versions, parameters |
| 2 | Dataset information | Reference and new datasets: rows, columns, validation status at upload and for this analysis, target column, every validation issue |
| 3 | Data drift | Overall status and explanation; a table of tests per feature (test, statistic, adjusted p-value, effect size, PSI, status); a **PSI bar chart** with the 0.1 / 0.25 bands; **reference-vs-new distribution charts** for the most shifted features; the multivariate check |
| 4 | Predictions | Prediction summary statistics or class shares, confidence analysis (classifiers), drift tests on the outputs, anomaly signals, a prediction distribution chart |
| 5 | Performance | Whether labels were available; reference vs new metrics; the bootstrap **confidence-interval chart** compared with zero and the tolerance |
| 6 | Recommendation | Monitor / Investigate / Retraining Recommended, the reasons, an evidence table, recommended actions, and every decision rule (R1–R3, I1–I8) with its answer |
| 7 | Retraining | Candidate model, data strategy, row counts of each split, test metrics of the existing model vs the candidate, the paired-bootstrap interval chart, backward compatibility, acceptance criteria C1–C3, the replacement recommendation and the candidate's current status |
| 8 | Limitations | Every caveat that applies to this analysis (missing labels, baseline bias, extrapolation, small test set, trusted-model notice, threshold choices, …) |

## 3. Design decisions

1. **One source of truth.** The PDF is drawn only from the JSON report dict. It never recomputes a
   statistic, so the PDF and the JSON cannot disagree. A test checks that the statuses in the JSON
   also appear in the PDF.
2. **Every analysis gets a report, even a failed one.** For an invalid analysis, sections 3–6 say
   *"not available: the analysis did not complete (status: invalid)"* and section 2 lists the
   validation errors. An honest report of a failure is still a report.
3. **No labels, no performance claims.** A prediction-only report says "Not Evaluated" and
   "prediction-only analysis (no labels used)". It still warns that drift is not proof of degradation.
4. **Readable charts.** The colours for print, reference blue `#2a78d1` and new orange `#c4520c`,
   were checked with a colour-vision-deficiency validator (separation ΔE 26) and for contrast on
   white. Every chart also has a legend, and every status colour appears next to its status written
   in words, so nothing depends on colour alone.
5. **Same font on every computer.** The font is Bitstream Vera, which is bundled with ReportLab, so
   Windows and Linux produce identical PDFs. The three characters it lacks (→, χ, Δ) are written as
   `->`, `chi`, `delta`.
6. **Safe text.** All text is escaped before ReportLab renders it. A model named `<b>x</b> & co` is
   printed literally rather than interpreted as markup. No internal file paths are written into any
   report.
7. **Generated on demand.** The PDF is built at download time, so it always shows the latest state.
   For example, a candidate that was approved after the analysis shows "active". The export script
   saves copies to `reports/exports/` when files are wanted.

## 4. Testing

- `backend/tests/test_reports.py` (10 test cases) checks:
  - formatting and escaping helpers;
  - the PDF and JSON downloads (content type, file name, page count, metadata, all eight section
    titles, statuses matching the JSON);
  - that no internal paths appear;
  - the prediction-only report;
  - that an invalid analysis still produces a full report;
  - 404 and 422 errors;
  - that a prediction CSV made without labels has no error column;
  - that the renderer copes with markup in names, missing sections, and 1 or 45 features.
- `test_integration_workflow.py` now also downloads the PDF after retraining. It checks that the
  retraining comparison ("Acceptance criteria", "Recommend Replacement") is in the PDF.
- The PDF tests read the generated file back with `pypdf`, a test-only dependency.
- Full backend suite: **340 passed**.
- I rendered PDFs for four real cases and inspected every page: drift with retraining (regression),
  stable data (classification), prediction-only, and failed validation.
- Browser check: PDF and JSON downloads from the analysis page and from History produced real files
  (`%PDF-` header), with no console or server errors.

### Problems found by looking at the PDFs, and fixed

| Problem | Fix |
|---|---|
| Section headings left alone at the bottom of a page | Headings are kept with the content that follows them |
| PSI threshold labels overlapped when PSI values were large | "moderate" is written left of its line and "major" right of its line |
| Y-axis ticks like 12% and 38% (rounded quarters) | Tick steps chosen from round values (1, 2, 2.5, 5, 10, 20, 25 %) |
| Python lists such as `['occupancy', ...]` in explanation texts | Joined as plain text in the drift, recommendation and validation messages |
| The same caveat about the reference baseline appeared twice in Limitations | Duplicate removed |
| "categorical" wrapped onto two lines; the time zone was printed twice; a meaningless relative change for mean error | Column widths, a timestamp format and "—" for that value |

## 5. Likely viva questions

1. **Why both PDF and JSON?** The PDF is for people: managers, examiners and audit files. The JSON is
   for programs: other tools can read every number and all the chart data.
2. **How do you make sure the PDF is correct?** It is generated from the same JSON report and computes
   nothing itself. The tests read the PDF text back and compare it with the JSON.
3. **What does the report say when there are no labels?** Performance is "Not Evaluated", and the
   recommendation and limitations say that degradation can be neither confirmed nor ruled out.
4. **Why ReportLab?** It is a mature pure-Python library. It needs no browser or external program,
   and it supports vector charts, so the charts stay sharp when printed.
5. **Can the report leak information?** It contains no file paths or stack traces. It does contain
   dataset and model names and metadata, so treat it like the data itself.

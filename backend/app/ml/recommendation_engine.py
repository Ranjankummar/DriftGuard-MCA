"""
Recommendation engine: a transparent, rule-based decision policy.

It turns the evidence from validation, drift detection, prediction analysis and
performance evaluation into EXACTLY ONE recommendation:

    Monitor                   nothing meaningful has changed; keep watching
    Investigate               warning signs exist, but retraining is not (yet) justified
    Retraining Recommended    labelled evidence CONFIRMS degradation AND enough labelled
                              data exists to train and fairly test a candidate model

Decision order (first match wins):

    1. Retraining Recommended  <- labels available
                                  AND performance status is "Degradation Confirmed"
                                  AND enough labelled rows for retraining
    2. Investigate             <- any warning signal (drift, prediction shift, anomalies,
                                  uncertain or unconfirmed performance, data-quality warnings,
                                  confirmed degradation but too little data to retrain)
    3. Monitor                 <- otherwise

Principles built into the rules (and enforced by tests):
  * Drift alone NEVER triggers retraining — not one feature, not every feature.
    Only confirmed performance degradation can.
  * Without labels the strongest possible outcome is Investigate.
  * The engine only RECOMMENDS. It never replaces a model; Phase 7 requires explicit approval.

Every rule evaluated is recorded in `rules` (id, question, result, detail), so the
recommendation can be audited and explained line by line.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from app.ml.data_validation import InputValidationResult
from app.ml.drift_detection import DRIFT, INCONCLUSIVE, DatasetDriftResult
from app.ml.performance_evaluation import (
    BASELINE_UNAVAILABLE, CONFIRMED, IMPROVED, INSUFFICIENT_LABELS, MINOR, NO_DEGRADATION, NOT_EVALUATED, POSSIBLE,
    PerformanceResult,
)
from app.ml.prediction_analysis import PredictionAnalysisResult

MONITOR, INVESTIGATE, RETRAIN = "Monitor", "Investigate", "Retraining Recommended"
RECOMMENDATIONS = (MONITOR, INVESTIGATE, RETRAIN)


@dataclass(frozen=True)
class RecommendationPolicy:
    """All decision thresholds in one place. Defaults are documented policy choices."""
    # Performance statuses that justify retraining (only confirmed degradation by default).
    retrain_on_performance: tuple[str, ...] = (CONFIRMED,)
    # Labelled data needed to train AND fairly test a candidate (Phase 7 splits it
    # into train / validation / test). Total = reference labels + new labels.
    min_labelled_rows_for_retraining: int = 500
    # The candidate must see enough of the NEW situation to learn it.
    min_new_labelled_rows_for_retraining: int = 200
    # Signals that call for investigation.
    investigate_on_drift: tuple[str, ...] = ("Dataset Drift", "Partial Drift", INCONCLUSIVE)
    investigate_on_predictions: tuple[str, ...] = (DRIFT, INCONCLUSIVE)
    investigate_on_performance: tuple[str, ...] = (MINOR, POSSIBLE, INSUFFICIENT_LABELS, BASELINE_UNAVAILABLE)
    investigate_on_validation_warnings: tuple[str, ...] = (
        "unseen_categories", "sklearn_version_mismatch", "mixed_type_column", "missing_values", "small_dataset",
        "dtype_mismatch", "unknown_labels")
    # With no warning signs and no labels: Monitor (False) or Investigate (True)?
    # Default Monitor avoids an alert on every unlabelled batch; the limitation that
    # concept drift cannot be ruled out is always stated. Set True for high-stakes models.
    investigate_when_unlabelled: bool = False
    # Drift flagged in this many consecutive analyses (including this one) = persistent.
    persistence_windows: int = 3

    def __post_init__(self):
        if self.min_labelled_rows_for_retraining < 10 or self.min_new_labelled_rows_for_retraining < 1:
            raise ValueError("retraining row minimums are too small")
        if self.persistence_windows < 1:
            raise ValueError("persistence_windows must be >= 1")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Recommendation:
    status: str
    priority: str                                   # "low" | "medium" | "high"
    headline: str
    reasons: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    rules: list[dict] = field(default_factory=list)
    retraining: dict[str, Any] = field(default_factory=dict)
    policy: dict = field(default_factory=dict)
    automatic_replacement: bool = False             # always False: replacement needs explicit approval

    def to_dict(self) -> dict:
        return asdict(self)


def _rule(rules: list, rule_id: str, question: str, result: bool, detail: str) -> bool:
    rules.append({"id": rule_id, "question": question, "result": bool(result), "detail": detail})
    return bool(result)


def _ev(evidence: list, source: str, signal: str, value: Any, interpretation: str, severity: str) -> None:
    evidence.append({"source": source, "signal": signal, "value": value,
                     "interpretation": interpretation, "severity": severity})


def recommend(drift: DatasetDriftResult, predictions: PredictionAnalysisResult, performance: PerformanceResult,
              validation: InputValidationResult | None = None, reference_labelled_rows: int = 0,
              drift_history: list[bool] | None = None,
              policy: RecommendationPolicy | None = None) -> Recommendation:
    """
    drift_history: dataset-level "drift flagged" results of EARLIER analyses of the same
                   model, oldest first (this analysis is appended automatically).
    reference_labelled_rows: labelled rows available in the reference data.
    """
    pol = policy or RecommendationPolicy()
    rules: list[dict] = []
    evidence: list[dict] = []
    risks: list[str] = []
    actions: list[str] = []

    labels = performance.labels_available and performance.status != NOT_EVALUATED
    perf = performance.status
    new_labelled = int(performance.new["n"]) if performance.new else 0
    total_labelled = new_labelled + int(reference_labelled_rows)

    # ------------------------------------------------------------------ evidence collection
    drifted = drift.drifted_features
    drift_flag = drift.status in ("Dataset Drift", "Partial Drift")
    if drift_flag:
        _ev(evidence, "input drift", "dataset status", drift.status,
            f"{drift.n_drifted} of {drift.n_tested} features drifted: {', '.join(drifted)}.", "medium")
    elif drift.status == INCONCLUSIVE:
        _ev(evidence, "input drift", "dataset status", drift.status,
            "Some features show mixed evidence of change.", "low")
    else:
        _ev(evidence, "input drift", "dataset status", drift.status, "Inputs look like the reference data.", "none")
    if drift.multivariate.performed:
        _ev(evidence, "input drift", "multivariate AUC", round(drift.multivariate.auc, 3),
            "Datasets distinguishable as a whole." if drift.multivariate.distinguishable
            else "Datasets not distinguishable as a whole.", "low" if drift.multivariate.distinguishable else "none")

    # Persistence: how many analyses in a row (ending with this one) flagged drift.
    history = list(drift_history or []) + [drift_flag]
    run = 0
    for flagged in reversed(history):
        if not flagged:
            break
        run += 1
    persistent = run >= pol.persistence_windows
    if drift_history is not None:
        _ev(evidence, "history", "consecutive analyses with drift", run,
            f"Drift has persisted for {run} consecutive analyses (threshold {pol.persistence_windows})."
            if persistent else f"Drift is not persistent ({run} consecutive; threshold {pol.persistence_windows}).",
            "medium" if persistent else "none")

    _ev(evidence, "predictions", "prediction status", predictions.status,
        predictions.explanation, "medium" if predictions.status == DRIFT else "low"
        if predictions.status == INCONCLUSIVE else "none")
    for a in predictions.anomalies:
        _ev(evidence, "predictions", a["code"], a.get("share", a.get("count")), a["message"], "medium")

    if labels:
        dt = performance.degradation_test or {}
        _ev(evidence, "performance", f"{performance.primary_metric} status", perf, performance.explanation,
            "high" if perf == CONFIRMED else "medium" if perf in (POSSIBLE, MINOR) else "none")
        if dt:
            _ev(evidence, "performance", "relative worsening of primary metric",
                round(dt.get("relative_worsening", 0), 4),
                f"95% CI of change [{dt['ci_low']:+.4g}, {dt['ci_high']:+.4g}].", "none")
    else:
        _ev(evidence, "performance", "labels", "not available",
            "Performance could not be measured; degradation can be neither confirmed nor ruled out.", "medium")

    dq_codes = []
    if validation is not None:
        for sec in validation.reports.values():
            for i in sec.issues:
                if i.severity == "warning" and i.code in pol.investigate_on_validation_warnings:
                    dq_codes.append(i.code)
                    _ev(evidence, "data quality", i.code, i.column, i.message, "low")

    # ------------------------------------------------------------------ rule 1: retraining
    r_labels = _rule(rules, "R1", "Are actual labels available for the new data?", labels,
                     f"Performance status: {perf}.")
    r_degraded = _rule(rules, "R2", "Is performance degradation confirmed (statistically clear and practically large)?",
                       perf in pol.retrain_on_performance, f"Status '{perf}'; required: {' or '.join(pol.retrain_on_performance)}.")
    r_data = _rule(rules, "R3", "Is there enough labelled data to train and fairly test a candidate model?",
                   total_labelled >= pol.min_labelled_rows_for_retraining
                   and new_labelled >= pol.min_new_labelled_rows_for_retraining,
                   f"{total_labelled} labelled rows in total (need {pol.min_labelled_rows_for_retraining}), "
                   f"{new_labelled} from the new data (need {pol.min_new_labelled_rows_for_retraining}).")
    retrain = r_labels and r_degraded and r_data

    # ------------------------------------------------------------------ rule 2: investigate signals
    s_drift = _rule(rules, "I1", "Did the input data drift?", drift.status in pol.investigate_on_drift,
                    f"Dataset drift status: {drift.status}.")
    s_mv = _rule(rules, "I2", "Can the multivariate check tell the datasets apart?",
                 bool(drift.multivariate.performed and drift.multivariate.distinguishable),
                 drift.multivariate.explanation or "Not performed.")
    s_pred = _rule(rules, "I3", "Did the model's predictions shift?", predictions.status in pol.investigate_on_predictions,
                   f"Prediction status: {predictions.status}.")
    s_anom = _rule(rules, "I4", "Were prediction anomalies found?", bool(predictions.anomalies),
                   f"{len(predictions.anomalies)} anomaly signal(s).")
    s_perf = _rule(rules, "I5", "Is performance uncertain or worse without being confirmed?",
                   perf in pol.investigate_on_performance, f"Performance status: {perf}.")
    s_blocked = _rule(rules, "I6", "Is degradation confirmed but retraining blocked by too little labelled data?",
                      r_labels and r_degraded and not r_data, "See R3.")
    s_dq = _rule(rules, "I7", "Are there data-quality warnings that could distort the analysis?", bool(dq_codes),
                 f"Warnings: {sorted(set(dq_codes)) or 'none'}.")
    s_unl = _rule(rules, "I8", "Policy: investigate whenever labels are missing?",
                  (not labels) and pol.investigate_when_unlabelled,
                  f"Labels available: {labels}; policy flag: {pol.investigate_when_unlabelled}.")
    investigate = any([s_drift, s_mv, s_pred, s_anom, s_perf, s_blocked, s_dq, s_unl])

    # ------------------------------------------------------------------ decision
    reasons: list[str] = []
    if retrain:
        status, priority = RETRAIN, "high"
        headline = (f"Retraining recommended: {performance.primary_metric.upper()} degradation is confirmed by "
                    "actual labels, and enough labelled data is available.")
        reasons.append(performance.explanation)
        if drift_flag:
            reasons.append(f"Input drift supports this: {', '.join(drifted)} changed.")
        else:
            reasons.append("The inputs show no significant drift, so this looks like concept drift: the relationship "
                           "between inputs and outcome has changed.")
        actions += ["Train a candidate model on recent labelled data (Retraining Center).",
                    "Compare the candidate with the current model on the same independent test data.",
                    "Keep the current model active; replace it only after reviewing the comparison and approving."]
        if not persistent and drift_history is not None:
            risks.append("The drift is not yet persistent; if the change is temporary, a retrained model may fit "
                         "a short-lived pattern. Consider confirming on the next batch.")
    elif investigate:
        status = INVESTIGATE
        if s_blocked:
            reasons.append(f"Degradation is confirmed, but only {total_labelled} labelled rows "
                           f"({new_labelled} new) are available — not enough to train and fairly test a candidate.")
            actions.append(f"Collect more labelled data (at least {pol.min_labelled_rows_for_retraining} in total, "
                           f"{pol.min_new_labelled_rows_for_retraining} from the new period), then re-run the analysis.")
        if s_perf:
            reasons.append(f"Performance evidence is {perf.lower()}: {performance.explanation}")
            if perf in (POSSIBLE, INSUFFICIENT_LABELS):
                actions.append("Collect more labelled rows to confirm or rule out degradation.")
            if perf == BASELINE_UNAVAILABLE:
                actions.append("Provide labels for the reference data so performance change can be measured.")
        if s_drift:
            reasons.append(f"Input drift: {drift.status.lower()} ({', '.join(drifted) or 'no single feature confirmed'}).")
            if drifted:
                actions.append(f"Review the drifted features ({', '.join(drifted)}): is this a real change in the "
                               "population, or a data pipeline / collection problem?")
        if s_drift and not drifted:
            actions.append("Re-run the analysis on a larger batch to resolve the inconclusive drift results.")
        if s_mv and not s_drift:
            reasons.append("The datasets differ as a whole even though no single feature clearly drifted.")
            actions.append("Compare combinations of the most informative features "
                           f"({', '.join(t['feature'] for t in drift.multivariate.top_features[:3])}) between datasets.")
        if s_pred:
            reasons.append(f"The model's predictions shifted ({predictions.status.lower()}).")
            actions.append("Check whether the change in predictions matches what the business expects.")
        if s_anom:
            reasons.append(f"Prediction anomalies: {', '.join(a['code'] for a in predictions.anomalies)}.")
            actions.append("Download the predictions CSV and inspect the rows behind the anomalies.")
        if s_dq:
            reasons.append(f"Data-quality warnings: {', '.join(sorted(set(dq_codes)))}.")
            actions.append("Resolve the data-quality warnings at the source and re-run the analysis.")
        if s_unl:
            reasons.append("Policy requires investigation whenever labels are missing.")
        if not actions:
            actions.append("Review the evidence listed below before the next scheduled analysis.")
        if not labels:
            actions.insert(0, "Collect actual labels for a sample of the new data to find out whether accuracy "
                              "has really dropped.")
        if labels and perf in (NO_DEGRADATION, IMPROVED):
            reasons.append("Labelled evaluation shows no significant performance loss, so retraining is not needed now.")

        # Priority, first matching line wins:
        if s_blocked or perf == POSSIBLE:
            priority = "high"            # degradation confirmed or likely
        elif labels and perf in (NO_DEGRADATION, IMPROVED):
            priority = "low"             # data changed, but labels show performance is fine
        elif drift.status == "Dataset Drift" or persistent:
            priority = "high"            # broad or lasting change, performance unknown
        elif drift_flag or s_pred or s_anom or perf == MINOR:
            priority = "medium"
        else:
            priority = "low"             # only inconclusive / data-quality signals
        headline = {
            "high": "Investigate promptly: strong warning signs, but retraining is not yet justified.",
            "medium": "Investigate: warning signs found; performance loss is not confirmed.",
            "low": "Investigate when convenient: minor or uncertain signals.",
        }[priority]
        if labels and perf in (NO_DEGRADATION, IMPROVED):
            headline = "Investigate: the data has changed, but labelled evaluation shows no performance loss."
    else:
        status, priority = MONITOR, "low"
        headline = "Monitor: no meaningful change detected."
        reasons.append("No significant input drift, prediction shift, anomaly or data-quality problem was found.")
        if labels:
            reasons.append(f"Labelled evaluation: {perf.lower()}.")
        actions += ["Continue routine monitoring and re-run the analysis on the next batch of data."]

    # ------------------------------------------------------------------ risks common to all outcomes
    if not labels:
        risks.append("Without labels, concept drift (a changed input→outcome relationship) cannot be detected; "
                     "the model could be wrong even though the inputs look normal.")
        if status == MONITOR:
            actions.append("Periodically collect labels — they are the only way to rule out hidden performance loss.")
    if any(a["code"] == "extreme_predictions" for a in predictions.anomalies):
        risks.append("Many predictions fall outside the usual range; the model may be extrapolating beyond its "
                     "training data, where tree-based models in particular are unreliable.")
    if drift.n_insufficient:
        risks.append(f"{drift.n_insufficient} feature(s) had too little data to test; drift there is unknown.")
    if labels:
        risks.append("Reference metrics are a fair baseline only if the reference data was not used for training.")
    risks.append("This is an automated recommendation; it does not replace the model. Any replacement requires "
                 "explicit user approval.")

    retraining = {"eligible": retrain, "labelled_rows_total": total_labelled, "labelled_rows_new": new_labelled,
                  "required_total": pol.min_labelled_rows_for_retraining,
                  "required_new": pol.min_new_labelled_rows_for_retraining, "drift_persistent": persistent}
    return Recommendation(status, priority, headline, reasons, evidence, risks, actions, rules, retraining,
                          pol.to_dict())

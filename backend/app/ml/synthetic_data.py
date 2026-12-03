"""
Reproducible synthetic datasets with *controlled* drift.

Why synthetic data?
    With real data we never know for certain whether drift happened, when, or how
    strong it was. With synthetic data WE decide, so we can check whether DriftGuard
    detects exactly what we injected (ground truth). Results from synthetic data are
    always labelled as "synthetic controlled experiments" and are never presented as
    real-world findings.

Two ideas are kept separate in code, which mirrors the theory:

    Distribution  = P(X)      -> how the input features are generated
    Concept       = P(y | X)  -> how the label depends on the features

    * Covariate (data) drift : change the Distribution, keep the Concept
    * Concept drift          : keep the Distribution, change the Concept
    * Both                   : change both

Two tasks are provided:
    * "classification" : credit-default risk  (target: `default`, 0/1)
    * "regression"     : building energy use   (target: `energy_kwh`)

Time-ordered streams (for the research experiments) support these drift patterns:
    stable, sudden, gradual, repeated (recurring).

Everything is driven by a NumPy random Generator created from a fixed seed, so the
same seed always produces exactly the same data.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

TaskType = Literal["classification", "regression"]
DriftKind = Literal["covariate", "concept", "both"]
DriftPattern = Literal["stable", "sudden", "gradual", "repeated"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _check_probs(probs: tuple[float, ...], name: str) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError(f"{name} must be non-negative and sum to 1, got {probs}")
    return p


# =====================================================================================
# Task 1: Credit default (binary classification)
# =====================================================================================
CREDIT_EMPLOYMENT = ("salaried", "self_employed", "contract", "unemployed")
CREDIT_REGIONS = ("north", "south", "east", "west")
CREDIT_NUMERIC = ["age", "annual_income", "credit_score", "debt_to_income", "loan_amount"]
CREDIT_CATEGORICAL = ["employment_type", "region"]
CREDIT_TARGET = "default"


@dataclass(frozen=True)
class CreditDistribution:
    """P(X): how applicant features are generated."""
    age_mean: float = 40.0
    age_std: float = 11.0
    income_log_mean: float = 10.9          # exp(10.9) ≈ 54,000
    income_log_std: float = 0.45
    credit_score_mean: float = 660.0
    credit_score_std: float = 70.0
    dti_alpha: float = 2.0                 # debt-to-income ~ Beta(2, 5): mean ≈ 0.29
    dti_beta: float = 5.0
    loan_log_mean: float = 9.6             # exp(9.6) ≈ 14,800
    loan_log_std: float = 0.6
    employment_probs: tuple[float, ...] = (0.60, 0.20, 0.15, 0.05)
    region_probs: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)


@dataclass(frozen=True)
class CreditConcept:
    """
    P(default | X): a logistic model with fixed coefficients.
    Features are centred/scaled with FIXED constants (not sample statistics), so the
    concept is the same mathematical function no matter which data it is applied to.
    """
    intercept: float = -1.6
    w_credit_score: float = -1.3           # higher score -> lower risk
    w_debt_to_income: float = 1.2          # more debt     -> higher risk
    w_income: float = -0.5
    w_loan_to_income: float = 0.8
    w_age: float = -0.2
    employment_effects: tuple[float, ...] = (0.0, 0.3, 0.6, 1.4)  # aligned with CREDIT_EMPLOYMENT


def generate_credit_data(
    n: int, rng: np.random.Generator,
    distribution: CreditDistribution = CreditDistribution(),
    concept: CreditConcept = CreditConcept(),
) -> pd.DataFrame:
    d, c = distribution, concept
    emp_p = _check_probs(d.employment_probs, "employment_probs")
    reg_p = _check_probs(d.region_probs, "region_probs")

    age = np.clip(rng.normal(d.age_mean, d.age_std, n), 18, 75).round()
    income = np.exp(rng.normal(d.income_log_mean, d.income_log_std, n)).round(-2)
    score = np.clip(rng.normal(d.credit_score_mean, d.credit_score_std, n), 300, 850).round()
    dti = rng.beta(d.dti_alpha, d.dti_beta, n).round(4)
    loan = np.exp(rng.normal(d.loan_log_mean, d.loan_log_std, n)).round(-2)
    emp_idx = rng.choice(len(CREDIT_EMPLOYMENT), size=n, p=emp_p)
    region = rng.choice(CREDIT_REGIONS, size=n, p=reg_p)

    # ---- label from the concept (fixed scaling constants) ----
    z = (
        c.intercept
        + c.w_credit_score * (score - 660.0) / 70.0
        + c.w_debt_to_income * (dti - 0.29) / 0.16
        + c.w_income * (np.log(income) - 10.9) / 0.45
        + c.w_loan_to_income * (loan / income - 0.3) / 0.25
        + c.w_age * (age - 40.0) / 11.0
        + np.asarray(c.employment_effects)[emp_idx]
    )
    default = rng.binomial(1, _sigmoid(z))

    return pd.DataFrame({
        "age": age.astype(int),
        "annual_income": income,
        "credit_score": score.astype(int),
        "debt_to_income": dti,
        "loan_amount": loan,
        "employment_type": np.asarray(CREDIT_EMPLOYMENT)[emp_idx],
        "region": region,
        CREDIT_TARGET: default.astype(int),
    })


# Drifted versions used by the scenarios. Region is deliberately left unchanged so
# later phases can check that the detector does NOT flag a feature that did not drift.
CREDIT_COVARIATE_SHIFT = CreditDistribution(
    income_log_mean=10.7,                  # incomes ~18 % lower (economic downturn)
    credit_score_mean=635.0,
    dti_alpha=2.4, dti_beta=4.8,           # more indebted applicants
    employment_probs=(0.50, 0.20, 0.22, 0.08),
)
CREDIT_CONCEPT_SHIFT = CreditConcept(
    intercept=-1.3,
    w_credit_score=-0.5,                   # credit score becomes a weaker signal
    w_debt_to_income=2.2,                  # debt becomes a much stronger signal
    employment_effects=(0.0, 0.9, 0.3, 1.0),
)


# =====================================================================================
# Task 2: Building energy consumption (regression)
# =====================================================================================
ENERGY_BUILDINGS = ("office", "residential", "retail")
ENERGY_DAY_TYPES = ("weekday", "weekend")
ENERGY_NUMERIC = ["temperature_c", "humidity_pct", "hour", "occupancy"]
ENERGY_CATEGORICAL = ["building_type", "day_type"]
ENERGY_TARGET = "energy_kwh"


@dataclass(frozen=True)
class EnergyDistribution:
    temperature_mean: float = 21.0
    temperature_std: float = 6.0
    humidity_alpha: float = 5.0            # humidity% = 100 * Beta(5, 5): mean 50 %
    humidity_beta: float = 5.0
    occupancy_mean: float = 60.0           # Poisson mean
    building_probs: tuple[float, ...] = (0.40, 0.40, 0.20)
    weekend_prob: float = 2 / 7


@dataclass(frozen=True)
class EnergyConcept:
    building_base: tuple[float, ...] = (120.0, 40.0, 90.0)  # aligned with ENERGY_BUILDINGS
    w_occupancy: float = 0.9               # kWh per occupant
    w_comfort: float = 0.55                # kWh per (°C away from 20)^2  (heating/cooling)
    w_humidity: float = 0.25
    w_peak_hour: float = 35.0              # extra load around mid-day
    weekend_factor: float = 0.75           # weekend multiplier for non-residential
    noise_std: float = 12.0


def generate_energy_data(
    n: int, rng: np.random.Generator,
    distribution: EnergyDistribution = EnergyDistribution(),
    concept: EnergyConcept = EnergyConcept(),
) -> pd.DataFrame:
    d, c = distribution, concept
    b_p = _check_probs(d.building_probs, "building_probs")

    temp = rng.normal(d.temperature_mean, d.temperature_std, n).round(1)
    humidity = (100 * rng.beta(d.humidity_alpha, d.humidity_beta, n)).round(1)
    hour = rng.integers(0, 24, n)
    occupancy = rng.poisson(d.occupancy_mean, n)
    b_idx = rng.choice(len(ENERGY_BUILDINGS), size=n, p=b_p)
    weekend = rng.random(n) < d.weekend_prob

    load = (
        np.asarray(c.building_base)[b_idx]
        + c.w_occupancy * occupancy
        + c.w_comfort * (temp - 20.0) ** 2
        + c.w_humidity * humidity
        + c.w_peak_hour * np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    )
    non_residential = np.asarray(ENERGY_BUILDINGS)[b_idx] != "residential"
    load = np.where(weekend & non_residential, load * c.weekend_factor, load)
    energy = np.clip(load + rng.normal(0, c.noise_std, n), 0, None).round(2)

    return pd.DataFrame({
        "temperature_c": temp,
        "humidity_pct": humidity,
        "hour": hour.astype(int),
        "occupancy": occupancy.astype(int),
        "building_type": np.asarray(ENERGY_BUILDINGS)[b_idx],
        "day_type": np.where(weekend, "weekend", "weekday"),
        ENERGY_TARGET: energy,
    })


ENERGY_COVARIATE_SHIFT = EnergyDistribution(
    temperature_mean=29.0,                 # heat wave
    occupancy_mean=75.0,
    building_probs=(0.30, 0.40, 0.30),
)
ENERGY_CONCEPT_SHIFT = EnergyConcept(
    w_occupancy=0.5,                       # e.g. efficiency upgrade
    w_comfort=0.95,                        # e.g. new cooling equipment behaves differently
    building_base=(100.0, 55.0, 90.0),
)


# =====================================================================================
# Task registry: a single place describing each task
# =====================================================================================
@dataclass(frozen=True)
class TaskSpec:
    name: str
    task_type: TaskType
    target: str
    numeric_features: list[str]
    categorical_features: list[str]
    generator: callable
    base_distribution: object
    base_concept: object
    shifted_distribution: object
    shifted_concept: object

    @property
    def features(self) -> list[str]:
        return self.numeric_features + self.categorical_features


TASKS: dict[TaskType, TaskSpec] = {
    "classification": TaskSpec(
        "credit_default", "classification", CREDIT_TARGET, CREDIT_NUMERIC, CREDIT_CATEGORICAL,
        generate_credit_data, CreditDistribution(), CreditConcept(),
        CREDIT_COVARIATE_SHIFT, CREDIT_CONCEPT_SHIFT,
    ),
    "regression": TaskSpec(
        "energy_consumption", "regression", ENERGY_TARGET, ENERGY_NUMERIC, ENERGY_CATEGORICAL,
        generate_energy_data, EnergyDistribution(), EnergyConcept(),
        ENERGY_COVARIATE_SHIFT, ENERGY_CONCEPT_SHIFT,
    ),
}


def _regime(spec: TaskSpec, kind: DriftKind | None):
    """Return the (distribution, concept) pair for the base regime (None) or a drift kind."""
    if kind is None:
        return spec.base_distribution, spec.base_concept
    if kind == "covariate":
        return spec.shifted_distribution, spec.base_concept
    if kind == "concept":
        return spec.base_distribution, spec.shifted_concept
    if kind == "both":
        return spec.shifted_distribution, spec.shifted_concept
    raise ValueError(f"Unknown drift kind: {kind!r}")


# =====================================================================================
# Public API 1: one static dataset
# =====================================================================================
SCENARIOS: dict[str, DriftKind | None] = {
    "stable": None,
    "covariate_drift": "covariate",
    "concept_drift": "concept",
    "covariate_and_concept_drift": "both",
}


def generate_dataset(task: TaskType, n: int, seed: int, scenario: str = "stable") -> pd.DataFrame:
    """Generate one dataset for `task` under a named scenario (see SCENARIOS)."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {list(TASKS)}")
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
    if n <= 0:
        raise ValueError("n must be positive")
    spec = TASKS[task]
    dist, concept = _regime(spec, SCENARIOS[scenario])
    return spec.generator(n, np.random.default_rng(seed), dist, concept)


# =====================================================================================
# Public API 2: a time-ordered stream of windows (for research experiments)
# =====================================================================================
def drift_weights(
    n_windows: int, pattern: DriftPattern, start: int = 0,
    transition: int = 1, period: int = 1,
) -> np.ndarray:
    """
    Fraction of rows drawn from the drifted regime in each window (0 = none, 1 = all).

    stable   : 0 everywhere
    sudden   : 0 before `start`, 1 from `start` onwards
    gradual  : rises linearly from 0 to 1 over `transition` windows beginning at `start`
    repeated : from `start`, alternates blocks of `period` windows: drifted, normal, drifted ...
    """
    if n_windows <= 0:
        raise ValueError("n_windows must be positive")
    if not 0 <= start <= n_windows:
        raise ValueError("start must be within [0, n_windows]")
    if transition < 1 or period < 1:
        raise ValueError("transition and period must be >= 1")

    w = np.zeros(n_windows)
    idx = np.arange(n_windows)
    if pattern == "stable":
        pass
    elif pattern == "sudden":
        w[idx >= start] = 1.0
    elif pattern == "gradual":
        w = np.clip((idx - start + 1) / transition, 0.0, 1.0)
    elif pattern == "repeated":
        after = idx >= start
        w[after] = (((idx[after] - start) // period) % 2 == 0).astype(float)
    else:
        raise ValueError(f"Unknown drift pattern: {pattern!r}")
    return w


def generate_stream(
    task: TaskType, n_windows: int, window_size: int, seed: int,
    pattern: DriftPattern = "stable", kind: DriftKind = "covariate",
    start: int = 0, transition: int = 1, period: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate a chronological stream.

    Returns
    -------
    stream : DataFrame with a `window` column (0, 1, 2 ...) followed by features and target.
             `window` is a time index and must NOT be used as a model feature.
    truth  : one row per window with `drift_weight` — the ground truth used later to
             measure detection delay and false alarms. Kept in a separate table so it
             can never leak into model inputs.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    spec = TASKS[task]
    rng = np.random.default_rng(seed)
    weights = drift_weights(n_windows, pattern, start, transition, period)
    base_d, base_c = _regime(spec, None)
    drift_d, drift_c = _regime(spec, kind)

    frames = []
    for i, w in enumerate(weights):
        n_drift = int(rng.binomial(window_size, w))
        parts = [spec.generator(window_size - n_drift, rng, base_d, base_c)]
        if n_drift:
            parts.append(spec.generator(n_drift, rng, drift_d, drift_c))
        block = pd.concat(parts, ignore_index=True)
        block = block.iloc[rng.permutation(len(block))].reset_index(drop=True)
        block.insert(0, "window", i)
        frames.append(block)

    stream = pd.concat(frames, ignore_index=True)
    truth = pd.DataFrame({
        "window": np.arange(n_windows),
        "drift_weight": weights,
        "is_drifted": weights >= 0.5,
    })
    return stream, truth


__all__ = [
    "TASKS", "SCENARIOS", "TaskSpec", "generate_dataset", "generate_stream", "drift_weights",
    "CreditDistribution", "CreditConcept", "EnergyDistribution", "EnergyConcept",
]

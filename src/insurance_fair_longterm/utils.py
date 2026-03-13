"""Utility functions: age-last-birthday, exposure calculations, matrix helpers."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


def age_last_birthday(age_exact: float) -> int:
    """Return age last birthday (floor of exact age)."""
    return int(math.floor(age_exact))


def split_exposure_at_birthdays(
    start_age: float,
    end_age: float,
) -> list[tuple[int, float]]:
    """Split an exposure interval [start_age, end_age) at integer age boundaries.

    Returns a list of (age_last_birthday, exposure_years) tuples, one per
    age-last-birthday in the interval.

    This is the core operation needed to convert raw observation intervals into
    per-integer-age rows for the Poisson GLM dataset (Appendix A, arXiv:2602.04791).

    Parameters
    ----------
    start_age:
        Exact age at start of interval (inclusive).
    end_age:
        Exact age at end of interval (exclusive — censored or transition time).

    Returns
    -------
    List of (alb, exposure) pairs where alb = age last birthday during that
    sub-interval and exposure is fractional years of exposure.

    Examples
    --------
    >>> split_exposure_at_birthdays(70.5, 71.9)
    [(70, 0.5), (71, 0.9)]
    """
    if end_age <= start_age:
        return []

    result: list[tuple[int, float]] = []
    current_age = start_age

    while current_age < end_age:
        alb = int(math.floor(current_age))
        next_birthday = float(alb + 1)
        segment_end = min(next_birthday, end_age)
        exposure = segment_end - current_age
        if exposure > 1e-10:
            result.append((alb, exposure))
        current_age = segment_end

    return result


def make_generator_matrix(
    states: list[str],
    transitions: dict[str, tuple[str, str]],
    rates: dict[str, float],
) -> np.ndarray:
    """Build a generator matrix Q from transition rates.

    Parameters
    ----------
    states:
        Ordered list of state names.
    transitions:
        Dict mapping transition label to (from_state, to_state).
    rates:
        Dict mapping transition label to intensity (lambda).

    Returns
    -------
    Q: ndarray of shape (n_states, n_states).
       Off-diagonal: Q[i, j] = rate of transition i -> j.
       Diagonal: Q[i, i] = -sum of all outgoing rates from i.
    """
    n = len(states)
    state_idx = {s: i for i, s in enumerate(states)}
    Q = np.zeros((n, n))

    for label, (from_s, to_s) in transitions.items():
        rate = rates.get(label, 0.0)
        i = state_idx[from_s]
        j = state_idx[to_s]
        Q[i, j] += rate

    # Set diagonal so rows sum to zero
    for i in range(n):
        Q[i, i] = -np.sum(Q[i, :])

    return Q


def absorbing_state_mask(
    states: list[str],
    absorbing_states: list[str],
) -> np.ndarray:
    """Boolean mask indicating which states are absorbing."""
    return np.array([s in absorbing_states for s in states])


def validate_transition_dict(
    transitions: dict[str, tuple[str, str]],
    states: list[str],
) -> None:
    """Raise ValueError if transitions reference unknown states."""
    state_set = set(states)
    for label, (from_s, to_s) in transitions.items():
        if from_s not in state_set:
            raise ValueError(
                f"Transition '{label}': from_state '{from_s}' not in states {states}"
            )
        if to_s not in state_set:
            raise ValueError(
                f"Transition '{label}': to_state '{to_s}' not in states {states}"
            )
        if from_s == to_s:
            raise ValueError(
                f"Transition '{label}': self-transition '{from_s}' -> '{to_s}' is not allowed"
            )


def coerce_covariate_frame(
    z: dict | pd.Series | pd.DataFrame,
    n_rows: int = 1,
) -> pd.DataFrame:
    """Convert covariate input to a DataFrame with n_rows rows.

    Accepts a single dict/Series (broadcast to n_rows) or a DataFrame
    (must already have n_rows rows).
    """
    if isinstance(z, dict):
        return pd.DataFrame([z] * n_rows)
    elif isinstance(z, pd.Series):
        return pd.DataFrame([z.to_dict()] * n_rows)
    elif isinstance(z, pd.DataFrame):
        if len(z) != n_rows and n_rows != 1:
            raise ValueError(
                f"Expected DataFrame with {n_rows} rows, got {len(z)}"
            )
        return z.reset_index(drop=True)
    else:
        raise TypeError(f"Unsupported covariate type: {type(z)}")


def demographic_parity_gap(
    premiums: pd.Series,
    groups: pd.Series,
    reference_group: str,
) -> pd.Series:
    """Compute standardised premium gap (SPG) per group vs reference group.

    SPG(s, x*) = (E[P|S=s] - E[P|S=s_ref]) / std[P|S=s_ref]

    Parameters
    ----------
    premiums:
        Series of premium values.
    groups:
        Series of group labels (same index as premiums).
    reference_group:
        Label of the reference group.

    Returns
    -------
    Series indexed by group label with SPG value.
    """
    ref_mask = groups == reference_group
    if not ref_mask.any():
        raise ValueError(f"Reference group '{reference_group}' not found in groups")

    ref_premiums = premiums[ref_mask]
    ref_mean = ref_premiums.mean()
    ref_std = ref_premiums.std()

    if ref_std < 1e-12:
        raise ValueError("Reference group has zero variance in premiums")

    result: dict[str, float] = {}
    for g in groups.unique():
        g_mask = groups == g
        g_mean = premiums[g_mask].mean()
        result[g] = (g_mean - ref_mean) / ref_std

    return pd.Series(result)

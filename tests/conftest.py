"""Shared test fixtures for insurance-fair-longterm tests.

All synthetic data is generated deterministically (fixed seeds) so tests
are reproducible. No actual insurance data is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import make_panel_data  # noqa: F401 - used in fixtures below


# ---- State machine definitions ----

@pytest.fixture
def three_state_config():
    """Three-state HRS-style model: healthy, disabled, dead."""
    return {
        "states": ["healthy", "disabled", "dead"],
        "transitions": {
            "hd": ("healthy", "disabled"),
            "dh": ("disabled", "healthy"),
            "hx": ("healthy", "dead"),
            "dx": ("disabled", "dead"),
        },
        "absorbing_states": ["dead"],
    }


@pytest.fixture
def four_state_ip_config():
    """4-state IP model: healthy, sick, recovered, dead."""
    return {
        "states": ["healthy", "sick", "recovered", "dead"],
        "transitions": {
            "hs": ("healthy", "sick"),
            "sr": ("sick", "recovered"),
            "sd": ("sick", "dead"),
            "hd": ("healthy", "dead"),
            "rs": ("recovered", "sick"),
            "rd": ("recovered", "dead"),
        },
        "absorbing_states": ["dead"],
    }


@pytest.fixture
def motor_config():
    """3-state motor NCD model."""
    return {
        "states": ["active", "claimed", "lapsed"],
        "transitions": {
            "ac": ("active", "claimed"),
            "ca": ("claimed", "active"),
            "al": ("active", "lapsed"),
            "cl": ("claimed", "lapsed"),
        },
        "absorbing_states": ["lapsed"],
    }


# ---- Synthetic data generators ----
# (make_panel_data imported from helpers)


@pytest.fixture
def raw_panel_data():
    return make_panel_data(n_individuals=500, n_years=8, seed=42, with_sensitive=True)


@pytest.fixture
def raw_panel_data_no_sensitive():
    return make_panel_data(n_individuals=500, n_years=8, seed=42, with_sensitive=False)


@pytest.fixture
def poisson_df(raw_panel_data, three_state_config):
    """Pre-built Poisson GLM dataset from raw panel data."""
    from insurance_fair_longterm.data import restructure_panel_data

    config = three_state_config
    return restructure_panel_data(
        raw_panel_data,
        id_col="person_id",
        start_age_col="start_age",
        end_age_col="end_age",
        start_state_col="start_state",
        end_state_col="end_state",
        covariate_cols=["occupation_class", "ethnicity"],
        states=config["states"],
        transitions=config["transitions"],
        absorbing_states=config["absorbing_states"],
    )


@pytest.fixture
def fitted_fitter(poisson_df, three_state_config):
    """Pre-fitted MultiStateTransitionFitter."""
    from insurance_fair_longterm import MultiStateTransitionFitter

    config = three_state_config
    fitter = MultiStateTransitionFitter(
        states=config["states"],
        transitions=config["transitions"],
        covariate_cols=["occupation_class"],
        age_col="age",
        exposure_col="exposure",
        sensitive_col="ethnicity",
    )
    fitter.fit(poisson_df)
    return fitter


@pytest.fixture
def fitted_fitter_with_ethnicity(poisson_df, three_state_config):
    """Fitter that includes ethnicity as a covariate."""
    from insurance_fair_longterm import MultiStateTransitionFitter

    config = three_state_config
    fitter = MultiStateTransitionFitter(
        states=config["states"],
        transitions=config["transitions"],
        covariate_cols=["occupation_class", "ethnicity"],
        age_col="age",
        exposure_col="exposure",
        sensitive_col="ethnicity",
    )
    fitter.fit(poisson_df)
    return fitter


@pytest.fixture
def calculator(fitted_fitter):
    """Pre-built LongTermPremiumCalculator."""
    from insurance_fair_longterm import LongTermPremiumCalculator

    return LongTermPremiumCalculator(
        fitter=fitted_fitter,
        benefit_state="disabled",
        premium_state="healthy",
        benefit_amount=1.0,
        discount_rate=0.03,
        max_age=85,
    )

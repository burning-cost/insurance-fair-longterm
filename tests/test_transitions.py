"""Tests for MultiStateTransitionFitter."""

import numpy as np
import pandas as pd
import pytest

from insurance_fair_longterm import MultiStateTransitionFitter
from insurance_fair_longterm.data import restructure_panel_data


STATES = ["healthy", "disabled", "dead"]
TRANSITIONS = {
    "hd": ("healthy", "disabled"),
    "dh": ("disabled", "healthy"),
    "hx": ("healthy", "dead"),
    "dx": ("disabled", "dead"),
}


class TestMultiStateTransitionFitterInit:
    def test_basic_init(self):
        f = MultiStateTransitionFitter(
            states=STATES,
            transitions=TRANSITIONS,
        )
        assert not f.is_fitted
        assert f.states == STATES

    def test_invalid_transition_states(self):
        with pytest.raises(ValueError, match="from_state"):
            MultiStateTransitionFitter(
                states=STATES,
                transitions={"bad": ("nonexistent", "dead")},
            )

    def test_repr_unfitted(self):
        f = MultiStateTransitionFitter(states=STATES, transitions=TRANSITIONS)
        assert "unfitted" in repr(f)

    def test_repr_fitted(self, fitted_fitter):
        assert "fitted" in repr(fitted_fitter)


class TestMultiStateTransitionFitterFit:
    def test_fit_returns_self(self, poisson_df, three_state_config):
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
            covariate_cols=["occupation_class"],
        )
        result = fitter.fit(poisson_df)
        assert result is fitter

    def test_models_created(self, fitted_fitter):
        assert fitted_fitter.is_fitted
        # Should have models for all non-absorbing transitions
        assert len(fitted_fitter.models) == 4

    def test_model_labels(self, fitted_fitter):
        expected = {"hd", "dh", "hx", "dx"}
        assert set(fitted_fitter.models.keys()) == expected

    def test_from_to_states_correct(self, fitted_fitter):
        assert fitted_fitter.models["hd"].from_state == "healthy"
        assert fitted_fitter.models["hd"].to_state == "disabled"
        assert fitted_fitter.models["hx"].from_state == "healthy"
        assert fitted_fitter.models["hx"].to_state == "dead"

    def test_missing_columns_raises(self, three_state_config):
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
        )
        with pytest.raises(ValueError, match="Missing columns"):
            fitter.fit(pd.DataFrame({"x": [1]}))

    def test_missing_transition_rows_raises(self, poisson_df, three_state_config):
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
        )
        # Filter out all rows for one transition
        df_bad = poisson_df[poisson_df["transition"] != "hd"].copy()
        with pytest.raises(ValueError, match="No rows found"):
            fitter.fit(df_bad)

    def test_sensitive_col_included_in_formula(self, poisson_df, three_state_config):
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
            covariate_cols=["occupation_class"],
            sensitive_col="ethnicity",
        )
        fitter.fit(poisson_df)
        # Check that ethnicity appears in the formula
        for model in fitter.models.values():
            assert "ethnicity" in model.formula


class TestTransitionRates:
    def test_rates_positive(self, fitted_fitter, poisson_df):
        rates = fitted_fitter.transition_rates(poisson_df)
        for label, arr in rates.items():
            assert (arr > 0).all(), f"Non-positive rates in {label}"

    def test_rates_shape(self, fitted_fitter, poisson_df):
        n = len(poisson_df[poisson_df["transition"] == "hd"])
        rates = fitted_fitter.transition_rates(
            poisson_df[poisson_df["transition"] == "hd"]
        )
        assert rates["hd"].shape == (n,)

    def test_require_fitted_raises(self, three_state_config, poisson_df):
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
        )
        with pytest.raises(RuntimeError, match="fit()"):
            fitter.transition_rates(poisson_df)


class TestGeneratorMatrix:
    def test_shape(self, fitted_fitter):
        Q = fitted_fitter.generator_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        assert Q.shape == (3, 3)

    def test_rows_sum_to_zero(self, fitted_fitter):
        Q = fitted_fitter.generator_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        row_sums = Q.sum(axis=1)
        np.testing.assert_allclose(row_sums, 0.0, atol=1e-10)

    def test_off_diagonal_positive(self, fitted_fitter):
        Q = fitted_fitter.generator_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        n = len(STATES)
        for i in range(n):
            for j in range(n):
                if i != j:
                    # Off-diagonal from non-absorbing states should be non-negative
                    state = STATES[i]
                    if state != "dead":
                        assert Q[i, j] >= 0, f"Negative off-diagonal Q[{i},{j}]"

    def test_different_ages_give_different_Q(self, fitted_fitter):
        Q1 = fitted_fitter.generator_matrix({"occupation_class": 2, "ethnicity": "white"}, age=45)
        Q2 = fitted_fitter.generator_matrix({"occupation_class": 2, "ethnicity": "white"}, age=70)
        # Rates should differ by age (age is a covariate)
        assert not np.allclose(Q1, Q2)

    def test_transition_rates_for_covariate(self, fitted_fitter):
        rates = fitted_fitter.transition_rates_for_covariate(
            {"occupation_class": 1, "ethnicity": "white"},
            age=50,
        )
        assert isinstance(rates, dict)
        assert set(rates.keys()) == set(fitted_fitter.models.keys())
        for r in rates.values():
            assert r > 0


class TestSummary:
    def test_summary_returns_dataframe(self, fitted_fitter):
        s = fitted_fitter.summary()
        assert isinstance(s, pd.DataFrame)
        assert "transition" in s.columns
        assert "coefficient" in s.columns

    def test_summary_has_all_transitions(self, fitted_fitter):
        s = fitted_fitter.summary()
        assert set(s["transition"].unique()) == set(fitted_fitter.models.keys())

    def test_model_aic_positive(self, fitted_fitter):
        for model in fitted_fitter.models.values():
            assert model.aic > 0

    def test_model_deviance_positive(self, fitted_fitter):
        for model in fitted_fitter.models.values():
            assert model.deviance >= 0

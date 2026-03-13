"""Tests for DiscriminationFreeRates (post-processing fairness)."""

import numpy as np
import pandas as pd
import pytest

from insurance_fair_longterm import DiscriminationFreeRates, LongTermPremiumCalculator


class TestDiscriminationFreeRatesInit:
    def test_requires_fitted_fitter(self, three_state_config):
        from insurance_fair_longterm import MultiStateTransitionFitter
        config = three_state_config
        unfitted = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
        )
        with pytest.raises(ValueError, match="fitted"):
            DiscriminationFreeRates(unfitted, sensitive_col="ethnicity")

    def test_repr(self, fitted_fitter):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        assert "unfitted" in repr(adj)

    def test_repr_fitted(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        adj.fit(poisson_df)
        assert "fitted" in repr(adj)


class TestDiscriminationFreeRatesFit:
    def test_empirical_weights(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(
            fitted_fitter, "ethnicity", reference_distribution="empirical"
        )
        adj.fit(poisson_df)
        assert adj.reference_weights is not None
        # Weights should sum to 1
        assert abs(adj.reference_weights.sum() - 1.0) < 1e-10

    def test_uniform_weights(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(
            fitted_fitter, "ethnicity", reference_distribution="uniform"
        )
        adj.fit(poisson_df)
        n_groups = len(adj.reference_weights)
        expected = 1.0 / n_groups
        for w in adj.reference_weights:
            assert abs(w - expected) < 1e-10

    def test_user_supplied_weights(self, fitted_fitter, poisson_df):
        weights = pd.Series({"white": 0.6, "non_white": 0.4})
        adj = DiscriminationFreeRates(
            fitted_fitter, "ethnicity", reference_distribution=weights
        )
        adj.fit(poisson_df)
        assert abs(adj.reference_weights.sum() - 1.0) < 1e-10

    def test_missing_sensitive_col(self, fitted_fitter):
        adj = DiscriminationFreeRates(fitted_fitter, "missing_col")
        with pytest.raises(ValueError, match="sensitive_col"):
            adj.fit(pd.DataFrame({"x": [1]}))

    def test_invalid_reference_distribution(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(
            fitted_fitter, "ethnicity", reference_distribution="invalid"
        )
        with pytest.raises(ValueError, match="reference_distribution"):
            adj.fit(poisson_df)

    def test_requires_fit_before_adjusted_rates(self, fitted_fitter):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        with pytest.raises(RuntimeError, match="fit()"):
            adj.adjusted_rates({"occupation_class": 1}, age=50)


class TestAdjustedRates:
    def test_adjusted_rates_positive(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        adj.fit(poisson_df)
        rates = adj.adjusted_rates(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        for label, rate in rates.items():
            assert rate > 0, f"Non-positive adjusted rate for {label}"

    def test_adjusted_rates_are_dict(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        adj.fit(poisson_df)
        rates = adj.adjusted_rates({"occupation_class": 2}, age=55)
        assert isinstance(rates, dict)
        assert set(rates.keys()) == set(fitted_fitter.models.keys())

    def test_adjusted_generator_matrix_shape(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        adj.fit(poisson_df)
        Q = adj.adjusted_generator_matrix({"occupation_class": 2}, age=55)
        assert Q.shape == (3, 3)

    def test_adjusted_generator_matrix_rows_sum_to_zero(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        adj.fit(poisson_df)
        Q = adj.adjusted_generator_matrix({"occupation_class": 2}, age=55)
        np.testing.assert_allclose(Q.sum(axis=1), 0.0, atol=1e-10)


class TestAdjustedPremium:
    def test_adjusted_premium_positive(self, fitted_fitter, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter, "ethnicity")
        adj.fit(poisson_df)

        adj_calc = LongTermPremiumCalculator(
            fitter=fitted_fitter,
            benefit_state="disabled",
            premium_state="healthy",
            benefit_amount=1.0,
            discount_rate=0.03,
            max_age=80,
            fairness_adjuster=adj,
        )
        p = adj_calc.fair_premium(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        assert p > 0

    def test_adjusted_and_raw_premiums_differ(self, fitted_fitter_with_ethnicity, poisson_df):
        """When ethnicity is in the model, adjustment should change the premium."""
        adj = DiscriminationFreeRates(fitted_fitter_with_ethnicity, "ethnicity")
        adj.fit(poisson_df)

        z_white = {"occupation_class": 2, "ethnicity": "white"}
        z_nonwhite = {"occupation_class": 2, "ethnicity": "non_white"}

        raw_calc = LongTermPremiumCalculator(
            fitter=fitted_fitter_with_ethnicity,
            benefit_state="disabled",
            premium_state="healthy",
            max_age=75,
        )
        adj_calc = LongTermPremiumCalculator(
            fitter=fitted_fitter_with_ethnicity,
            benefit_state="disabled",
            premium_state="healthy",
            max_age=75,
            fairness_adjuster=adj,
        )

        raw_white = raw_calc.fair_premium(z_white, 50)
        raw_nonwhite = raw_calc.fair_premium(z_nonwhite, 50)
        adj_white = adj_calc.fair_premium(z_white, 50)
        adj_nonwhite = adj_calc.fair_premium(z_nonwhite, 50)

        # After adjustment, both groups should have the same premium
        # (since adjustment marginalises out ethnicity)
        assert abs(adj_white - adj_nonwhite) < abs(raw_white - raw_nonwhite)


class TestRateDisparity:
    def test_rate_disparity_returns_dataframe(self, fitted_fitter_with_ethnicity, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter_with_ethnicity, "ethnicity")
        adj.fit(poisson_df)
        df_disp = adj.rate_disparity(
            poisson_df[poisson_df["transition"] == "hd"],
            age=55,
            transition_label="hd",
            reference_group="white",
        )
        assert isinstance(df_disp, pd.DataFrame)
        assert "group" in df_disp.columns
        assert "adj_disparity_ratio" in df_disp.columns

    def test_reference_group_ratio_is_one(self, fitted_fitter_with_ethnicity, poisson_df):
        adj = DiscriminationFreeRates(fitted_fitter_with_ethnicity, "ethnicity")
        adj.fit(poisson_df)
        df_disp = adj.rate_disparity(
            poisson_df[poisson_df["transition"] == "hd"],
            age=55,
            transition_label="hd",
            reference_group="white",
        )
        ref_row = df_disp[df_disp["group"] == "white"]
        assert abs(ref_row["raw_disparity_ratio"].iloc[0] - 1.0) < 1e-10

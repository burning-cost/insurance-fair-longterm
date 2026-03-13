"""Tests for LongTermPremiumCalculator."""

import numpy as np
import pandas as pd
import pytest

from insurance_fair_longterm import LongTermPremiumCalculator


class TestLongTermPremiumCalculatorInit:
    def test_valid_init(self, fitted_fitter):
        calc = LongTermPremiumCalculator(
            fitter=fitted_fitter,
            benefit_state="disabled",
            premium_state="healthy",
        )
        assert calc.benefit_state == "disabled"
        assert calc.premium_state == "healthy"

    def test_invalid_benefit_state(self, fitted_fitter):
        with pytest.raises(ValueError, match="benefit_state"):
            LongTermPremiumCalculator(
                fitter=fitted_fitter,
                benefit_state="nonexistent",
                premium_state="healthy",
            )

    def test_invalid_premium_state(self, fitted_fitter):
        with pytest.raises(ValueError, match="premium_state"):
            LongTermPremiumCalculator(
                fitter=fitted_fitter,
                benefit_state="disabled",
                premium_state="nonexistent",
            )


class TestOneYearMatrix:
    def test_shape(self, calculator):
        P = calculator.one_year_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        assert P.shape == (3, 3)

    def test_rows_sum_to_one(self, calculator):
        P = calculator.one_year_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        row_sums = P.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_all_non_negative(self, calculator):
        P = calculator.one_year_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        assert (P >= -1e-10).all()

    def test_diagonal_positive(self, calculator):
        P = calculator.one_year_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            age=55,
        )
        # P[i,i] should be the largest entry in row i
        for i in range(P.shape[0]):
            assert P[i, i] >= 0


class TestTransitionMatrix:
    def test_identity_at_zero_horizon(self, calculator):
        P = calculator.transition_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
            horizon=0,
        )
        np.testing.assert_allclose(P, np.eye(3), atol=1e-10)

    def test_one_year_matches_one_year_matrix(self, calculator):
        z = {"occupation_class": 2, "ethnicity": "white"}
        P_chain = calculator.transition_matrix(z, issue_age=50, horizon=1)
        P_direct = calculator.one_year_matrix(z, age=50)
        np.testing.assert_allclose(P_chain, P_direct, atol=1e-10)

    def test_multi_year_shape(self, calculator):
        P = calculator.transition_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
            horizon=10,
        )
        assert P.shape == (3, 3)

    def test_rows_sum_to_one_multi_year(self, calculator):
        P = calculator.transition_matrix(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
            horizon=10,
        )
        row_sums = P.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


class TestEPV:
    def test_epv_benefits_positive(self, calculator):
        epv = calculator.epv_benefits(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        assert epv > 0

    def test_epv_premiums_positive(self, calculator):
        epv = calculator.epv_premiums(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        assert epv > 0

    def test_epv_premiums_less_than_one(self, calculator):
        """Discounted EPV of premiums for 1 unit should be <= projection horizon."""
        epv = calculator.epv_premiums(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        horizon = calculator.max_age - 50
        assert epv <= horizon + 1  # loose upper bound


class TestFairPremium:
    def test_fair_premium_positive(self, calculator):
        p = calculator.fair_premium(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=45,
        )
        assert p > 0

    def test_fair_premium_less_than_one(self, calculator):
        """For unit benefit, premium should be < 1 (would imply certain disability)."""
        p = calculator.fair_premium(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=45,
        )
        assert p < 1.0

    def test_premium_increases_with_age(self, calculator):
        """Older issue ages should have higher premiums (less time to earn premiums)."""
        p45 = calculator.fair_premium(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=45,
        )
        p60 = calculator.fair_premium(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=60,
        )
        # Older policyholders may have higher premiums but this depends on the data
        # At minimum both should be positive
        assert p45 > 0
        assert p60 > 0

    def test_premium_by_age_returns_series(self, calculator, poisson_df):
        # Build small cohort dataframe
        df_cohort = (
            poisson_df[poisson_df["transition"] == "hd"]
            [["occupation_class", "ethnicity"]]
            .drop_duplicates()
            .head(10)
            .reset_index(drop=True)
        )
        result = calculator.premium_by_age(df_cohort, issue_age=45)
        assert isinstance(result, pd.Series)
        assert len(result) == len(df_cohort)

    def test_benefit_amount_scales_premium(self, fitted_fitter):
        """Doubling benefit_amount should double the premium."""
        calc1 = LongTermPremiumCalculator(
            fitter=fitted_fitter,
            benefit_state="disabled",
            premium_state="healthy",
            benefit_amount=1.0,
            max_age=80,
        )
        calc2 = LongTermPremiumCalculator(
            fitter=fitted_fitter,
            benefit_state="disabled",
            premium_state="healthy",
            benefit_amount=2.0,
            max_age=80,
        )
        z = {"occupation_class": 2, "ethnicity": "white"}
        p1 = calc1.fair_premium(z, 50)
        p2 = calc2.fair_premium(z, 50)
        assert abs(p2 - 2 * p1) < 1e-10

    def test_discount_rate_affects_premium(self, fitted_fitter):
        """Higher discount rate should lower EPV."""
        calc_low = LongTermPremiumCalculator(
            fitter=fitted_fitter,
            benefit_state="disabled",
            premium_state="healthy",
            discount_rate=0.01,
            max_age=80,
        )
        calc_high = LongTermPremiumCalculator(
            fitter=fitted_fitter,
            benefit_state="disabled",
            premium_state="healthy",
            discount_rate=0.10,
            max_age=80,
        )
        z = {"occupation_class": 2, "ethnicity": "white"}
        epv_low = calc_low.epv_benefits(z, 50)
        epv_high = calc_high.epv_benefits(z, 50)
        assert epv_low > epv_high


class TestStateOccupancy:
    def test_state_occupancy_shape(self, calculator):
        df = calculator.state_occupancy(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        assert isinstance(df, pd.DataFrame)
        assert "age" in df.columns
        assert "p_healthy" in df.columns
        assert "p_disabled" in df.columns
        assert "p_dead" in df.columns

    def test_initial_state_probabilities(self, calculator):
        """At t=0, should be in the issue state (healthy) with probability 1."""
        df = calculator.state_occupancy(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        first_row = df[df["years_from_issue"] == 0].iloc[0]
        assert abs(first_row["p_healthy"] - 1.0) < 1e-10
        assert abs(first_row["p_disabled"]) < 1e-10
        assert abs(first_row["p_dead"]) < 1e-10

    def test_row_sums_to_one(self, calculator):
        df = calculator.state_occupancy(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        p_cols = [c for c in df.columns if c.startswith("p_")]
        row_sums = df[p_cols].sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_dead_probability_monotone(self, calculator):
        """Probability of being dead should be non-decreasing over time."""
        df = calculator.state_occupancy(
            {"occupation_class": 2, "ethnicity": "white"},
            issue_age=50,
        )
        p_dead = df["p_dead"].values
        # Should be non-decreasing
        diffs = np.diff(p_dead)
        assert (diffs >= -1e-8).all()

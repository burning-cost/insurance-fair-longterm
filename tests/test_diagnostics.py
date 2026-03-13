"""Tests for TransitionDiagnostics."""

import numpy as np
import pandas as pd
import pytest

from insurance_fair_longterm import TransitionDiagnostics, MultiStateTransitionFitter


class TestTransitionDiagnosticsInit:
    def test_requires_fitted_fitter(self, three_state_config):
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
        )
        with pytest.raises(ValueError, match="fitted"):
            TransitionDiagnostics(fitter)

    def test_valid_init(self, fitted_fitter):
        diag = TransitionDiagnostics(fitted_fitter)
        assert diag.fitter is fitted_fitter


class TestPearsonTest:
    def test_returns_dataframe(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.pearson_test(poisson_df)
        assert isinstance(result, pd.DataFrame)
        assert "chi2_stat" in result.columns
        assert "p_value" in result.columns

    def test_has_all_transitions(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.pearson_test(poisson_df)
        assert set(result["transition"]) == set(fitted_fitter.models.keys())


class TestOverdispersionTest:
    def test_returns_dataframe(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.overdispersion_test(poisson_df)
        assert isinstance(result, pd.DataFrame)
        assert "phi" in result.columns
        assert "overdispersion_flag" in result.columns

    def test_phi_positive(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.overdispersion_test(poisson_df)
        assert (result["phi"] > 0).all()


class TestConvergenceSummary:
    def test_returns_dataframe(self, fitted_fitter):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.convergence_summary()
        assert isinstance(result, pd.DataFrame)
        assert "aic" in result.columns
        assert "deviance" in result.columns

    def test_aic_positive(self, fitted_fitter):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.convergence_summary()
        assert (result["aic"] > 0).all()


class TestCovariatSignificance:
    def test_returns_dataframe(self, fitted_fitter):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.covariate_significance()
        assert isinstance(result, pd.DataFrame)
        assert "p_value" in result.columns
        assert "significant_05" in result.columns

    def test_p_values_in_range(self, fitted_fitter):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.covariate_significance()
        assert (result["p_value"] >= 0).all()
        assert (result["p_value"] <= 1).all()


class TestFullReport:
    def test_returns_dict(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        report = diag.full_report(poisson_df)
        assert isinstance(report, dict)
        assert "pearson" in report
        assert "overdispersion" in report
        assert "convergence" in report
        assert "significance" in report

    def test_all_values_are_dataframes(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        report = diag.full_report(poisson_df)
        for key, val in report.items():
            assert isinstance(val, pd.DataFrame), f"{key} is not a DataFrame"


class TestDevianceByAge:
    def test_returns_dataframe(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.deviance_by_age(poisson_df)
        assert isinstance(result, pd.DataFrame)

    def test_has_transition_column(self, fitted_fitter, poisson_df):
        diag = TransitionDiagnostics(fitted_fitter)
        result = diag.deviance_by_age(poisson_df)
        if len(result) > 0:
            assert "transition" in result.columns
            assert "age" in result.columns

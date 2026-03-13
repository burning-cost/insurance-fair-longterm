"""Tests for ExposureReweighter (inverse probability weighting)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn", reason="scikit-learn required for ExposureReweighter")


from insurance_fair_longterm import ExposureReweighter


def make_reweighter_config(three_state_config):
    return {
        "states": three_state_config["states"],
        "transitions": three_state_config["transitions"],
        "covariate_cols": ["occupation_class"],
        "age_col": "age",
        "exposure_col": "exposure",
        "absorbing_states": three_state_config["absorbing_states"],
    }


class TestExposureReweighterInit:
    def test_basic_init(self, three_state_config):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
        )
        assert not rw._fitted

    def test_missing_sklearn(self, three_state_config, monkeypatch):
        import insurance_fair_longterm.fairness.reweight as rw_mod
        monkeypatch.setattr(rw_mod, "_sklearn_available", False)
        with pytest.raises(ImportError, match="scikit-learn"):
            ExposureReweighter(
                fitter_config=make_reweighter_config(three_state_config),
                sensitive_col="ethnicity",
            )


class TestExposureReweighterFit:
    def test_fit_returns_self(self, three_state_config, poisson_df):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
        )
        result = rw.fit(poisson_df)
        assert result is rw

    def test_fitter_is_fitted_after_fit(self, three_state_config, poisson_df):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
        )
        rw.fit(poisson_df)
        assert rw._fitted
        assert rw.fitter is not None
        assert rw.fitter.is_fitted

    def test_missing_sensitive_col(self, three_state_config):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="missing",
        )
        with pytest.raises(ValueError, match="sensitive_col"):
            rw.fit(pd.DataFrame({"x": [1]}))

    def test_adjusted_generator_matrix(self, three_state_config, poisson_df):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
        )
        rw.fit(poisson_df)
        Q = rw.adjusted_generator_matrix({"occupation_class": 2}, age=55)
        assert Q.shape == (3, 3)
        np.testing.assert_allclose(Q.sum(axis=1), 0.0, atol=1e-8)

    def test_requires_fit_before_predict(self, three_state_config):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
        )
        with pytest.raises(RuntimeError, match="fit()"):
            rw.adjusted_generator_matrix({"occupation_class": 2}, age=55)

    def test_weight_clip(self, three_state_config, poisson_df):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
            weight_clip=5.0,
        )
        rw.fit(poisson_df)
        assert rw._fitted

    def test_uniform_target_distribution(self, three_state_config, poisson_df):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
            target_distribution="uniform",
        )
        rw.fit(poisson_df)
        assert rw._fitted

    def test_repr(self, three_state_config):
        rw = ExposureReweighter(
            fitter_config=make_reweighter_config(three_state_config),
            sensitive_col="ethnicity",
        )
        assert "ExposureReweighter" in repr(rw)
        assert "unfitted" in repr(rw)

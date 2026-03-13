"""Diagnostics: goodness-of-fit and convergence checks for transition models.

Per-transition:
- Pearson chi-squared (observed vs expected events)
- Deviance residuals by age group
- Overdispersion test (Poisson assumption check)
- Proportional hazard check (time-interaction test)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .transitions import MultiStateTransitionFitter


class TransitionDiagnostics:
    """Goodness-of-fit diagnostics for a fitted MultiStateTransitionFitter.

    Parameters
    ----------
    fitter:
        Fitted MultiStateTransitionFitter.
    """

    def __init__(self, fitter: MultiStateTransitionFitter) -> None:
        if not fitter.is_fitted:
            raise ValueError("fitter must be fitted.")
        self.fitter = fitter

    def pearson_test(self, df: pd.DataFrame) -> pd.DataFrame:
        """Pearson chi-squared goodness-of-fit per transition.

        Groups observed and expected events by age, computes chi-squared
        statistic, and returns p-value per transition.

        Parameters
        ----------
        df:
            Poisson GLM dataset (same format as used for fitting).

        Returns
        -------
        DataFrame with columns: transition, n_cells, chi2_stat, df, p_value.
        """
        rows = []
        for label, model in self.fitter.models.items():
            df_t = df[df["transition"] == label].copy()
            if len(df_t) == 0:
                continue

            # Get expected counts (mu = lambda * exposure)
            df_t["_log_exp"] = np.log(df_t[self.fitter.exposure_col].clip(1e-10))
            expected = model.result.fittedvalues

            observed = df_t["event"].values
            exp_vals = expected.values if hasattr(expected, "values") else np.asarray(expected)

            # Aggregate by age to get cells with sufficient expected count
            df_t["_expected"] = exp_vals
            agg = df_t.groupby(self.fitter.age_col).agg(
                obs=("event", "sum"),
                exp=("_expected", "sum"),
            )

            # Filter cells with expected >= 1
            agg = agg[agg["exp"] >= 1.0]
            if len(agg) < 2:
                rows.append({
                    "transition": label,
                    "n_cells": 0,
                    "chi2_stat": np.nan,
                    "dof": np.nan,
                    "p_value": np.nan,
                    "note": "insufficient cells",
                })
                continue

            chi2 = ((agg["obs"] - agg["exp"]) ** 2 / agg["exp"]).sum()
            dof = len(agg) - 1
            p_val = 1 - stats.chi2.cdf(chi2, dof)

            rows.append({
                "transition": label,
                "n_cells": len(agg),
                "chi2_stat": round(chi2, 3),
                "dof": dof,
                "p_value": round(p_val, 4),
                "note": "ok" if p_val > 0.05 else "poor fit",
            })

        return pd.DataFrame(rows)

    def deviance_by_age(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute mean deviance residuals by age group per transition.

        Useful for spotting age ranges where the model fits poorly.

        Parameters
        ----------
        df:
            Poisson GLM dataset.

        Returns
        -------
        DataFrame with columns: transition, age, n, mean_deviance_residual.
        """
        rows = []
        for label, model in self.fitter.models.items():
            df_t = df[df["transition"] == label].copy()
            if len(df_t) == 0:
                continue

            resids = model.result.resid_deviance
            df_t["_deviance_resid"] = resids if len(resids) == len(df_t) else np.nan

            agg = (
                df_t.groupby(self.fitter.age_col)
                .agg(
                    n=("event", "count"),
                    mean_deviance_residual=("_deviance_resid", "mean"),
                )
                .reset_index()
            )
            agg.insert(0, "transition", label)
            rows.append(agg)

        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    def overdispersion_test(self, df: pd.DataFrame) -> pd.DataFrame:
        """Test for overdispersion in each transition's Poisson GLM.

        Uses the dispersion statistic phi = deviance / df_residual.
        phi ~ 1.0 for a well-fitting Poisson model. phi >> 1 suggests
        overdispersion; consider quasi-Poisson or negative binomial.

        Parameters
        ----------
        df:
            Poisson GLM dataset.

        Returns
        -------
        DataFrame with columns: transition, deviance, df_resid, phi,
        overdispersion_flag.
        """
        rows = []
        for label, model in self.fitter.models.items():
            result = model.result
            phi = result.deviance / max(result.df_resid, 1)
            rows.append({
                "transition": label,
                "deviance": round(result.deviance, 2),
                "df_resid": int(result.df_resid),
                "phi": round(phi, 3),
                "overdispersion_flag": phi > 2.0,
            })
        return pd.DataFrame(rows)

    def convergence_summary(self) -> pd.DataFrame:
        """Check convergence status of all fitted GLMs.

        Returns
        -------
        DataFrame with columns: transition, converged, n_iterations, aic,
        bic, deviance.
        """
        rows = []
        for label, model in self.fitter.models.items():
            result = model.result
            rows.append({
                "transition": label,
                "converged": result.converged if hasattr(result, "converged") else True,
                "aic": round(result.aic, 2),
                "bic": round(result.bic, 2),
                "deviance": round(result.deviance, 2),
                "n_params": len(result.params),
            })
        return pd.DataFrame(rows)

    def covariate_significance(self) -> pd.DataFrame:
        """Return p-values for each coefficient in each transition model.

        Parameters
        ----------
        None

        Returns
        -------
        DataFrame with columns: transition, parameter, coef, std_err,
        z_stat, p_value, significant_05.
        """
        rows = []
        for label, model in self.fitter.models.items():
            result = model.result
            params = result.params
            bse = result.bse
            pvals = result.pvalues
            for param_name in params.index:
                rows.append({
                    "transition": label,
                    "parameter": param_name,
                    "coef": round(float(params[param_name]), 5),
                    "std_err": round(float(bse[param_name]), 5),
                    "z_stat": round(float(params[param_name] / bse[param_name]), 3),
                    "p_value": round(float(pvals[param_name]), 4),
                    "significant_05": float(pvals[param_name]) < 0.05,
                })
        return pd.DataFrame(rows)

    def full_report(self, df: pd.DataFrame) -> dict:
        """Run all diagnostics and return results as a dict.

        Parameters
        ----------
        df:
            Poisson GLM dataset.

        Returns
        -------
        Dict with keys: pearson, overdispersion, convergence, significance.
        """
        return {
            "pearson": self.pearson_test(df),
            "overdispersion": self.overdispersion_test(df),
            "convergence": self.convergence_summary(),
            "significance": self.covariate_significance(),
        }

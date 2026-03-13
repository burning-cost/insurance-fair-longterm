"""Post-processing: Discrimination-Free Rates via Lindholm marginalisation.

Adapted from Lindholm et al. (2022) for application at the transition-rate level
rather than the premium level. This is the approach in Section 5.3 of
arXiv:2602.04791 and is the recommended compliance path for UK insurers.

The method:
1. Fit Poisson GLMs including the sensitive attribute S.
2. For each individual z, compute the marginalised rate:
   lambda_m*(z, x) = (1/n) sum_k lambda_hat_m(z, x, s_k)
   where the sum is over the portfolio distribution of S.
3. Use marginalised rates in Kolmogorov equations.

This removes proxy discrimination: even if z contains covariates correlated
with S, the marginalisation corrects for the pathway z -> S -> lambda.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd

from ..transitions import MultiStateTransitionFitter
from ..utils import make_generator_matrix


class DiscriminationFreeRates:
    """Post-processing fairness adjustment via S-marginalisation.

    Implements the discrimination-free rate calculation from Lindholm et al.
    (2022) applied at the transition-rate level. For each transition type m,
    the adjusted rate for individual z at age x is:

        lambda_m*(z, x) = (1/|S_ref|) * sum_{s in S_ref} lambda_hat_m(z, x, s)

    where S_ref is the reference distribution of the sensitive attribute.

    Parameters
    ----------
    fitter:
        Fitted MultiStateTransitionFitter that includes the sensitive attribute
        as a covariate.
    sensitive_col:
        Column name for the sensitive attribute in the training data.
    reference_distribution:
        How to define the reference distribution over S:
        - 'empirical': use the empirical marginal distribution of S from the
          training data (default, recommended)
        - 'uniform': weight all observed values of S equally
        - pd.Series: user-supplied distribution indexed by S value with weights

    Notes
    -----
    If the fitter does not include sensitive_col in its formula, the adjusted
    rates equal the unadjusted rates (marginalisation has no effect).
    """

    def __init__(
        self,
        fitter: MultiStateTransitionFitter,
        sensitive_col: str,
        reference_distribution: Union[str, pd.Series] = "empirical",
    ) -> None:
        if not fitter.is_fitted:
            raise ValueError("fitter must be fitted before constructing DiscriminationFreeRates")

        self.fitter = fitter
        self.sensitive_col = sensitive_col
        self.reference_distribution = reference_distribution

        self._reference_weights: Optional[pd.Series] = None  # indexed by S value
        self._s_values: Optional[list] = None
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "DiscriminationFreeRates":
        """Compute the reference distribution of S from training data.

        Parameters
        ----------
        df:
            The Poisson GLM dataset used to fit the fitter. Used only to
            extract the empirical distribution of sensitive_col.

        Returns
        -------
        self
        """
        if self.sensitive_col not in df.columns:
            raise ValueError(
                f"sensitive_col '{self.sensitive_col}' not found in df. "
                f"Available columns: {list(df.columns)}"
            )

        s_vals = df[self.sensitive_col]

        if isinstance(self.reference_distribution, pd.Series):
            self._reference_weights = self.reference_distribution.copy()
            self._reference_weights = self._reference_weights / self._reference_weights.sum()
        elif self.reference_distribution == "empirical":
            counts = s_vals.value_counts(normalize=True)
            self._reference_weights = counts
        elif self.reference_distribution == "uniform":
            unique_vals = s_vals.unique()
            self._reference_weights = pd.Series(
                1.0 / len(unique_vals),
                index=unique_vals,
            )
        else:
            raise ValueError(
                f"reference_distribution must be 'empirical', 'uniform', or a pd.Series. "
                f"Got: {self.reference_distribution}"
            )

        self._s_values = list(self._reference_weights.index)
        self._fitted = True
        return self

    def adjusted_rates(
        self,
        z: dict | pd.Series,
        age: int,
    ) -> dict[str, float]:
        """Compute marginalised transition rates for a single covariate vector.

        For each transition m:
            lambda_m*(z, x) = sum_s w(s) * lambda_hat_m(z, x, s)

        Parameters
        ----------
        z:
            Individual covariate vector (should NOT include sensitive_col —
            it is overridden by the marginalisation loop).
        age:
            Age last birthday.

        Returns
        -------
        Dict mapping transition label to marginalised rate.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before adjusted_rates().")

        # Initialise accumulators
        accum: dict[str, float] = {label: 0.0 for label in self.fitter.models}

        base_row = dict(z) if isinstance(z, pd.Series) else dict(z)
        base_row[self.fitter.age_col] = int(age)
        base_row["log_exposure"] = 0.0

        for s_val, weight in self._reference_weights.items():
            row = base_row.copy()
            row[self.sensitive_col] = s_val
            df_pred = pd.DataFrame([row])

            for label, model in self.fitter.models.items():
                rate = float(model.predict_rate(df_pred)[0])
                accum[label] += weight * rate

        return accum

    def adjusted_generator_matrix(
        self,
        z: dict | pd.Series,
        age: int,
    ) -> np.ndarray:
        """Build the generator matrix Q using marginalised rates.

        This method satisfies the interface expected by LongTermPremiumCalculator
        when passed as fairness_adjuster.

        Parameters
        ----------
        z:
            Individual covariate vector.
        age:
            Age last birthday.

        Returns
        -------
        Q: ndarray of shape (n_states, n_states).
        """
        rates = self.adjusted_rates(z, age)
        return make_generator_matrix(
            states=self.fitter.states,
            transitions=self.fitter.transitions,
            rates=rates,
        )

    def rate_disparity(
        self,
        df: pd.DataFrame,
        age: int,
        transition_label: str,
        reference_group: str,
    ) -> pd.DataFrame:
        """Compute pre- and post-adjustment rate disparities by group.

        Parameters
        ----------
        df:
            DataFrame of covariate vectors (one per individual).
        age:
            Age at which to evaluate rates.
        transition_label:
            Which transition to compare.
        reference_group:
            Value of sensitive_col to use as reference.

        Returns
        -------
        DataFrame with columns: group, mean_raw_rate, mean_adj_rate,
        raw_disparity_ratio, adj_disparity_ratio.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before rate_disparity().")

        if self.sensitive_col not in df.columns:
            raise ValueError(f"sensitive_col '{self.sensitive_col}' not in df.")

        model = self.fitter.models[transition_label]
        df_eval = df.copy()
        df_eval[self.fitter.age_col] = age
        df_eval["log_exposure"] = 0.0
        raw_rates = model.predict_rate(df_eval)

        adj_rates = np.array([
            self.adjusted_rates(row.to_dict(), age).get(transition_label, np.nan)
            for _, row in df.iterrows()
        ])

        groups = df[self.sensitive_col]
        ref_mask = groups == reference_group
        ref_raw_mean = raw_rates[ref_mask].mean()
        ref_adj_mean = adj_rates[ref_mask].mean()

        rows = []
        for g in sorted(groups.unique()):
            mask = groups == g
            grp_raw = raw_rates[mask].mean()
            grp_adj = adj_rates[mask].mean()
            rows.append({
                "group": g,
                "mean_raw_rate": grp_raw,
                "mean_adj_rate": grp_adj,
                "raw_disparity_ratio": grp_raw / ref_raw_mean if ref_raw_mean > 0 else np.nan,
                "adj_disparity_ratio": grp_adj / ref_adj_mean if ref_adj_mean > 0 else np.nan,
            })

        return pd.DataFrame(rows)

    @property
    def reference_weights(self) -> Optional[pd.Series]:
        """Reference distribution weights over S values."""
        return self._reference_weights

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        dist = (
            "user-supplied"
            if isinstance(self.reference_distribution, pd.Series)
            else self.reference_distribution
        )
        return (
            f"DiscriminationFreeRates({status}, "
            f"sensitive_col='{self.sensitive_col}', "
            f"reference_distribution='{dist}')"
        )

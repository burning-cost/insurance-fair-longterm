"""Pre-processing: Inverse probability reweighting to achieve S perp Z.

Each observation receives weight:
    w_k = P*(S = s_k) / P(S = s_k | Z = z_k)

where:
- P*(S) is the marginal distribution of S in the portfolio (target)
- P(S | Z) is estimated via logistic regression on the training data

These weights are then passed as freq_weights to the statsmodels Poisson GLM,
which re-fits the transition models on the reweighted data. The result is a
set of transition rates where S is approximately independent of Z in the
weighted distribution.

This is theoretically weaker than optimal transport (marginal independence only,
vs joint independence under OT), but handles categorical covariates naturally
and requires only logistic regression — no optimal transport infrastructure.

Reference: KB entry 1856, recommended addition not in arXiv:2602.04791.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder
    _sklearn_available = True
except ImportError:
    _sklearn_available = False

import statsmodels.api as sm
import statsmodels.formula.api as smf

from ..transitions import MultiStateTransitionFitter
from ..utils import validate_transition_dict


class ExposureReweighter:
    """Pre-processing fairness via inverse probability weighting.

    Fits a logistic regression model P(S | Z), then reweights the training
    data so that S is approximately independent of Z in the weighted
    distribution. A new set of Poisson GLMs is fitted on the reweighted data.

    Parameters
    ----------
    fitter_config:
        Dict of kwargs to pass to MultiStateTransitionFitter (states,
        transitions, covariate_cols, age_col, exposure_col). A new fitter
        is created without the sensitive attribute.
    sensitive_col:
        Column name for the sensitive attribute.
    propensity_covariates:
        Columns to use in the propensity model P(S | Z). Defaults to
        all covariate_cols in fitter_config.
    weight_clip:
        Clip weights to [1/weight_clip, weight_clip] to avoid extreme
        values. Default 10.0.
    target_distribution:
        Target distribution P*(S). 'marginal' (default) uses the empirical
        marginal; 'uniform' weights all S values equally; or a dict/Series
        mapping S value to probability.
    """

    def __init__(
        self,
        fitter_config: dict,
        sensitive_col: str,
        propensity_covariates: Optional[list[str]] = None,
        weight_clip: float = 10.0,
        target_distribution: str | dict | pd.Series = "marginal",
    ) -> None:
        if not _sklearn_available:
            raise ImportError(
                "scikit-learn is required for ExposureReweighter: "
                "pip install scikit-learn"
            )

        self.fitter_config = fitter_config
        self.sensitive_col = sensitive_col
        self.propensity_covariates = propensity_covariates or fitter_config.get(
            "covariate_cols", []
        )
        self.weight_clip = weight_clip
        self.target_distribution = target_distribution

        self._propensity_model: Optional[LogisticRegression] = None
        self._label_encoder: Optional[LabelEncoder] = None
        self._fitter: Optional[MultiStateTransitionFitter] = None
        self._fitted = False

    def _compute_weights(
        self, df: pd.DataFrame, s_vals: pd.Series
    ) -> np.ndarray:
        """Compute IPW weights for each row in df."""
        # Encode sensitive attribute
        self._label_encoder = LabelEncoder()
        s_encoded = self._label_encoder.fit_transform(s_vals)
        n_classes = len(self._label_encoder.classes_)

        # Fit propensity model
        X = pd.get_dummies(
            df[self.propensity_covariates], drop_first=False
        ).values.astype(float)

        self._propensity_model = LogisticRegression(
            max_iter=1000, multi_class="auto"
        )
        self._propensity_model.fit(X, s_encoded)

        # P(S | Z): probability of observed S value for each individual
        proba = self._propensity_model.predict_proba(X)
        p_s_given_z = proba[np.arange(len(s_encoded)), s_encoded]

        # Target distribution P*(S)
        if isinstance(self.target_distribution, str):
            if self.target_distribution == "marginal":
                counts = np.bincount(s_encoded, minlength=n_classes)
                p_star = counts / counts.sum()
            elif self.target_distribution == "uniform":
                p_star = np.ones(n_classes) / n_classes
            else:
                raise ValueError(
                    f"target_distribution must be 'marginal' or 'uniform'. "
                    f"Got: {self.target_distribution}"
                )
        elif isinstance(self.target_distribution, (dict, pd.Series)):
            dist = pd.Series(self.target_distribution)
            p_star_by_class = np.array([
                dist.get(cls, 0.0)
                for cls in self._label_encoder.classes_
            ])
            p_star_by_class = p_star_by_class / p_star_by_class.sum()
            p_star = p_star_by_class
        else:
            raise TypeError(f"Unsupported target_distribution type: {type(self.target_distribution)}")

        p_star_s = p_star[s_encoded]

        # IPW weights
        weights = p_star_s / np.clip(p_s_given_z, 1e-6, 1.0)
        # Clip extreme weights
        weights = np.clip(weights, 1.0 / self.weight_clip, self.weight_clip)

        return weights

    def fit(self, df: pd.DataFrame) -> "ExposureReweighter":
        """Compute IPW weights and fit new Poisson GLMs on reweighted data.

        Parameters
        ----------
        df:
            Poisson GLM dataset with sensitive_col included.

        Returns
        -------
        self
        """
        if self.sensitive_col not in df.columns:
            raise ValueError(
                f"sensitive_col '{self.sensitive_col}' not found in df."
            )

        # Compute weights once per individual (not per transition row)
        # Use only transition-specific rows to avoid duplicate IDs
        # We compute weights per row since the same individual appears multiple times
        s_vals = df[self.sensitive_col]
        weights = self._compute_weights(df, s_vals)
        df_w = df.copy()
        df_w["_ipw"] = weights

        # Build fitter config without sensitive attribute
        config = dict(self.fitter_config)
        covariate_cols = [
            c for c in config.get("covariate_cols", [])
            if c != self.sensitive_col
        ]
        config["covariate_cols"] = covariate_cols
        config.pop("sensitive_col", None)

        states = config.pop("states")
        transitions = config.pop("transitions")

        self._fitter = MultiStateTransitionFitter(
            states=states,
            transitions=transitions,
            **config,
        )

        # Fit with weighted GLMs
        self._fitter._fit_weighted(df_w, weight_col="_ipw")
        self._fitted = True
        return self

    @property
    def fitter(self) -> Optional[MultiStateTransitionFitter]:
        """The fitted MultiStateTransitionFitter trained on reweighted data."""
        return self._fitter

    def adjusted_generator_matrix(
        self,
        z: dict | pd.Series,
        age: int,
    ) -> np.ndarray:
        """Generator matrix using the reweighted fitter."""
        if not self._fitted:
            raise RuntimeError("Call fit() before adjusted_generator_matrix().")
        return self._fitter.generator_matrix(z, age)

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return (
            f"ExposureReweighter({status}, "
            f"sensitive_col='{self.sensitive_col}', "
            f"weight_clip={self.weight_clip})"
        )

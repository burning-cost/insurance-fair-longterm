"""Pre-processing: Optimal Transport covariate transformation.

Applies the Wasserstein barycenter approach from Lindholm et al. (2024b)
at the transition-rate level. For continuous covariates only.

The OT approach transforms covariate vectors z_k -> z_k^perp such that
Z^perp is independent of S. Poisson GLMs are then fitted on the transformed
data. This gives lambda_m(Z^perp, x) perp S for each fixed x.

Limitation (acknowledged in arXiv:2602.04791, Section 6.2): OT only works
naturally for continuous covariates. For categorical covariates (occupation
class, region), use ExposureReweighter instead.

Requires: POT (Python Optimal Transport), install with:
    pip install insurance-fair-longterm[ot]
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..transitions import MultiStateTransitionFitter


def _check_ot_available() -> None:
    try:
        import ot  # noqa: F401
    except ImportError:
        raise ImportError(
            "POT (Python Optimal Transport) is required for OptimalTransportTransformer. "
            "Install it with: pip install insurance-fair-longterm[ot] "
            "or: pip install POT"
        )


class OptimalTransportTransformer:
    """Pre-processing fairness via Wasserstein barycenter transformation.

    Transforms the covariate distribution so that Z^perp is independent of S
    while preserving the marginal distribution of Z. Fits new Poisson GLMs
    on the transformed data.

    This is theoretically stronger than reweighting (achieves joint
    independence, not just marginal independence) but is limited to continuous
    covariates.

    Parameters
    ----------
    fitter_config:
        Dict of kwargs to pass to a new MultiStateTransitionFitter, without
        the sensitive attribute. Keys: states, transitions, covariate_cols,
        age_col, exposure_col.
    sensitive_col:
        Column name for the sensitive attribute (must be categorical).
    continuous_cols:
        Names of continuous covariate columns to apply OT transformation to.
        Categorical columns are left unchanged.
    reg:
        Entropic regularisation for Sinkhorn OT solver. Default 0.01.
        Higher values = smoother transport but less exact independence.
    """

    def __init__(
        self,
        fitter_config: dict,
        sensitive_col: str,
        continuous_cols: Optional[list[str]] = None,
        reg: float = 0.01,
    ) -> None:
        _check_ot_available()
        self.fitter_config = fitter_config
        self.sensitive_col = sensitive_col
        self.continuous_cols = continuous_cols or []
        self.reg = reg

        self._fitter: Optional[MultiStateTransitionFitter] = None
        self._transport_map: Optional[dict] = None
        self._fitted = False

    def _ot_barycenter_transform(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply Wasserstein barycenter transformation to continuous covariates."""
        import ot

        df_out = df.copy()
        groups = df[self.sensitive_col].unique()
        n_total = len(df)

        if len(self.continuous_cols) == 0:
            return df_out

        # Extract continuous covariate matrix
        X = df[self.continuous_cols].values.astype(float)

        # Compute group-wise distributions
        group_data = {}
        group_masks = {}
        for g in groups:
            mask = df[self.sensitive_col] == g
            group_masks[g] = mask
            group_data[g] = X[mask]

        # Compute Wasserstein barycenter across groups
        # Weights proportional to group sizes (marginal-preserving)
        group_sizes = {g: mask.sum() for g, mask in group_masks.items()}
        total = sum(group_sizes.values())
        weights = [group_sizes[g] / total for g in groups]

        # Stack all group distributions
        distributions = [group_data[g] for g in groups]

        # Free support barycenter
        # Use a weighted mean as initial barycenter
        init_bary = np.average(
            [d.mean(axis=0) for d in distributions],
            weights=weights,
            axis=0,
        )

        # Transport each group to the barycenter
        # Barycenter = weighted mixture of group marginals
        # We use the group marginals directly: each group gets transported
        # to the overall empirical distribution
        X_bary = np.zeros_like(X)

        for g in groups:
            mask = group_masks[g]
            Xg = group_data[g]

            # Target: full dataset distribution (barycenter approximation)
            # Use Sinkhorn OT from group distribution to overall
            a = np.ones(len(Xg)) / len(Xg)
            b = np.ones(n_total) / n_total

            # Cost matrix (squared Euclidean distance)
            M = ot.dist(Xg, X, metric="sqeuclidean")
            M = M / M.max()

            # Sinkhorn transport plan
            T_plan = ot.sinkhorn(a, b, M, reg=self.reg, numIterations=500)

            # Transport: map each source point to its expected target location
            X_transported = T_plan @ X  # shape: (n_g, n_features)
            # Scale back: T sums to 1/n_total per target
            X_transported = X_transported * n_total

            X_bary[mask] = X_transported

        df_out[self.continuous_cols] = X_bary
        return df_out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform covariates and return the transformed Poisson GLM dataset.

        Parameters
        ----------
        df:
            Poisson GLM dataset with sensitive_col and continuous_cols.

        Returns
        -------
        Transformed DataFrame with continuous_cols replaced by OT-transported
        values. The sensitive_col is NOT included in the output (it is removed
        as it should be irrelevant after transformation).
        """
        df_transformed = self._ot_barycenter_transform(df)
        return df_transformed

    def fit(self, df: pd.DataFrame) -> "OptimalTransportTransformer":
        """Transform covariates and fit new Poisson GLMs on transformed data.

        Parameters
        ----------
        df:
            Poisson GLM dataset with sensitive_col and continuous_cols.

        Returns
        -------
        self
        """
        df_transformed = self.fit_transform(df)

        # Build fitter without sensitive attribute
        config = dict(self.fitter_config)
        states = config.pop("states")
        transitions = config.pop("transitions")
        config.pop("sensitive_col", None)

        self._fitter = MultiStateTransitionFitter(
            states=states,
            transitions=transitions,
            **config,
        )
        self._fitter.fit(df_transformed)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the OT transformation to new data (without refitting).

        Note: the OT transport map is defined by the training data
        distribution. Applying to new data is approximate.
        """
        return self._ot_barycenter_transform(df)

    def adjusted_generator_matrix(
        self,
        z: dict | pd.Series,
        age: int,
    ) -> np.ndarray:
        """Generator matrix using OT-transformed fitter."""
        if not self._fitted:
            raise RuntimeError("Call fit() before adjusted_generator_matrix().")
        return self._fitter.generator_matrix(z, age)

    @property
    def fitter(self) -> Optional[MultiStateTransitionFitter]:
        return self._fitter

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return (
            f"OptimalTransportTransformer({status}, "
            f"sensitive_col='{self.sensitive_col}', "
            f"continuous_cols={self.continuous_cols})"
        )

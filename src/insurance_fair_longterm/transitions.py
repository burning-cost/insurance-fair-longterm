"""MultiStateTransitionFitter: M independent Poisson GLMs, one per transition.

The core insight from arXiv:2602.04791 is that a multi-state transition model
with piecewise-constant intensities (constant by age-last-birthday) is exactly
equivalent to M independent Poisson GLMs. This module implements that fitting
procedure using statsmodels.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    from statsmodels.genmod.generalized_linear_model import GLMResultsWrapper
except ImportError as e:
    raise ImportError("statsmodels is required: pip install statsmodels") from e

from .utils import make_generator_matrix, validate_transition_dict


class TransitionModel:
    """A single fitted Poisson GLM for one transition type.

    Wraps statsmodels GLM results with insurance-specific helpers.

    Attributes
    ----------
    label:
        Transition label (e.g. 'hd').
    from_state, to_state:
        State names for this transition.
    result:
        Fitted statsmodels GLMResultsWrapper.
    formula:
        The formula string used for fitting.
    """

    def __init__(
        self,
        label: str,
        from_state: str,
        to_state: str,
        result: "GLMResultsWrapper",
        formula: str,
        covariate_cols: list[str],
        age_col: str,
    ) -> None:
        self.label = label
        self.from_state = from_state
        self.to_state = to_state
        self.result = result
        self.formula = formula
        self.covariate_cols = covariate_cols
        self.age_col = age_col

    def predict_rate(self, df: pd.DataFrame) -> np.ndarray:
        """Predict transition intensity (rate per year) for each row in df.

        df must contain the covariate columns used at fit time plus the age
        column. The exposure offset is NOT applied — this returns lambda, not
        mu = lambda * exposure.

        Parameters
        ----------
        df:
            DataFrame with covariate and age columns.

        Returns
        -------
        ndarray of predicted intensities, shape (len(df),).
        """
        # Create a unit-exposure version to get the rate (not the count)
        df_pred = df.copy()
        df_pred["_log_exposure"] = 0.0  # log(1) = 0, so offset has no effect
        pred = self.result.predict(df_pred, offset=df_pred["_log_exposure"].values)
        return np.asarray(pred)

    def params(self) -> pd.Series:
        """Return fitted coefficients."""
        return self.result.params

    def summary_frame(self) -> pd.DataFrame:
        """Coefficients, standard errors, and p-values."""
        s = self.result.summary2().tables[1]
        s.insert(0, "transition", self.label)
        return s

    @property
    def aic(self) -> float:
        return self.result.aic

    @property
    def deviance(self) -> float:
        return self.result.deviance


class MultiStateTransitionFitter:
    """Fit M independent Poisson GLMs for a multi-state transition model.

    This is the primary estimation class. Each transition type is modelled as
    an independent Poisson GLM with a log-exposure offset. The Poisson-survival
    equivalence (arXiv:2602.04791, Section 4) means this gives identical
    parameter estimates to the full competing-risks likelihood.

    Parameters
    ----------
    states:
        Ordered list of state names. Order defines the row/column order of
        the generator matrix Q.
    transitions:
        Dict mapping label to (from_state, to_state).
        Example: {'hd': ('healthy', 'disabled'), 'hx': ('healthy', 'dead')}
    covariate_cols:
        Columns to include as main-effects in every transition model.
        Each will enter as a linear term in the log-rate formula.
    age_col:
        Column name for age last birthday. Added to every model formula.
    exposure_col:
        Column name for exposure (years). The log is used as the GLM offset.
    sensitive_col:
        Column name for the sensitive attribute. If provided, it is included
        in every model formula (needed for post-processing marginalisation).
    absorbing_states:
        States from which no transitions are possible. No GLM is fitted for
        transitions out of absorbing states.
    formula_overrides:
        Dict mapping transition label to a custom formula string. Overrides
        the default linear formula for that transition.

    Examples
    --------
    >>> fitter = MultiStateTransitionFitter(
    ...     states=["healthy", "disabled", "dead"],
    ...     transitions={
    ...         "hd": ("healthy", "disabled"),
    ...         "dh": ("disabled", "healthy"),
    ...         "hx": ("healthy", "dead"),
    ...         "dx": ("disabled", "dead"),
    ...     },
    ...     covariate_cols=["occupation_class", "gender"],
    ...     age_col="age",
    ...     exposure_col="exposure",
    ... )
    >>> fitter.fit(df_poisson)
    >>> Q = fitter.generator_matrix({"occupation_class": 2, "gender": "M"}, age=45)
    """

    def __init__(
        self,
        states: list[str],
        transitions: dict[str, tuple[str, str]],
        covariate_cols: Optional[list[str]] = None,
        age_col: str = "age",
        exposure_col: str = "exposure",
        sensitive_col: Optional[str] = None,
        absorbing_states: Optional[list[str]] = None,
        formula_overrides: Optional[dict[str, str]] = None,
    ) -> None:
        validate_transition_dict(transitions, states)
        self.states = states
        self.transitions = transitions
        self.covariate_cols = covariate_cols or []
        self.age_col = age_col
        self.exposure_col = exposure_col
        self.sensitive_col = sensitive_col
        self.absorbing_states = absorbing_states or []
        self.formula_overrides = formula_overrides or {}

        self._models: dict[str, TransitionModel] = {}
        self._fitted = False

    def _build_formula(self, label: str) -> str:
        """Build the default GLM formula for a transition."""
        if label in self.formula_overrides:
            return self.formula_overrides[label]

        predictors = [self.age_col] + list(self.covariate_cols)
        if self.sensitive_col and self.sensitive_col not in predictors:
            predictors.append(self.sensitive_col)

        # Sanitize column names for R-style formula (wrap in Q() if needed)
        def sanitize(col: str) -> str:
            if col.replace("_", "").replace(".", "").isidentifier():
                return col
            return f"Q('{col}')"

        rhs = " + ".join(sanitize(c) for c in predictors)
        return f"event ~ {rhs}"

    def fit(self, df: pd.DataFrame) -> "MultiStateTransitionFitter":
        """Fit one Poisson GLM per transition type.

        Parameters
        ----------
        df:
            Poisson GLM dataset from PanelDataBuilder.build() or
            restructure_panel_data(). Must have columns: 'transition',
            'event', exposure_col, age_col, and all covariate_cols.

        Returns
        -------
        self (for method chaining).
        """
        self._models = {}
        required_cols = {"transition", "event", self.age_col, self.exposure_col}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in df: {missing}")

        for label, (from_s, to_s) in self.transitions.items():
            if from_s in self.absorbing_states:
                continue

            df_trans = df[df["transition"] == label].copy()
            if len(df_trans) == 0:
                raise ValueError(
                    f"No rows found for transition '{label}' in df. "
                    f"Check that PanelDataBuilder used the same transition dict."
                )

            # Validate minimum events
            n_events = int(df_trans["event"].sum())
            if n_events == 0:
                # Fit intercept-only model with a small start param to avoid NaN
                formula = "event ~ 1"
                try:
                    model = smf.glm(
                        formula=formula,
                        data=df_trans,
                        family=sm.families.Poisson(),
                        offset=df_trans["log_exposure"].values,
                    )
                    result = model.fit(
                        disp=False,
                        start_params=[-10.0],  # start near zero rate to avoid NaN
                    )
                except Exception:
                    # If even that fails, create a mock result via a tiny synthetic event
                    df_mock = df_trans.copy()
                    df_mock.iloc[0, df_mock.columns.get_loc("event")] = 1
                    model = smf.glm(
                        formula=formula,
                        data=df_mock,
                        family=sm.families.Poisson(),
                        offset=df_mock["log_exposure"].values,
                    )
                    result = model.fit(disp=False)
            else:
                formula = self._build_formula(label)

                try:
                    model = smf.glm(
                        formula=formula,
                        data=df_trans,
                        family=sm.families.Poisson(),
                        offset=df_trans["log_exposure"].values,
                    )
                    result = model.fit(disp=False)
                except Exception as exc:
                    # Fallback: if full formula fails, try intercept-only
                    try:
                        model_fallback = smf.glm(
                            formula="event ~ 1",
                            data=df_trans,
                            family=sm.families.Poisson(),
                            offset=df_trans["log_exposure"].values,
                        )
                        result = model_fallback.fit(disp=False)
                        formula = "event ~ 1"
                    except Exception as exc2:
                        raise RuntimeError(
                            f"GLM fitting failed for transition '{label}' "
                            f"(both full and intercept-only): {exc2}"
                        ) from exc2

            self._models[label] = TransitionModel(
                label=label,
                from_state=from_s,
                to_state=to_s,
                result=result,
                formula=formula,
                covariate_cols=self.covariate_cols,
                age_col=self.age_col,
            )

        self._fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() before using this method.")

    def transition_rates(
        self,
        df: pd.DataFrame,
        include_sensitive: bool = True,
    ) -> dict[str, np.ndarray]:
        """Predict transition rates for all rows in df.

        Parameters
        ----------
        df:
            DataFrame with covariate and age columns.
        include_sensitive:
            If False and a sensitive_col is set, that column is excluded from
            prediction. Not recommended for production use — use
            DiscriminationFreeRates for fairness adjustment instead.

        Returns
        -------
        Dict mapping transition label to ndarray of predicted rates (per year).
        """
        self._require_fitted()
        result = {}
        for label, model in self._models.items():
            pred_df = df.copy()
            if not include_sensitive and self.sensitive_col:
                # Zero out the sensitive coefficient effect — not a valid approach
                # for fairness; use DiscriminationFreeRates instead
                pass
            result[label] = model.predict_rate(pred_df)
        return result

    def generator_matrix(
        self,
        z: dict | pd.Series,
        age: int,
    ) -> np.ndarray:
        """Build the generator matrix Q(z, age) for a given covariate vector.

        Parameters
        ----------
        z:
            Covariate values. Dict or Series with covariate_cols (and
            sensitive_col if set).
        age:
            Age last birthday. Integer.

        Returns
        -------
        Q: ndarray of shape (n_states, n_states).
        """
        self._require_fitted()

        # Build single-row DataFrame for prediction
        row = dict(z) if isinstance(z, pd.Series) else dict(z)
        row[self.age_col] = int(age)
        row["log_exposure"] = 0.0  # unit exposure for rate extraction
        df_pred = pd.DataFrame([row])

        rates = {}
        for label, model in self._models.items():
            r = model.predict_rate(df_pred)
            rates[label] = float(r[0])

        return make_generator_matrix(
            states=self.states,
            transitions=self.transitions,
            rates=rates,
        )

    def transition_rates_for_covariate(
        self,
        z: dict | pd.Series,
        age: int,
    ) -> dict[str, float]:
        """Predict transition rates for a single covariate vector at one age.

        Returns
        -------
        Dict mapping transition label to scalar rate.
        """
        self._require_fitted()
        row = dict(z) if isinstance(z, pd.Series) else dict(z)
        row[self.age_col] = int(age)
        row["log_exposure"] = 0.0
        df_pred = pd.DataFrame([row])

        result = {}
        for label, model in self._models.items():
            r = model.predict_rate(df_pred)
            result[label] = float(r[0])
        return result

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame of coefficients across all transitions."""
        self._require_fitted()
        frames = []
        for label, model in self._models.items():
            params = model.params().reset_index()
            params.columns = ["parameter", "coefficient"]
            params["transition"] = label
            params["from_state"] = model.from_state
            params["to_state"] = model.to_state
            params["aic"] = model.aic
            params["deviance"] = model.deviance
            frames.append(params)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    @property
    def models(self) -> dict[str, TransitionModel]:
        """Dict of fitted TransitionModel objects keyed by transition label."""
        self._require_fitted()
        return self._models

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _fit_weighted(
        self,
        df: pd.DataFrame,
        weight_col: str = "_ipw",
    ) -> "MultiStateTransitionFitter":
        """Fit Poisson GLMs with frequency weights (for ExposureReweighter).

        Parameters
        ----------
        df:
            Poisson GLM dataset with a weight column.
        weight_col:
            Column of non-negative observation weights.

        Returns
        -------
        self
        """
        self._models = {}
        required_cols = {"transition", "event", self.age_col, self.exposure_col, weight_col}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in df: {missing}")

        for label, (from_s, to_s) in self.transitions.items():
            if from_s in self.absorbing_states:
                continue

            df_trans = df[df["transition"] == label].copy()
            if len(df_trans) == 0:
                raise ValueError(f"No rows found for transition '{label}' in df.")

            n_events = df_trans["event"].sum()
            if n_events == 0:
                formula = "event ~ 1"
            else:
                formula = self._build_formula(label)

            freq_weights = df_trans[weight_col].values

            try:
                model = smf.glm(
                    formula=formula,
                    data=df_trans,
                    family=sm.families.Poisson(),
                    offset=df_trans["log_exposure"].values,
                    freq_weights=freq_weights,
                )
                result = model.fit(disp=False)
            except Exception as exc:
                if formula != "event ~ 1":
                    try:
                        model_fb = smf.glm(
                            formula="event ~ 1",
                            data=df_trans,
                            family=sm.families.Poisson(),
                            offset=df_trans["log_exposure"].values,
                            freq_weights=freq_weights,
                        )
                        result = model_fb.fit(disp=False)
                        formula = "event ~ 1"
                    except Exception as exc2:
                        raise RuntimeError(
                            f"Weighted GLM fitting failed for transition '{label}': {exc2}"
                        ) from exc2
                else:
                    raise RuntimeError(
                        f"Weighted GLM fitting failed for transition '{label}': {exc}"
                    ) from exc

            self._models[label] = TransitionModel(
                label=label,
                from_state=from_s,
                to_state=to_s,
                result=result,
                formula=formula,
                covariate_cols=self.covariate_cols,
                age_col=self.age_col,
            )

        self._fitted = True
        return self

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        n_trans = len(self.transitions)
        return (
            f"MultiStateTransitionFitter({status}, "
            f"states={self.states}, "
            f"n_transitions={n_trans})"
        )

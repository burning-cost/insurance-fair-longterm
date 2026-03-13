"""Motor NCD (No Claims Discount) 3-state model factory.

State space: {active, claimed, lapsed}
Transitions (4):
  ac: active -> claimed    (claim occurs)
  ca: claimed -> active    (renewed post-claim, NCD reset)
  al: active -> lapsed     (did not renew)
  cl: claimed -> lapsed    (lapsed post-claim)

This models the multi-year trajectory of a motor policyholder. The fairness
concern: retention models often use postcode as a predictor of lapse
probability. Postcode correlates with ethnicity. If renewal pricing uses
state-dependent retention-risk-adjusted premiums, this creates indirect
discrimination via the lapse transition rates.

FCA Consumer Duty link:
PS21/5 price-walking ban requires renewal premiums not exceed equivalent new
business price. A fairness-adjusted multi-state model gives the principled
basis for distinguishing legitimate risk-based renewal pricing from
discriminatory pricing.

Usage:
    preset = MotorNCDModel(
        covariate_cols=["postcode_area", "vehicle_age"],
        sensitive_col="ethnicity_proxy",
    )
    fitter = preset.make_fitter()
    calculator = preset.make_calculator(fitter, benefit_amount=1.0)
"""

from __future__ import annotations

from typing import Optional

from ..transitions import MultiStateTransitionFitter
from ..kolmogorov import LongTermPremiumCalculator


STATES = ["active", "claimed", "lapsed"]
ABSORBING_STATES = ["lapsed"]
TRANSITIONS = {
    "ac": ("active", "claimed"),
    "ca": ("claimed", "active"),
    "al": ("active", "lapsed"),
    "cl": ("claimed", "lapsed"),
}


class MotorNCDModel:
    """Factory for motor NCD 3-state multi-state pricing model.

    Parameters
    ----------
    covariate_cols:
        Covariates to include in all transition GLMs.
    age_col:
        Age (or tenure) column.
    exposure_col:
        Exposure column.
    sensitive_col:
        Sensitive attribute column.
    formula_overrides:
        Per-transition formula overrides.
    """

    states = STATES
    transitions = TRANSITIONS
    absorbing_states = ABSORBING_STATES

    # For EPV calculations: benefit = being claimed (cost state), premium = active
    benefit_state = "claimed"
    premium_state = "active"

    def __init__(
        self,
        covariate_cols: Optional[list[str]] = None,
        age_col: str = "age",
        exposure_col: str = "exposure",
        sensitive_col: Optional[str] = None,
        formula_overrides: Optional[dict[str, str]] = None,
    ) -> None:
        self.covariate_cols = covariate_cols or ["vehicle_age", "region"]
        self.age_col = age_col
        self.exposure_col = exposure_col
        self.sensitive_col = sensitive_col
        self.formula_overrides = formula_overrides or {}

    def make_fitter(self) -> MultiStateTransitionFitter:
        """Create MultiStateTransitionFitter for motor NCD model."""
        return MultiStateTransitionFitter(
            states=self.states,
            transitions=self.transitions,
            covariate_cols=self.covariate_cols,
            age_col=self.age_col,
            exposure_col=self.exposure_col,
            sensitive_col=self.sensitive_col,
            absorbing_states=self.absorbing_states,
            formula_overrides=self.formula_overrides,
        )

    def make_calculator(
        self,
        fitter: MultiStateTransitionFitter,
        benefit_amount: float = 1.0,
        discount_rate: float = 0.03,
        max_age: int = 10,
        fairness_adjuster: Optional[object] = None,
    ) -> LongTermPremiumCalculator:
        """Create LongTermPremiumCalculator for motor NCD model.

        Parameters
        ----------
        max_age:
            Maximum projection horizon in years (for motor, tenure-based;
            default 10 years).
        """
        return LongTermPremiumCalculator(
            fitter=fitter,
            benefit_state=self.benefit_state,
            premium_state=self.premium_state,
            benefit_amount=benefit_amount,
            discount_rate=discount_rate,
            max_age=max_age,
            fairness_adjuster=fairness_adjuster,
        )

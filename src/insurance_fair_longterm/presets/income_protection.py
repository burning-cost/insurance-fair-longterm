"""Income Protection 4-state model factory.

State space: {Healthy, Sick, Recovered, Dead}
Transitions (6):
  hs: Healthy -> Sick         (inception rate)
  sr: Sick -> Recovered       (recovery rate)
  sd: Sick -> Dead            (disabled mortality)
  hd: Healthy -> Dead         (healthy mortality)
  rs: Recovered -> Sick       (relapse)
  rd: Recovered -> Dead

This follows the CMI IP framework for UK income protection products.
The 4th state (Recovered) is distinct from Healthy to allow relapse
modelling — critical for long-duration products.

Typical UK IP product structure:
  - 5-year benefit period (some products: to age 65)
  - Deferred period: 1, 4, 8, 13, 26, or 52 weeks
  - Benefit: percentage of pre-disability income
  - Premium: annual, level or age-indexed

FCA Consumer Duty concern:
  Occupation class (used in m=hs inception rate) is a potential proxy for
  ethnicity and socioeconomic status. Use DiscriminationFreeRates to apply
  the Lindholm marginalisation at the inception rate level.

Usage:
    preset = IP4StateModel(
        covariate_cols=["occupation_class", "gender"],
        age_col="age",
        sensitive_col="ethnicity",
    )
    fitter = preset.make_fitter()
    calculator = preset.make_calculator(fitter, benefit_amount=30_000)
"""

from __future__ import annotations

from typing import Optional

from ..transitions import MultiStateTransitionFitter
from ..kolmogorov import LongTermPremiumCalculator


STATES = ["healthy", "sick", "recovered", "dead"]
ABSORBING_STATES = ["dead"]
TRANSITIONS = {
    "hs": ("healthy", "sick"),
    "sr": ("sick", "recovered"),
    "sd": ("sick", "dead"),
    "hd": ("healthy", "dead"),
    "rs": ("recovered", "sick"),
    "rd": ("recovered", "dead"),
}


class IP4StateModel:
    """Factory for UK Income Protection 4-state multi-state model.

    Parameters
    ----------
    covariate_cols:
        Covariate columns to include in all transition models.
    age_col:
        Age column name.
    exposure_col:
        Exposure column name.
    sensitive_col:
        Sensitive attribute column (e.g. 'ethnicity', 'gender'). If provided,
        it is included in all GLM formulas.
    formula_overrides:
        Per-transition formula overrides. E.g., {'hs': 'event ~ age + C(occupation_class)'}.
    """

    states = STATES
    transitions = TRANSITIONS
    absorbing_states = ABSORBING_STATES

    benefit_state = "sick"
    premium_state = "healthy"

    def __init__(
        self,
        covariate_cols: Optional[list[str]] = None,
        age_col: str = "age",
        exposure_col: str = "exposure",
        sensitive_col: Optional[str] = None,
        formula_overrides: Optional[dict[str, str]] = None,
    ) -> None:
        self.covariate_cols = covariate_cols or ["occupation_class"]
        self.age_col = age_col
        self.exposure_col = exposure_col
        self.sensitive_col = sensitive_col
        self.formula_overrides = formula_overrides or {}

    def make_fitter(self) -> MultiStateTransitionFitter:
        """Create a MultiStateTransitionFitter configured for IP 4-state model."""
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
        max_age: int = 65,
        fairness_adjuster: Optional[object] = None,
    ) -> LongTermPremiumCalculator:
        """Create a LongTermPremiumCalculator for this IP model.

        Parameters
        ----------
        fitter:
            Fitted IP4StateModel fitter.
        benefit_amount:
            Annual benefit while sick (e.g. 30_000 for £30k/year).
        discount_rate:
            Annual discount rate.
        max_age:
            Maximum age for benefit projection (65 is standard for IP).
        fairness_adjuster:
            Optional fairness adjuster (e.g. DiscriminationFreeRates).

        Returns
        -------
        LongTermPremiumCalculator configured for this IP model.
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

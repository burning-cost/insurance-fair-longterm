"""Kolmogorov forward equations and long-term premium calculation.

Given fitted transition rates from MultiStateTransitionFitter, this module
computes expected present value (EPV) premiums via the matrix exponential chain:

  P(x*, x*+T) = prod_{t=0}^{T-1} expm(Q(z, x*+t))

The fair premium is EPV(benefits) / EPV(premiums) under actuarial equivalence.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy.linalg import expm

from .transitions import MultiStateTransitionFitter


class LongTermPremiumCalculator:
    """Compute fair long-term premiums using Kolmogorov forward equations.

    Chains matrix exponentials across ages to get multi-year transition
    probability matrices, then computes expected present values of benefit
    and premium cash flows.

    The premium calculation follows Section 2.2 of arXiv:2602.04791:

        EPV_benefit = sum_{t=0}^{max_age-issue_age} v^t * P[issue_state, benefit_state](t)
        EPV_premium = sum_{t=0}^{max_age-issue_age} v^t * P[issue_state, premium_state](t)
        fair_premium = EPV_benefit * benefit_amount / EPV_premium

    where P[i,j](t) is the (i,j) entry of the t-year transition matrix from
    the issue age.

    Parameters
    ----------
    fitter:
        Fitted MultiStateTransitionFitter.
    benefit_state:
        State in which benefits are paid (e.g. 'disabled').
    premium_state:
        State in which premiums are received (e.g. 'healthy').
    benefit_amount:
        Annual benefit payment while in benefit_state (default 1.0).
    discount_rate:
        Annual discount rate r. Discount factor v = 1/(1+r) (default 0.03).
    max_age:
        Maximum age for projection (default 110).
    fairness_adjuster:
        Optional fairness adjustment object. If provided, adjusted transition
        rates are used instead of raw fitted rates. Must implement
        adjusted_generator_matrix(z, age) -> ndarray.
    """

    def __init__(
        self,
        fitter: MultiStateTransitionFitter,
        benefit_state: str,
        premium_state: str,
        benefit_amount: float = 1.0,
        discount_rate: float = 0.03,
        max_age: int = 110,
        fairness_adjuster: Optional[object] = None,
    ) -> None:
        self.fitter = fitter
        self.benefit_state = benefit_state
        self.premium_state = premium_state
        self.benefit_amount = benefit_amount
        self.discount_rate = discount_rate
        self.max_age = max_age
        self.fairness_adjuster = fairness_adjuster

        # Validate states
        if benefit_state not in fitter.states:
            raise ValueError(
                f"benefit_state '{benefit_state}' not in fitter.states {fitter.states}"
            )
        if premium_state not in fitter.states:
            raise ValueError(
                f"premium_state '{premium_state}' not in fitter.states {fitter.states}"
            )

        self._state_idx = {s: i for i, s in enumerate(fitter.states)}

    def _get_generator(self, z: dict | pd.Series, age: int) -> np.ndarray:
        """Get generator matrix Q(z, age), using fairness adjuster if set."""
        if self.fairness_adjuster is not None:
            return self.fairness_adjuster.adjusted_generator_matrix(z, age)
        return self.fitter.generator_matrix(z, age)

    def one_year_matrix(
        self,
        z: dict | pd.Series,
        age: int,
    ) -> np.ndarray:
        """Compute the one-year transition probability matrix at age.

        P(age, age+1) = expm(Q(z, age))

        Parameters
        ----------
        z:
            Covariate vector.
        age:
            Age last birthday.

        Returns
        -------
        ndarray of shape (n_states, n_states).
        """
        Q = self._get_generator(z, age)
        return expm(Q)

    def transition_matrix(
        self,
        z: dict | pd.Series,
        issue_age: int,
        horizon: Optional[int] = None,
    ) -> np.ndarray:
        """Compute the multi-year transition probability matrix.

        P(issue_age, issue_age + horizon) = prod_{t=0}^{horizon-1} expm(Q(z, issue_age+t))

        Parameters
        ----------
        z:
            Covariate vector.
        issue_age:
            Age at policy issue.
        horizon:
            Number of years to project. Defaults to max_age - issue_age.

        Returns
        -------
        ndarray of shape (n_states, n_states).
        """
        if horizon is None:
            horizon = self.max_age - issue_age

        n = len(self.fitter.states)
        P = np.eye(n)

        for t in range(horizon):
            age = issue_age + t
            if age >= self.max_age:
                break
            Q = self._get_generator(z, age)
            P = P @ expm(Q)

        return P

    def epv_benefits(
        self,
        z: dict | pd.Series,
        issue_age: int,
    ) -> float:
        """Compute expected present value of benefit stream.

        EPV_benefit = sum_{t=0}^{max_age-issue_age} v^t * P[issue_state, benefit_state](t)
                      * benefit_amount

        The issue state is taken as premium_state (the active/healthy state).

        Parameters
        ----------
        z:
            Covariate vector.
        issue_age:
            Age at policy inception.

        Returns
        -------
        EPV of benefits.
        """
        v = 1.0 / (1.0 + self.discount_rate)
        horizon = self.max_age - issue_age
        n = len(self.fitter.states)

        issue_idx = self._state_idx[self.premium_state]
        benefit_idx = self._state_idx[self.benefit_state]

        P_t = np.eye(n)
        epv = 0.0

        for t in range(horizon):
            age = issue_age + t
            if t == 0:
                prob = P_t[issue_idx, benefit_idx]
            else:
                prob = P_t[issue_idx, benefit_idx]

            epv += (v ** t) * prob * self.benefit_amount

            # Update P_t for next step
            Q = self._get_generator(z, age)
            P_t = P_t @ expm(Q)

        return epv

    def epv_premiums(
        self,
        z: dict | pd.Series,
        issue_age: int,
    ) -> float:
        """Compute expected present value of premium stream.

        EPV_premium = sum_{t=0}^{max_age-issue_age} v^t * P[issue_state, premium_state](t)

        Parameters
        ----------
        z:
            Covariate vector.
        issue_age:
            Age at policy inception.

        Returns
        -------
        EPV of unit premium (premium_amount=1).
        """
        v = 1.0 / (1.0 + self.discount_rate)
        horizon = self.max_age - issue_age
        n = len(self.fitter.states)

        issue_idx = self._state_idx[self.premium_state]
        premium_idx = self._state_idx[self.premium_state]

        P_t = np.eye(n)
        epv = 0.0

        for t in range(horizon):
            age = issue_age + t
            prob = P_t[issue_idx, premium_idx]
            epv += (v ** t) * prob

            Q = self._get_generator(z, age)
            P_t = P_t @ expm(Q)

        return epv

    def fair_premium(
        self,
        z: dict | pd.Series,
        issue_age: int,
    ) -> float:
        """Compute the actuarially fair annual premium.

        fair_premium = EPV_benefit / EPV_premium

        The premium is set so that EPV(premiums) = EPV(benefits) under
        actuarial equivalence.

        Parameters
        ----------
        z:
            Covariate vector.
        issue_age:
            Age at policy inception.

        Returns
        -------
        Annual premium per unit of benefit_amount.
        """
        epv_b = self.epv_benefits(z, issue_age)
        epv_p = self.epv_premiums(z, issue_age)

        if epv_p < 1e-12:
            raise ValueError(
                f"EPV of premiums is effectively zero for issue_age={issue_age}. "
                "This suggests the individual is never in the premium-paying state."
            )

        return epv_b / epv_p

    def premium_by_age(
        self,
        df: pd.DataFrame,
        issue_age: int,
        id_col: Optional[str] = None,
        use_fairness_adjuster: bool = True,
    ) -> pd.Series:
        """Compute fair premiums for a cohort at a given issue age.

        Parameters
        ----------
        df:
            DataFrame of covariate vectors (one row per individual).
        issue_age:
            Issue age for all individuals in df.
        id_col:
            Column to use as index in the result. If None, uses integer index.
        use_fairness_adjuster:
            If True and fairness_adjuster is set, use adjusted rates.

        Returns
        -------
        Series of fair premiums, indexed by id_col or integer index.
        """
        premiums = []
        for _, row in df.iterrows():
            try:
                p = self.fair_premium(row.to_dict(), issue_age)
            except ValueError:
                p = np.nan
            premiums.append(p)

        result = pd.Series(premiums, name="fair_premium")
        if id_col and id_col in df.columns:
            result.index = df[id_col].values
        return result

    def state_occupancy(
        self,
        z: dict | pd.Series,
        issue_age: int,
    ) -> pd.DataFrame:
        """Return state occupancy probabilities over the projection horizon.

        Parameters
        ----------
        z:
            Covariate vector.
        issue_age:
            Age at policy inception.

        Returns
        -------
        DataFrame with columns: age, and one column per state with occupancy
        probability from the issue state (premium_state).
        """
        horizon = self.max_age - issue_age
        n = len(self.fitter.states)
        issue_idx = self._state_idx[self.premium_state]

        P_t = np.eye(n)
        rows = []

        for t in range(horizon + 1):
            age = issue_age + t
            row_data = {"age": age, "years_from_issue": t}
            for state_name, idx in self._state_idx.items():
                row_data[f"p_{state_name}"] = P_t[issue_idx, idx]
            rows.append(row_data)

            if t < horizon:
                Q = self._get_generator(z, age)
                P_t = P_t @ expm(Q)

        return pd.DataFrame(rows)

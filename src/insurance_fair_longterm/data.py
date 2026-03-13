"""Panel data restructuring for multi-state Poisson GLM estimation.

Converts raw policyholder panel data (state observed at each review date) into
the per-transition Poisson dataset needed for GLM fitting.

The key step is splitting each observation interval at age-last-birthday
boundaries so that age is constant within each row. This is Appendix A of
arXiv:2602.04791.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .utils import split_exposure_at_birthdays, validate_transition_dict


def restructure_panel_data(
    df: pd.DataFrame,
    *,
    id_col: str,
    start_age_col: str,
    end_age_col: str,
    start_state_col: str,
    end_state_col: str,
    covariate_cols: list[str],
    states: list[str],
    transitions: dict[str, tuple[str, str]],
    absorbing_states: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Convert panel observation intervals into per-transition Poisson rows.

    Each input row represents one observation interval for one individual:
    from start_state at start_age to end_state at end_age. This function
    splits that interval at each integer age boundary and creates one output
    row per (individual, transition_type, integer_age) combination.

    The output DataFrame has columns:
      - id_col: individual identifier
      - 'transition': transition label (e.g. 'hd', 'dh', ...)
      - 'from_state', 'to_state': state labels for this transition
      - 'age': age last birthday
      - 'exposure': fractional years of exposure at this age
      - 'log_exposure': log(exposure), used as GLM offset
      - 'event': 1 if this transition occurred at this age, 0 otherwise
      - all columns from covariate_cols

    An individual contributes a row for each transition they are AT RISK of
    in each age interval. They are at risk of transition (i -> j) if their
    current state is i. The event column is 1 only for the transition that
    actually occurred (if any); all others are 0 even in the final age interval.

    Parameters
    ----------
    df:
        Panel data. One row = one observation interval.
    id_col:
        Column identifying the individual.
    start_age_col:
        Exact age at start of observation interval.
    end_age_col:
        Exact age at end of observation interval (time of transition or censoring).
    start_state_col:
        State at start of interval.
    end_state_col:
        State at end of interval. Same as start_state_col if censored/no transition.
    covariate_cols:
        List of columns to carry through to the output (time-stable covariates).
    states:
        Full state space.
    transitions:
        Dict mapping label to (from_state, to_state).
    absorbing_states:
        States from which no transitions occur. Optional — derived from
        transitions if not given.

    Returns
    -------
    DataFrame in Poisson GLM format, sorted by id_col, transition, age.
    """
    validate_transition_dict(transitions, states)

    if absorbing_states is None:
        # Infer absorbing states: states that never appear as from_state
        from_states = {fs for fs, _ in transitions.values()}
        absorbing_states = [s for s in states if s not in from_states]

    absorbing_set = set(absorbing_states)

    # Build lookup: from_state -> list of transition labels
    from_state_transitions: dict[str, list[str]] = {s: [] for s in states}
    for label, (from_s, _) in transitions.items():
        from_state_transitions[from_s].append(label)

    rows: list[dict] = []

    for _, obs in df.iterrows():
        individual_id = obs[id_col]
        start_age = float(obs[start_age_col])
        end_age = float(obs[end_age_col])
        start_state = obs[start_state_col]
        end_state = obs[end_state_col]
        covariates = {c: obs[c] for c in covariate_cols}

        # Determine which transition occurred (if any)
        occurred_label: Optional[str] = None
        if end_state != start_state:
            for label, (from_s, to_s) in transitions.items():
                if from_s == start_state and to_s == end_state:
                    occurred_label = label
                    break

        # Skip if starting from an absorbing state
        if start_state in absorbing_set:
            continue

        # Get list of transitions this individual is at risk of
        at_risk_labels = from_state_transitions.get(start_state, [])
        if not at_risk_labels:
            continue

        # Split the interval at age-last-birthday boundaries
        age_exposure_pairs = split_exposure_at_birthdays(start_age, end_age)
        n_segments = len(age_exposure_pairs)

        for seg_idx, (age_alb, exposure) in enumerate(age_exposure_pairs):
            is_last_segment = seg_idx == n_segments - 1
            log_exp = np.log(exposure) if exposure > 0 else -np.inf

            for label in at_risk_labels:
                # Event = 1 only if this is the last segment AND this transition occurred
                event = int(
                    is_last_segment
                    and occurred_label is not None
                    and occurred_label == label
                )

                row = {
                    id_col: individual_id,
                    "transition": label,
                    "from_state": transitions[label][0],
                    "to_state": transitions[label][1],
                    "age": age_alb,
                    "exposure": exposure,
                    "log_exposure": log_exp,
                    "event": event,
                }
                row.update(covariates)
                rows.append(row)

    result = pd.DataFrame(rows)
    if len(result) == 0:
        # Return empty DataFrame with correct columns
        cols = (
            [id_col, "transition", "from_state", "to_state", "age",
             "exposure", "log_exposure", "event"]
            + covariate_cols
        )
        return pd.DataFrame(columns=cols)

    return result.sort_values([id_col, "transition", "age"]).reset_index(drop=True)


class PanelDataBuilder:
    """Helper to build and validate panel data for multi-state Poisson estimation.

    Wraps restructure_panel_data with additional validation and summary
    statistics. Intended for interactive use in pricing team workflows.

    Parameters
    ----------
    states:
        Full state space.
    transitions:
        Dict mapping label to (from_state, to_state).
    absorbing_states:
        States that cannot be exited.
    """

    def __init__(
        self,
        states: list[str],
        transitions: dict[str, tuple[str, str]],
        absorbing_states: Optional[list[str]] = None,
    ) -> None:
        validate_transition_dict(transitions, states)
        self.states = states
        self.transitions = transitions
        self.absorbing_states = absorbing_states

    def build(
        self,
        df: pd.DataFrame,
        *,
        id_col: str = "person_id",
        start_age_col: str = "start_age",
        end_age_col: str = "end_age",
        start_state_col: str = "start_state",
        end_state_col: str = "end_state",
        covariate_cols: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Build the Poisson GLM dataset from panel data.

        Parameters
        ----------
        df:
            Raw panel data. Each row is one observation interval.
        id_col, start_age_col, end_age_col, start_state_col, end_state_col:
            Column names in df.
        covariate_cols:
            Columns to carry through as covariates. If None, no covariates
            beyond those specified by id/age/state columns.

        Returns
        -------
        Poisson GLM dataset ready for MultiStateTransitionFitter.
        """
        covariate_cols = covariate_cols or []
        return restructure_panel_data(
            df,
            id_col=id_col,
            start_age_col=start_age_col,
            end_age_col=end_age_col,
            start_state_col=start_state_col,
            end_state_col=end_state_col,
            covariate_cols=covariate_cols,
            states=self.states,
            transitions=self.transitions,
            absorbing_states=self.absorbing_states,
        )

    def summary(self, df_poisson: pd.DataFrame) -> pd.DataFrame:
        """Summarise events and exposure by transition type.

        Parameters
        ----------
        df_poisson:
            Output of build().

        Returns
        -------
        DataFrame with columns: transition, n_rows, n_events, total_exposure,
        event_rate (events per person-year).
        """
        rows = []
        for label, group in df_poisson.groupby("transition"):
            n_events = group["event"].sum()
            total_exp = group["exposure"].sum()
            rows.append({
                "transition": label,
                "from_state": self.transitions[label][0],
                "to_state": self.transitions[label][1],
                "n_rows": len(group),
                "n_events": int(n_events),
                "total_exposure": round(total_exp, 2),
                "event_rate": round(n_events / total_exp, 6) if total_exp > 0 else np.nan,
            })
        return pd.DataFrame(rows)

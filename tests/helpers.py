"""Shared test helpers: synthetic data generators.

These are module-level functions (not pytest fixtures) so they can be
imported directly by test modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_panel_data(
    n_individuals: int = 200,
    n_years: int = 5,
    seed: int = 42,
    with_sensitive: bool = True,
) -> pd.DataFrame:
    """Generate synthetic panel data for a 3-state model.

    Returns DataFrame with one row per (individual, year) observation:
    person_id, start_age, end_age, start_state, end_state,
    occupation_class, and optionally ethnicity.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n_individuals):
        base_age = rng.integers(45, 65)
        occ = rng.integers(1, 4)
        eth = rng.choice(["white", "non_white"], p=[0.8, 0.2]) if with_sensitive else "white"
        state = "healthy"

        for yr in range(n_years):
            start_age = float(base_age + yr) + rng.uniform(0, 0.1)
            end_age = start_age + 1.0 - rng.uniform(0, 0.05)

            if state == "healthy":
                p_dis = 0.04 + 0.002 * occ
                p_die = 0.008
                u = rng.random()
                if u < p_dis:
                    end_state = "disabled"
                elif u < p_dis + p_die:
                    end_state = "dead"
                else:
                    end_state = "healthy"
            elif state == "disabled":
                p_rec = 0.15
                p_die = 0.05
                u = rng.random()
                if u < p_rec:
                    end_state = "healthy"
                elif u < p_rec + p_die:
                    end_state = "dead"
                else:
                    end_state = "disabled"
            else:  # dead
                break

            row = {
                "person_id": i,
                "start_age": round(start_age, 3),
                "end_age": round(end_age, 3),
                "start_state": state,
                "end_state": end_state,
                "occupation_class": occ,
            }
            if with_sensitive:
                row["ethnicity"] = eth

            rows.append(row)
            state = end_state

            if state == "dead":
                break

    return pd.DataFrame(rows)

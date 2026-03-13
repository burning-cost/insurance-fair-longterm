"""Tests for data module: panel data restructuring."""

import numpy as np
import pandas as pd
import pytest

from insurance_fair_longterm.data import restructure_panel_data, PanelDataBuilder


STATES = ["healthy", "disabled", "dead"]
TRANSITIONS = {
    "hd": ("healthy", "disabled"),
    "dh": ("disabled", "healthy"),
    "hx": ("healthy", "dead"),
    "dx": ("disabled", "dead"),
}


def make_simple_panel(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestRestructurePanelData:
    def test_single_interval_no_event(self):
        """Censored interval: no transition, one age segment."""
        df = make_simple_panel([{
            "pid": 1,
            "start_age": 50.0,
            "end_age": 51.0,
            "start_state": "healthy",
            "end_state": "healthy",
            "occ": 2,
        }])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        # Healthy individual at risk of hd and hx only
        assert set(result["transition"].unique()) == {"hd", "hx"}
        assert result["event"].sum() == 0
        assert all(result["exposure"] > 0)

    def test_single_interval_with_event(self):
        """Transition H->D occurs at end of interval."""
        df = make_simple_panel([{
            "pid": 1,
            "start_age": 70.5,
            "end_age": 71.9,
            "start_state": "healthy",
            "end_state": "disabled",
            "occ": 1,
        }])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        # 2 age segments (70, 71) x 2 transitions (hd, hx) = 4 rows
        assert len(result) == 4
        # Only 1 event: hd at age 71
        assert result["event"].sum() == 1
        event_row = result[result["event"] == 1]
        assert event_row["transition"].iloc[0] == "hd"
        assert event_row["age"].iloc[0] == 71

    def test_exposure_sums(self):
        """Total exposure per transition should equal interval length."""
        df = make_simple_panel([{
            "pid": 1,
            "start_age": 60.0,
            "end_age": 63.0,
            "start_state": "healthy",
            "end_state": "healthy",
            "occ": 1,
        }])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        for trans in ["hd", "hx"]:
            trans_rows = result[result["transition"] == trans]
            total_exp = trans_rows["exposure"].sum()
            assert abs(total_exp - 3.0) < 1e-10

    def test_absorbing_state_not_at_risk(self):
        """Observations starting from absorbing state generate no rows."""
        df = make_simple_panel([{
            "pid": 1,
            "start_age": 75.0,
            "end_age": 76.0,
            "start_state": "dead",
            "end_state": "dead",
            "occ": 1,
        }])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        assert len(result) == 0

    def test_log_exposure_column(self):
        """log_exposure should be log(exposure)."""
        df = make_simple_panel([{
            "pid": 1,
            "start_age": 50.0,
            "end_age": 51.0,
            "start_state": "healthy",
            "end_state": "healthy",
            "occ": 1,
        }])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        for _, row in result.iterrows():
            assert abs(row["log_exposure"] - np.log(row["exposure"])) < 1e-10

    def test_covariates_preserved(self):
        """Covariate values should be carried through correctly."""
        df = make_simple_panel([{
            "pid": 1,
            "start_age": 50.0,
            "end_age": 51.0,
            "start_state": "healthy",
            "end_state": "healthy",
            "occ": 3,
        }])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        assert all(result["occ"] == 3)

    def test_multiple_individuals(self):
        """Multiple individuals generate independent rows."""
        df = make_simple_panel([
            {"pid": i, "start_age": 50.0, "end_age": 51.0,
             "start_state": "healthy", "end_state": "healthy", "occ": i}
            for i in range(5)
        ])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        # 5 individuals x 2 transitions x 1 age = 10 rows
        assert len(result) == 10

    def test_from_state_in_from_to_col(self):
        """from_state and to_state columns are set correctly."""
        df = make_simple_panel([{
            "pid": 1,
            "start_age": 50.0,
            "end_age": 51.0,
            "start_state": "disabled",
            "end_state": "disabled",
            "occ": 1,
        }])
        result = restructure_panel_data(
            df,
            id_col="pid",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occ"],
            states=STATES,
            transitions=TRANSITIONS,
        )
        # Disabled individual: at risk of dh and dx
        assert set(result["transition"].unique()) == {"dh", "dx"}
        for _, row in result.iterrows():
            assert row["from_state"] == "disabled"

    def test_invalid_transition(self):
        """Unknown states in transitions should raise ValueError."""
        with pytest.raises(ValueError):
            restructure_panel_data(
                pd.DataFrame([]),
                id_col="pid",
                start_age_col="start_age",
                end_age_col="end_age",
                start_state_col="start_state",
                end_state_col="end_state",
                covariate_cols=[],
                states=STATES,
                transitions={"bad": ("unknown", "dead")},
            )


class TestPanelDataBuilder:
    def test_build_returns_dataframe(self, raw_panel_data, three_state_config):
        builder = PanelDataBuilder(
            states=three_state_config["states"],
            transitions=three_state_config["transitions"],
            absorbing_states=three_state_config["absorbing_states"],
        )
        result = builder.build(
            raw_panel_data,
            id_col="person_id",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occupation_class", "ethnicity"],
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "event" in result.columns
        assert "exposure" in result.columns
        assert "transition" in result.columns

    def test_summary(self, raw_panel_data, three_state_config):
        builder = PanelDataBuilder(
            states=three_state_config["states"],
            transitions=three_state_config["transitions"],
            absorbing_states=three_state_config["absorbing_states"],
        )
        df_p = builder.build(
            raw_panel_data,
            id_col="person_id",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occupation_class"],
        )
        summary = builder.summary(df_p)
        assert len(summary) == len(three_state_config["transitions"])
        assert "n_events" in summary.columns
        assert "event_rate" in summary.columns
        assert all(summary["event_rate"] >= 0)

    def test_build_with_no_covariates(self, raw_panel_data, three_state_config):
        builder = PanelDataBuilder(
            states=three_state_config["states"],
            transitions=three_state_config["transitions"],
        )
        result = builder.build(
            raw_panel_data,
            id_col="person_id",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

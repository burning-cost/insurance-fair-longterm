"""Tests for utils module."""

import numpy as np
import pandas as pd
import pytest

from insurance_fair_longterm.utils import (
    age_last_birthday,
    split_exposure_at_birthdays,
    make_generator_matrix,
    absorbing_state_mask,
    validate_transition_dict,
    coerce_covariate_frame,
    demographic_parity_gap,
)


class TestAgeLastBirthday:
    def test_integer_age(self):
        assert age_last_birthday(45.0) == 45

    def test_fractional_age(self):
        assert age_last_birthday(45.7) == 45

    def test_near_birthday(self):
        assert age_last_birthday(44.999) == 44

    def test_young_age(self):
        assert age_last_birthday(0.5) == 0


class TestSplitExposureAtBirthdays:
    def test_simple_split(self):
        """Example from arXiv:2602.04791 Appendix A."""
        result = split_exposure_at_birthdays(70.5, 71.9)
        assert len(result) == 2
        ages = [r[0] for r in result]
        exposures = [r[1] for r in result]
        assert ages == [70, 71]
        assert abs(exposures[0] - 0.5) < 1e-10
        assert abs(exposures[1] - 0.9) < 1e-10

    def test_within_single_year(self):
        result = split_exposure_at_birthdays(45.2, 45.8)
        assert len(result) == 1
        assert result[0][0] == 45
        assert abs(result[0][1] - 0.6) < 1e-10

    def test_exact_integer_boundaries(self):
        result = split_exposure_at_birthdays(45.0, 47.0)
        assert len(result) == 2
        assert result[0] == (45, 1.0)
        assert result[1] == (46, 1.0)

    def test_three_year_span(self):
        # 44.5 to 47.3 spans 4 integer age segments: 44, 45, 46, 47
        result = split_exposure_at_birthdays(44.5, 47.3)
        assert len(result) == 4
        assert result[0][0] == 44
        assert result[1][0] == 45
        assert result[2][0] == 46
        assert result[3][0] == 47
        total_exp = sum(r[1] for r in result)
        assert abs(total_exp - 2.8) < 1e-10

    def test_empty_interval(self):
        result = split_exposure_at_birthdays(45.0, 44.9)
        assert result == []

    def test_zero_length(self):
        result = split_exposure_at_birthdays(45.5, 45.5)
        assert result == []

    def test_exposure_sums_correctly(self):
        start, end = 60.3, 63.7
        result = split_exposure_at_birthdays(start, end)
        total = sum(r[1] for r in result)
        assert abs(total - (end - start)) < 1e-10


class TestMakeGeneratorMatrix:
    def test_two_state(self):
        states = ["healthy", "dead"]
        transitions = {"hx": ("healthy", "dead")}
        rates = {"hx": 0.05}
        Q = make_generator_matrix(states, transitions, rates)
        assert Q.shape == (2, 2)
        assert abs(Q[0, 1] - 0.05) < 1e-12
        assert abs(Q[0, 0] - (-0.05)) < 1e-12
        assert abs(Q[1, 0]) < 1e-12  # dead has no outgoing

    def test_rows_sum_to_zero(self):
        states = ["h", "d", "x"]
        transitions = {"hd": ("h", "d"), "hx": ("h", "x"), "dx": ("d", "x")}
        rates = {"hd": 0.03, "hx": 0.01, "dx": 0.02}
        Q = make_generator_matrix(states, transitions, rates)
        row_sums = Q.sum(axis=1)
        np.testing.assert_allclose(row_sums, 0.0, atol=1e-12)

    def test_zero_rates(self):
        states = ["a", "b"]
        transitions = {"ab": ("a", "b")}
        rates = {"ab": 0.0}
        Q = make_generator_matrix(states, transitions, rates)
        np.testing.assert_allclose(Q, 0.0)


class TestAbsorbingStateMask:
    def test_basic(self):
        states = ["h", "d", "x"]
        mask = absorbing_state_mask(states, ["x"])
        assert list(mask) == [False, False, True]

    def test_no_absorbing(self):
        states = ["a", "b", "c"]
        mask = absorbing_state_mask(states, [])
        assert not any(mask)


class TestValidateTransitionDict:
    def test_valid(self):
        # Should not raise
        validate_transition_dict({"hd": ("h", "d")}, ["h", "d"])

    def test_unknown_from_state(self):
        with pytest.raises(ValueError, match="from_state"):
            validate_transition_dict({"hd": ("unknown", "d")}, ["h", "d"])

    def test_unknown_to_state(self):
        with pytest.raises(ValueError, match="to_state"):
            validate_transition_dict({"hd": ("h", "unknown")}, ["h", "d"])

    def test_self_transition(self):
        with pytest.raises(ValueError, match="self-transition"):
            validate_transition_dict({"hh": ("h", "h")}, ["h", "d"])


class TestCoerceCovariatFrame:
    def test_dict_input(self):
        df = coerce_covariate_frame({"age": 45, "occ": 2})
        assert len(df) == 1
        assert df["age"].iloc[0] == 45

    def test_dict_broadcast(self):
        df = coerce_covariate_frame({"age": 45, "occ": 2}, n_rows=3)
        assert len(df) == 3

    def test_series_input(self):
        s = pd.Series({"age": 50, "occ": 1})
        df = coerce_covariate_frame(s)
        assert len(df) == 1

    def test_dataframe_input(self):
        input_df = pd.DataFrame({"age": [45, 50], "occ": [1, 2]})
        df = coerce_covariate_frame(input_df, n_rows=2)
        assert len(df) == 2

    def test_invalid_type(self):
        with pytest.raises(TypeError):
            coerce_covariate_frame([1, 2, 3])


class TestDemographicParityGap:
    def test_zero_gap_same_group(self):
        premiums = pd.Series([1.0, 1.0, 1.0, 1.0])
        groups = pd.Series(["A", "A", "A", "A"])
        with pytest.raises(ValueError, match="Reference group"):
            demographic_parity_gap(premiums, groups, "B")

    def test_nonzero_gap(self):
        # Need variance in reference group for SPG to be defined
        premiums = pd.Series([1.0, 1.2, 2.0, 2.1])
        groups = pd.Series(["A", "A", "B", "B"])
        spg = demographic_parity_gap(premiums, groups, "A")
        assert "B" in spg.index
        assert spg["B"] > 0  # B has higher mean than A

    def test_zero_variance_raises(self):
        # Reference group with no variance should raise
        premiums = pd.Series([1.0, 1.0, 2.0, 2.0])
        groups = pd.Series(["A", "A", "B", "B"])
        with pytest.raises(ValueError, match="zero variance"):
            demographic_parity_gap(premiums, groups, "A")

    def test_known_gap(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(1.0, 0.5, 100)
        alt = rng.normal(1.5, 0.5, 100)
        premiums = pd.Series(np.concatenate([ref, alt]))
        groups = pd.Series(["ref"] * 100 + ["alt"] * 100)
        spg = demographic_parity_gap(premiums, groups, "ref")
        # SPG for alt should be positive (higher mean)
        assert spg["alt"] > 0
        assert abs(spg["ref"]) < 0.01  # ref vs ref = 0

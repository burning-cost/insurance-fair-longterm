"""Integration tests: full pipeline from raw data to audit report."""

import numpy as np
import pandas as pd
import pytest

from insurance_fair_longterm import (
    MultiStateTransitionFitter,
    LongTermPremiumCalculator,
    DiscriminationFreeRates,
    FairnessAuditReport,
    TransitionDiagnostics,
)
from insurance_fair_longterm.data import PanelDataBuilder
from helpers import make_panel_data


class TestFullPipeline:
    def test_end_to_end_three_state(self, three_state_config):
        """Full pipeline: panel data -> Poisson GLM -> premiums -> audit."""
        df_raw = make_panel_data(n_individuals=400, n_years=8, seed=7)
        config = three_state_config

        # Step 1: Build Poisson dataset
        builder = PanelDataBuilder(
            states=config["states"],
            transitions=config["transitions"],
            absorbing_states=config["absorbing_states"],
        )
        df_p = builder.build(
            df_raw,
            id_col="person_id",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occupation_class", "ethnicity"],
        )
        assert len(df_p) > 0

        # Step 2: Fit fitter
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
            covariate_cols=["occupation_class", "ethnicity"],
            sensitive_col="ethnicity",
        )
        fitter.fit(df_p)
        assert fitter.is_fitted

        # Step 3: Compute raw premiums
        calc = LongTermPremiumCalculator(
            fitter=fitter,
            benefit_state="disabled",
            premium_state="healthy",
            discount_rate=0.03,
            max_age=80,
        )
        z = {"occupation_class": 2, "ethnicity": "white"}
        p_raw = calc.fair_premium(z, issue_age=50)
        assert p_raw > 0

        # Step 4: Apply fairness adjustment
        adj = DiscriminationFreeRates(fitter, "ethnicity")
        adj.fit(df_p)

        adj_calc = LongTermPremiumCalculator(
            fitter=fitter,
            benefit_state="disabled",
            premium_state="healthy",
            discount_rate=0.03,
            max_age=80,
            fairness_adjuster=adj,
        )
        p_adj = adj_calc.fair_premium(z, issue_age=50)
        assert p_adj > 0

        # Step 5: Run diagnostics
        diag = TransitionDiagnostics(fitter)
        conv = diag.convergence_summary()
        assert len(conv) == 4

        # Step 6: Generate audit report
        report = FairnessAuditReport(
            fitter=fitter,
            calculator=calc,
            sensitive_col="ethnicity",
            reference_group="white",
            fairness_adjuster=adj,
            issue_ages=[50],
        )
        report.generate(df_p)
        d = report.to_dict()
        assert d["fairness_method"] == "DiscriminationFreeRates"

    def test_builder_summary_then_fit(self, three_state_config):
        """PanelDataBuilder.summary() gives expected shape."""
        df_raw = make_panel_data(n_individuals=300, n_years=6, seed=3)
        config = three_state_config
        builder = PanelDataBuilder(
            states=config["states"],
            transitions=config["transitions"],
        )
        df_p = builder.build(
            df_raw,
            id_col="person_id",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occupation_class"],
        )
        summary = builder.summary(df_p)
        assert len(summary) == len(config["transitions"])
        # Total exposure should be approximately n_individuals * n_years
        total_exposure = summary["total_exposure"].sum()
        # Each individual contributes ~n_years per transition they are at risk of
        # This is a loose check
        assert total_exposure > 0

    def test_premium_gap_reduction(self, three_state_config):
        """After DF adjustment, premium gap between groups should narrow."""
        df_raw = make_panel_data(n_individuals=500, n_years=8, seed=99)
        config = three_state_config

        builder = PanelDataBuilder(
            states=config["states"],
            transitions=config["transitions"],
        )
        df_p = builder.build(
            df_raw,
            id_col="person_id",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occupation_class", "ethnicity"],
        )

        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
            covariate_cols=["occupation_class", "ethnicity"],
            sensitive_col="ethnicity",
        )
        fitter.fit(df_p)

        adj = DiscriminationFreeRates(fitter, "ethnicity")
        adj.fit(df_p)

        calc_raw = LongTermPremiumCalculator(
            fitter=fitter,
            benefit_state="disabled",
            premium_state="healthy",
            max_age=75,
        )
        calc_adj = LongTermPremiumCalculator(
            fitter=fitter,
            benefit_state="disabled",
            premium_state="healthy",
            max_age=75,
            fairness_adjuster=adj,
        )

        # Compute premiums for both groups
        z_white = {"occupation_class": 2, "ethnicity": "white"}
        z_nw = {"occupation_class": 2, "ethnicity": "non_white"}

        p_raw_white = calc_raw.fair_premium(z_white, 50)
        p_raw_nw = calc_raw.fair_premium(z_nw, 50)
        p_adj_white = calc_adj.fair_premium(z_white, 50)
        p_adj_nw = calc_adj.fair_premium(z_nw, 50)

        raw_gap = abs(p_raw_white - p_raw_nw)
        adj_gap = abs(p_adj_white - p_adj_nw)

        # Adjusted gap should be smaller
        assert adj_gap <= raw_gap + 1e-6  # allow tiny numerical noise

    def test_state_occupancy_consistency(self, fitted_fitter, calculator):
        """State occupancy from calculator should be consistent with EPV."""
        z = {"occupation_class": 2, "ethnicity": "white"}
        issue_age = 50

        occ = calculator.state_occupancy(z, issue_age)
        epv_b = calculator.epv_benefits(z, issue_age)

        # EPV of benefits should be related to discounted sum of disabled probability
        # Compute it manually from occupancy table
        v = 1 / (1 + calculator.discount_rate)
        manual_epv = 0.0
        for _, row in occ.iterrows():
            t = row["years_from_issue"]
            manual_epv += (v ** t) * row["p_disabled"] * calculator.benefit_amount

        # Should be close (not exact due to discrete approximation)
        assert abs(manual_epv - epv_b) < 0.05

    def test_no_sensitive_col_still_works(self, three_state_config):
        """Fitter without sensitive_col should work fine."""
        df_raw = make_panel_data(n_individuals=300, n_years=6, seed=5, with_sensitive=False)
        config = three_state_config

        builder = PanelDataBuilder(
            states=config["states"],
            transitions=config["transitions"],
        )
        df_p = builder.build(
            df_raw,
            id_col="person_id",
            start_age_col="start_age",
            end_age_col="end_age",
            start_state_col="start_state",
            end_state_col="end_state",
            covariate_cols=["occupation_class"],
        )

        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
            covariate_cols=["occupation_class"],
        )
        fitter.fit(df_p)
        assert fitter.is_fitted

        calc = LongTermPremiumCalculator(
            fitter=fitter,
            benefit_state="disabled",
            premium_state="healthy",
            max_age=80,
        )
        p = calc.fair_premium({"occupation_class": 2}, 50)
        assert p > 0


class TestFormulaParsing:
    def test_formula_contains_age(self, three_state_config, poisson_df):
        """All transition formulas should include the age covariate."""
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
            covariate_cols=["occupation_class"],
        )
        fitter.fit(poisson_df)
        for label, model in fitter.models.items():
            assert "age" in model.formula, f"age not in formula for {label}"

    def test_formula_override(self, three_state_config, poisson_df):
        """Formula override should replace the default formula for that transition."""
        config = three_state_config
        fitter = MultiStateTransitionFitter(
            states=config["states"],
            transitions=config["transitions"],
            covariate_cols=["occupation_class"],
            formula_overrides={"hd": "event ~ age"},
        )
        fitter.fit(poisson_df)
        assert fitter.models["hd"].formula == "event ~ age"
        # Other transitions should have default formula
        assert "occupation_class" in fitter.models["hx"].formula

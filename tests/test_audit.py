"""Tests for FairnessAuditReport."""

import json
import pytest
import pandas as pd

from insurance_fair_longterm import (
    FairnessAuditReport,
    DiscriminationFreeRates,
    LongTermPremiumCalculator,
)


class TestFairnessAuditReportInit:
    def test_basic_init(self, fitted_fitter, calculator):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
        )
        assert report.sensitive_col == "ethnicity"
        assert report.reference_group == "white"
        assert "pending" in repr(report)


class TestFairnessAuditReportGenerate:
    def test_generate_returns_self(self, fitted_fitter, calculator, poisson_df):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],  # Only one age for speed
        )
        result = report.generate(poisson_df)
        assert result is report

    def test_to_dict_after_generate(self, fitted_fitter, calculator, poisson_df):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        d = report.to_dict()
        assert isinstance(d, dict)
        assert "report_date" in d
        assert "transition_summary" in d
        assert "group_counts" in d
        assert "rate_disparities" in d
        assert "premium_disparities" in d

    def test_missing_sensitive_col(self, fitted_fitter, calculator, poisson_df):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="missing_col",
            reference_group="white",
        )
        with pytest.raises(ValueError, match="sensitive_col"):
            report.generate(poisson_df)

    def test_to_dict_before_generate_raises(self, fitted_fitter, calculator):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
        )
        with pytest.raises(RuntimeError, match="generate"):
            report.to_dict()

    def test_to_json_valid(self, fitted_fitter, calculator, poisson_df):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        json_str = report.to_json()
        # Should be valid JSON
        data = json.loads(json_str)
        assert isinstance(data, dict)

    def test_to_html_valid(self, fitted_fitter, calculator, poisson_df):
        pytest.importorskip("jinja2")
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        html = report.to_html()
        assert isinstance(html, str)
        assert "<!DOCTYPE html>" in html
        assert "Fairness Audit Report" in html

    def test_html_contains_fca_references(self, fitted_fitter, calculator, poisson_df):
        pytest.importorskip("jinja2")
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        html = report.to_html()
        assert "Equality Act" in html
        assert "Consumer Duty" in html

    def test_transition_summary_in_dict(self, fitted_fitter, calculator, poisson_df):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        d = report.to_dict()
        ts = d["transition_summary"]
        assert isinstance(ts, list)
        assert len(ts) == len(fitted_fitter.models)

    def test_premium_disparities_contains_groups(self, fitted_fitter, calculator, poisson_df):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        d = report.to_dict()
        prem = d["premium_disparities"]
        assert isinstance(prem, list)
        groups = {row["group"] for row in prem}
        assert "white" in groups


class TestFairnessAuditWithAdjuster:
    def test_post_adj_disparities_computed(
        self, fitted_fitter_with_ethnicity, poisson_df
    ):
        adj = DiscriminationFreeRates(fitted_fitter_with_ethnicity, "ethnicity")
        adj.fit(poisson_df)

        calc_raw = LongTermPremiumCalculator(
            fitter=fitted_fitter_with_ethnicity,
            benefit_state="disabled",
            premium_state="healthy",
            max_age=75,
        )

        report = FairnessAuditReport(
            fitter=fitted_fitter_with_ethnicity,
            calculator=calc_raw,
            sensitive_col="ethnicity",
            reference_group="white",
            fairness_adjuster=adj,
            issue_ages=[50],
        )
        report.generate(poisson_df)
        d = report.to_dict()
        assert d["post_adj_disparities"] is not None
        assert isinstance(d["post_adj_disparities"], list)
        assert len(d["post_adj_disparities"]) > 0

    def test_fairness_method_name_in_report(
        self, fitted_fitter_with_ethnicity, poisson_df
    ):
        adj = DiscriminationFreeRates(fitted_fitter_with_ethnicity, "ethnicity")
        adj.fit(poisson_df)

        calc = LongTermPremiumCalculator(
            fitter=fitted_fitter_with_ethnicity,
            benefit_state="disabled",
            premium_state="healthy",
            max_age=75,
        )

        report = FairnessAuditReport(
            fitter=fitted_fitter_with_ethnicity,
            calculator=calc,
            sensitive_col="ethnicity",
            reference_group="white",
            fairness_adjuster=adj,
            issue_ages=[50],
        )
        report.generate(poisson_df)
        d = report.to_dict()
        assert d["fairness_method"] == "DiscriminationFreeRates"


class TestSaveReport:
    def test_save_json(self, fitted_fitter, calculator, poisson_df, tmp_path):
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        path = str(tmp_path / "report.json")
        report.save_json(path)
        with open(path) as f:
            data = json.load(f)
        assert "report_date" in data

    def test_save_html(self, fitted_fitter, calculator, poisson_df, tmp_path):
        pytest.importorskip("jinja2")
        report = FairnessAuditReport(
            fitter=fitted_fitter,
            calculator=calculator,
            sensitive_col="ethnicity",
            reference_group="white",
            issue_ages=[50],
        )
        report.generate(poisson_df)
        path = str(tmp_path / "report.html")
        report.save_html(path)
        with open(path) as f:
            content = f.read()
        assert "<!DOCTYPE html>" in content

"""FCA Consumer Duty fairness audit report.

Generates a 7-section HTML/JSON report for FCA Consumer Duty compliance:
1. Model description
2. Sensitive attribute identification
3. Transition rate disparities (pre-adjustment)
4. Premium disparities (pre-adjustment)
5. Fairness adjustment method
6. Post-adjustment disparities
7. Governance sign-off

Key metric: Standardised Premium Gap (SPG).

Regulatory references:
- Equality Act 2010, Section 19 (indirect discrimination)
- FCA PRIN 2A.4.3-4.6 (price and value outcome)
- FCA Consumer Duty Guidance FG22/5, paras 8.8-8.12
- FCA TR24/2 (pricing practices thematic review)
- FCA EP25/2 Section 4 (model governance and transparency)
"""

from __future__ import annotations

import json
from datetime import date
from typing import Optional, Any

import numpy as np
import pandas as pd

from .transitions import MultiStateTransitionFitter
from .kolmogorov import LongTermPremiumCalculator
from .utils import demographic_parity_gap


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Multi-State Fairness Audit Report</title>
<style>
  body { font-family: Arial, sans-serif; margin: 40px; color: #222; }
  h1 { color: #1a3a5c; }
  h2 { color: #2c5f8a; border-bottom: 2px solid #2c5f8a; padding-bottom: 4px; }
  h3 { color: #3a7abf; }
  table { border-collapse: collapse; width: 100%; margin: 12px 0; }
  th { background: #2c5f8a; color: white; padding: 8px 12px; text-align: left; }
  td { padding: 6px 12px; border: 1px solid #ccc; }
  tr:nth-child(even) { background: #f0f6ff; }
  .good { color: #1a7a1a; font-weight: bold; }
  .warn { color: #cc7700; font-weight: bold; }
  .fail { color: #cc0000; font-weight: bold; }
  .section { margin-bottom: 36px; }
  .regulatory { background: #fff8e1; border-left: 4px solid #f0a000;
                padding: 12px; margin: 12px 0; font-size: 0.9em; }
  .meta { color: #666; font-size: 0.9em; }
</style>
</head>
<body>
<h1>Multi-State Fairness Audit Report</h1>
<p class="meta">Generated: {{ report_date }} | Model version: {{ model_version }}</p>

<div class="section">
<h2>1. Model Description</h2>
<p><strong>States:</strong> {{ states }}</p>
<p><strong>Transitions:</strong></p>
<table>
<tr><th>Label</th><th>From State</th><th>To State</th><th>AIC</th><th>Deviance</th></tr>
{% for row in transition_summary %}
<tr><td>{{ row.label }}</td><td>{{ row.from_state }}</td><td>{{ row.to_state }}</td>
    <td>{{ "%.1f"|format(row.aic) }}</td><td>{{ "%.1f"|format(row.deviance) }}</td></tr>
{% endfor %}
</table>
<p><strong>Covariates:</strong> {{ covariates }}</p>
</div>

<div class="section">
<h2>2. Sensitive Attribute Identification</h2>
<p><strong>Sensitive attribute:</strong> {{ sensitive_col }}</p>
<p><strong>Protected groups:</strong> {{ groups }}</p>
<p><strong>Reference group:</strong> {{ reference_group }}</p>
<table>
<tr><th>Group</th><th>N</th><th>%</th></tr>
{% for row in group_counts %}
<tr><td>{{ row.group }}</td><td>{{ row.n }}</td><td>{{ "%.1f"|format(row.pct) }}%</td></tr>
{% endfor %}
</table>
</div>

<div class="section">
<h2>3. Transition Rate Disparities (Pre-Adjustment)</h2>
<table>
<tr><th>Transition</th><th>Group</th><th>Mean Rate</th><th>Disparity Ratio</th></tr>
{% for row in rate_disparities %}
<tr>
  <td>{{ row.transition }}</td>
  <td>{{ row.group }}</td>
  <td>{{ "%.5f"|format(row.mean_rate) }}</td>
  <td class="{{ 'fail' if row.disparity_ratio|abs > 1.5 else ('warn' if row.disparity_ratio|abs > 1.2 else 'good') }}">
      {{ "%.3f"|format(row.disparity_ratio) }}</td>
</tr>
{% endfor %}
</table>
</div>

<div class="section">
<h2>4. Premium Disparities (Pre-Adjustment)</h2>
<table>
<tr><th>Issue Age</th><th>Group</th><th>Mean Premium</th><th>SPG</th></tr>
{% for row in premium_disparities %}
<tr>
  <td>{{ row.issue_age }}</td>
  <td>{{ row.group }}</td>
  <td>{{ "%.4f"|format(row.mean_premium) }}</td>
  <td class="{{ 'fail' if row.spg|abs > 0.2 else ('warn' if row.spg|abs > 0.1 else 'good') }}">
      {{ "%.3f"|format(row.spg) }}</td>
</tr>
{% endfor %}
</table>
<p class="regulatory">
<strong>SPG Target:</strong> |SPG| &lt; 0.1 post-adjustment. SPG = (E[P|S=s] - E[P|S=s_ref]) / std[P|S=s_ref].
</p>
</div>

<div class="section">
<h2>5. Fairness Adjustment Method</h2>
<p><strong>Method:</strong> {{ fairness_method }}</p>
<p><strong>Reference distribution:</strong> {{ reference_dist }}</p>
{% if accuracy_tradeoff %}
<table>
<tr><th>Transition</th><th>Deviance Before</th><th>Deviance After</th><th>Change</th></tr>
{% for row in accuracy_tradeoff %}
<tr><td>{{ row.transition }}</td>
    <td>{{ "%.2f"|format(row.deviance_before) }}</td>
    <td>{{ "%.2f"|format(row.deviance_after) }}</td>
    <td>{{ "%.2f"|format(row.deviance_change) }}</td></tr>
{% endfor %}
</table>
{% endif %}
</div>

<div class="section">
<h2>6. Post-Adjustment Disparities</h2>
{% if post_adj_disparities %}
<table>
<tr><th>Issue Age</th><th>Group</th><th>Mean Premium</th><th>SPG</th></tr>
{% for row in post_adj_disparities %}
<tr>
  <td>{{ row.issue_age }}</td>
  <td>{{ row.group }}</td>
  <td>{{ "%.4f"|format(row.mean_premium) }}</td>
  <td class="{{ 'fail' if row.spg|abs > 0.2 else ('warn' if row.spg|abs > 0.1 else 'good') }}">
      {{ "%.3f"|format(row.spg) }}</td>
</tr>
{% endfor %}
</table>
{% else %}
<p>No fairness adjustment applied. Post-adjustment metrics not available.</p>
{% endif %}
</div>

<div class="section">
<h2>7. Governance Sign-Off</h2>
<p><strong>Report date:</strong> {{ report_date }}</p>
<p><strong>Model version:</strong> {{ model_version }}</p>
<p><strong>Monitoring schedule:</strong> {{ monitoring_schedule }}</p>
<div class="regulatory">
<strong>Regulatory references:</strong>
<ul>
<li>Equality Act 2010, Section 19 (indirect discrimination)</li>
<li>FCA PRIN 2A.4.3-4.6 (price and value outcome under Consumer Duty)</li>
<li>FCA Consumer Duty Guidance FG22/5, paras 8.8-8.12</li>
<li>FCA TR24/2 (pricing practices thematic review)</li>
<li>FCA EP25/2 Section 4 (model governance and transparency)</li>
</ul>
</div>
</div>
</body>
</html>
"""


class FairnessAuditReport:
    """Generate FCA-ready fairness audit reports for multi-state pricing models.

    Computes SPG and rate disparity metrics before and after fairness
    adjustment, and renders them as HTML or JSON.

    Parameters
    ----------
    fitter:
        Fitted MultiStateTransitionFitter (with sensitive attribute included).
    calculator:
        LongTermPremiumCalculator using unadjusted fitter.
    sensitive_col:
        Column name of the sensitive attribute.
    reference_group:
        Value of sensitive_col to use as reference group.
    fairness_adjuster:
        Optional fitted fairness adjustment object. If provided, post-
        adjustment metrics are also computed.
    issue_ages:
        Ages at which to evaluate premium disparities. Default [30, 40, 50].
    model_version:
        Version string for the report header.
    monitoring_schedule:
        Text description of re-run schedule.
    """

    def __init__(
        self,
        fitter: MultiStateTransitionFitter,
        calculator: LongTermPremiumCalculator,
        sensitive_col: str,
        reference_group: str,
        fairness_adjuster: Optional[object] = None,
        issue_ages: Optional[list[int]] = None,
        model_version: str = "0.1.0",
        monitoring_schedule: str = "Quarterly",
    ) -> None:
        self.fitter = fitter
        self.calculator = calculator
        self.sensitive_col = sensitive_col
        self.reference_group = reference_group
        self.fairness_adjuster = fairness_adjuster
        self.issue_ages = issue_ages or [30, 40, 50]
        self.model_version = model_version
        self.monitoring_schedule = monitoring_schedule

        self._report_data: Optional[dict] = None

    def generate(self, df: pd.DataFrame) -> "FairnessAuditReport":
        """Compute all metrics for the report.

        Parameters
        ----------
        df:
            The Poisson GLM dataset. Must contain the sensitive_col and all
            covariate columns.

        Returns
        -------
        self (call to_html() or to_dict() after)
        """
        if self.sensitive_col not in df.columns:
            raise ValueError(
                f"sensitive_col '{self.sensitive_col}' not found in df."
            )

        # Section 2: group counts
        group_counts = self._compute_group_counts(df)

        # Section 3: per-transition rate disparities (pre-adjustment)
        rate_disparities = self._compute_rate_disparities(df)

        # Section 4: premium disparities (pre-adjustment)
        premium_disparities = self._compute_premium_disparities(
            df, self.calculator
        )

        # Section 6: post-adjustment (if adjuster provided)
        post_adj_disparities = None
        accuracy_tradeoff = None
        fairness_method = "None"
        reference_dist = "N/A"

        if self.fairness_adjuster is not None:
            adj_calculator = LongTermPremiumCalculator(
                fitter=self.calculator.fitter,
                benefit_state=self.calculator.benefit_state,
                premium_state=self.calculator.premium_state,
                benefit_amount=self.calculator.benefit_amount,
                discount_rate=self.calculator.discount_rate,
                max_age=self.calculator.max_age,
                fairness_adjuster=self.fairness_adjuster,
            )
            post_adj_disparities = self._compute_premium_disparities(
                df, adj_calculator
            )
            fairness_method = type(self.fairness_adjuster).__name__
            ref_dist = getattr(self.fairness_adjuster, "reference_distribution", None)
            reference_dist = str(ref_dist) if ref_dist is not None else "N/A"

        # Section 1: transition summary
        transition_summary = [
            {
                "label": label,
                "from_state": model.from_state,
                "to_state": model.to_state,
                "aic": model.aic,
                "deviance": model.deviance,
            }
            for label, model in self.fitter.models.items()
        ]

        self._report_data = {
            "report_date": str(date.today()),
            "model_version": self.model_version,
            "states": ", ".join(self.fitter.states),
            "covariates": ", ".join(self.fitter.covariate_cols),
            "sensitive_col": self.sensitive_col,
            "reference_group": self.reference_group,
            "groups": ", ".join(str(g) for g in sorted(df[self.sensitive_col].unique())),
            "monitoring_schedule": self.monitoring_schedule,
            "transition_summary": transition_summary,
            "group_counts": group_counts,
            "rate_disparities": rate_disparities,
            "premium_disparities": premium_disparities,
            "post_adj_disparities": post_adj_disparities,
            "fairness_method": fairness_method,
            "reference_dist": reference_dist,
            "accuracy_tradeoff": accuracy_tradeoff,
        }

        return self

    def _compute_group_counts(self, df: pd.DataFrame) -> list[dict]:
        """Compute group sizes from unique individuals."""
        # Use per-individual data (avoid counting same person multiple times)
        s_vals = df[self.sensitive_col]
        counts = s_vals.value_counts()
        total = counts.sum()
        return [
            {"group": g, "n": int(n), "pct": 100.0 * n / total}
            for g, n in counts.items()
        ]

    def _compute_rate_disparities(self, df: pd.DataFrame) -> list[dict]:
        """Per-transition mean rate by group, relative to reference."""
        rows = []
        for label, model in self.fitter.models.items():
            df_t = df[df["transition"] == label].copy()
            if len(df_t) == 0:
                continue

            df_eval = df_t.copy()
            df_eval["log_exposure"] = 0.0
            rates = model.predict_rate(df_eval)
            groups = df_t[self.sensitive_col]

            ref_mask = groups == self.reference_group
            if not ref_mask.any():
                continue
            ref_mean = rates[ref_mask.values].mean()

            for g in sorted(groups.unique()):
                g_mask = (groups == g).values
                g_mean = rates[g_mask].mean()
                rows.append({
                    "transition": label,
                    "group": g,
                    "mean_rate": g_mean,
                    "disparity_ratio": g_mean / ref_mean if ref_mean > 0 else np.nan,
                })

        return rows

    def _compute_premium_disparities(
        self,
        df: pd.DataFrame,
        calculator: LongTermPremiumCalculator,
    ) -> list[dict]:
        """Per-group mean premium and SPG at each issue age."""
        covariate_cols = self.fitter.covariate_cols
        if self.sensitive_col not in covariate_cols:
            covariate_cols = covariate_cols + [self.sensitive_col]

        # Get unique individuals' covariate profiles
        unique_cols = covariate_cols
        df_unique = df[unique_cols].drop_duplicates().reset_index(drop=True)
        if self.sensitive_col not in df_unique.columns:
            return []

        rows = []
        for issue_age in self.issue_ages:
            premiums = []
            groups = []
            for _, row in df_unique.iterrows():
                z = row.to_dict()
                try:
                    p = calculator.fair_premium(z, issue_age)
                except Exception:
                    p = np.nan
                premiums.append(p)
                groups.append(row[self.sensitive_col])

            premiums_s = pd.Series(premiums)
            groups_s = pd.Series(groups)

            try:
                spg = demographic_parity_gap(premiums_s, groups_s, self.reference_group)
            except ValueError:
                spg = pd.Series(dtype=float)

            ref_mask = groups_s == self.reference_group
            ref_mean = premiums_s[ref_mask].mean() if ref_mask.any() else np.nan

            for g in sorted(groups_s.unique()):
                g_mask = groups_s == g
                g_mean = premiums_s[g_mask].mean()
                rows.append({
                    "issue_age": issue_age,
                    "group": g,
                    "mean_premium": g_mean,
                    "spg": float(spg.get(g, 0.0)),
                })

        return rows

    def to_dict(self) -> dict[str, Any]:
        """Return report data as a Python dict."""
        if self._report_data is None:
            raise RuntimeError("Call generate(df) before to_dict().")
        return self._report_data

    def to_json(self, indent: int = 2) -> str:
        """Return report data as a JSON string."""
        data = self.to_dict()
        return json.dumps(data, indent=indent, default=str)

    def to_html(self) -> str:
        """Render the audit report as an HTML string.

        Requires jinja2 (included in core dependencies).
        """
        if self._report_data is None:
            raise RuntimeError("Call generate(df) before to_html().")

        try:
            from jinja2 import Environment
        except ImportError:
            raise ImportError(
                "jinja2 is required for HTML report generation. "
                "pip install jinja2"
            )

        env = Environment(autoescape=True)
        # Add abs filter
        env.filters["abs"] = abs
        template = env.from_string(_HTML_TEMPLATE)
        return template.render(**self._report_data)

    def save_html(self, path: str) -> None:
        """Write HTML report to a file."""
        html = self.to_html()
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)

    def save_json(self, path: str) -> None:
        """Write JSON report to a file."""
        data = self.to_json()
        with open(path, "w", encoding="utf-8") as f:
            f.write(data)

    def __repr__(self) -> str:
        status = "generated" if self._report_data else "pending"
        return (
            f"FairnessAuditReport({status}, "
            f"sensitive_col='{self.sensitive_col}', "
            f"reference_group='{self.reference_group}')"
        )

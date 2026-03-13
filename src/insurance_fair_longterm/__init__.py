"""insurance-fair-longterm: Multi-state fairness for long-term insurance pricing.

The central insight (arXiv:2602.04791, February 2026): any multi-state transition
model with piecewise-constant intensities is equivalent to M independent Poisson
GLMs, one per transition type. This means every fairness method developed for
cross-sectional GLMs applies directly to multi-year/multi-state insurance products.

The fair long-term premium is computed from the fairness-adjusted transition rates
via Kolmogorov forward equations (matrix exponential chain).

Primary use case: UK income protection pricing under FCA Consumer Duty.

Quick start:
    from insurance_fair_longterm import (
        MultiStateTransitionFitter,
        LongTermPremiumCalculator,
        DiscriminationFreeRates,
        FairnessAuditReport,
    )
    from insurance_fair_longterm.data import PanelDataBuilder

    # Build Poisson dataset from panel data
    builder = PanelDataBuilder(states=[...], transitions={...})
    df_poisson = builder.build(df_raw, ...)

    # Fit M Poisson GLMs
    fitter = MultiStateTransitionFitter(states=[...], transitions={...}, ...)
    fitter.fit(df_poisson)

    # Apply post-processing fairness
    adjuster = DiscriminationFreeRates(fitter, sensitive_col="ethnicity")
    adjuster.fit(df_poisson)

    # Compute fair long-term premium
    calc = LongTermPremiumCalculator(fitter, fairness_adjuster=adjuster, ...)
    premium = calc.fair_premium(z=covariate_dict, issue_age=45)

    # FCA audit report
    report = FairnessAuditReport(fitter, calc, "ethnicity", "white")
    report.generate(df_poisson).save_html("audit.html")
"""

__version__ = "0.1.0"

from .transitions import MultiStateTransitionFitter, TransitionModel
from .kolmogorov import LongTermPremiumCalculator
from .fairness.postprocess import DiscriminationFreeRates
from .fairness.reweight import ExposureReweighter
from .fairness.preprocess import OptimalTransportTransformer
from .audit import FairnessAuditReport
from .diagnostics import TransitionDiagnostics
from .data import PanelDataBuilder, restructure_panel_data
from .presets.income_protection import IP4StateModel
from .presets.motor_ncd import MotorNCDModel

__all__ = [
    # Core estimation
    "MultiStateTransitionFitter",
    "TransitionModel",
    # Premium calculation
    "LongTermPremiumCalculator",
    # Fairness methods
    "DiscriminationFreeRates",
    "ExposureReweighter",
    "OptimalTransportTransformer",
    # Reporting and diagnostics
    "FairnessAuditReport",
    "TransitionDiagnostics",
    # Data utilities
    "PanelDataBuilder",
    "restructure_panel_data",
    # Presets
    "IP4StateModel",
    "MotorNCDModel",
    # Version
    "__version__",
]

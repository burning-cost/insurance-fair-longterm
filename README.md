# insurance-fair-longterm

Multi-state fairness for long-term insurance pricing. First Python implementation of the framework from arXiv:2602.04791 (February 2026).

## The problem

UK income protection, critical illness, and multi-year motor policies are priced using multi-state transition models — continuous-time Markov chains where policyholders move between states like Healthy, Sick, Recovered, and Dead. The standard tools for this are R's `msm` package or hand-rolled matrix exponential code.

The fairness problem: if your transition rate models include covariates that are proxies for protected characteristics (occupation class for income protection, postcode for motor), the resulting long-term premiums will carry that discrimination forward through every year of the policy. There has been no Python tooling to detect or correct this.

The paper (arXiv:2602.04791) solves this with an elegant observation: any multi-state model with piecewise-constant intensities is exactly equivalent to M independent Poisson GLMs, one per transition type. Once you have Poisson regressions, every fairness method developed for cross-sectional GLMs applies directly — Lindholm marginalisation, optimal transport, adversarial debiasing. The fair long-term premium is then recovered via Kolmogorov forward equations.

This library implements that framework in Python.

## What it does

```python
from insurance_fair_longterm import (
    MultiStateTransitionFitter,
    LongTermPremiumCalculator,
    DiscriminationFreeRates,
    FairnessAuditReport,
)
from insurance_fair_longterm.data import PanelDataBuilder

# 1. Restructure panel data into per-transition Poisson format
builder = PanelDataBuilder(
    states=["healthy", "disabled", "dead"],
    transitions={
        "hd": ("healthy", "disabled"),
        "dh": ("disabled", "healthy"),
        "hx": ("healthy", "dead"),
        "dx": ("disabled", "dead"),
    },
    absorbing_states=["dead"],
)
df_poisson = builder.build(
    df_raw,
    id_col="person_id",
    start_age_col="start_age",
    end_age_col="end_age",
    start_state_col="start_state",
    end_state_col="end_state",
    covariate_cols=["occupation_class", "ethnicity"],
)

# 2. Fit M independent Poisson GLMs (one per transition)
fitter = MultiStateTransitionFitter(
    states=["healthy", "disabled", "dead"],
    transitions={
        "hd": ("healthy", "disabled"),
        "dh": ("disabled", "healthy"),
        "hx": ("healthy", "dead"),
        "dx": ("disabled", "dead"),
    },
    covariate_cols=["occupation_class"],
    sensitive_col="ethnicity",
)
fitter.fit(df_poisson)

# 3. Post-processing fairness: marginalise out ethnicity at the rate level
adjuster = DiscriminationFreeRates(fitter, sensitive_col="ethnicity")
adjuster.fit(df_poisson)

# 4. Compute fair long-term premium via Kolmogorov equations
calculator = LongTermPremiumCalculator(
    fitter=fitter,
    benefit_state="disabled",
    premium_state="healthy",
    benefit_amount=30_000,    # £30k/year while disabled
    discount_rate=0.03,
    max_age=65,
    fairness_adjuster=adjuster,
)
premium = calculator.fair_premium(
    z={"occupation_class": 2, "ethnicity": "white"},
    issue_age=45,
)

# 5. FCA Consumer Duty audit report
report = FairnessAuditReport(
    fitter=fitter,
    calculator=calculator,
    sensitive_col="ethnicity",
    reference_group="white",
    fairness_adjuster=adjuster,
)
report.generate(df_poisson).save_html("fair_pricing_audit.html")
```

## Quick start

```python
from insurance_fair_longterm import (
    MultiStateTransitionFitter,
    LongTermPremiumCalculator,
    DiscriminationFreeRates,
)
from insurance_fair_longterm.data import simulate_ip_panel

# Generate synthetic income protection panel data
df_raw = simulate_ip_panel(n_individuals=2000, seed=42)

# Fit Poisson GLMs for each transition
fitter = MultiStateTransitionFitter(
    states=["healthy", "disabled", "dead"],
    transitions={"hd": ("healthy", "disabled"), "dh": ("disabled", "healthy"),
                 "hx": ("healthy", "dead"), "dx": ("disabled", "dead")},
    covariate_cols=["occupation_class"],
    sensitive_col="ethnicity",
)
fitter.fit(df_raw)

# Apply fairness correction at the rate level
adjuster = DiscriminationFreeRates(fitter, sensitive_col="ethnicity")
adjuster.fit(df_raw)

# Compute fair long-term premium via Kolmogorov equations
calculator = LongTermPremiumCalculator(
    fitter=fitter,
    benefit_state="disabled",
    premium_state="healthy",
    benefit_amount=30_000,
    discount_rate=0.03,
    max_age=65,
    fairness_adjuster=adjuster,
)
fair_prem = calculator.fair_premium(z={"occupation_class": 2, "ethnicity": "white"}, issue_age=45)
print(f"Fair annual premium: £{fair_prem:.0f}")
```


## Why this works: the Poisson-survival equivalence

For a single competing-risks process with M possible transitions, the survival likelihood:

```
L(θ) = exp(-t̂ · Σ_m λ_m) · Π_m λ_m^{T_m}
```

is proportional to M independent Poisson likelihoods:

```
Π_m [exp(-t̂ · λ_m) · (t̂ · λ_m)^{T_m} / T_m!]
```

where T_m ∈ {0,1} indicates whether transition m occurred and t̂ is the observation time. This means fitting M Poisson GLMs with log-exposure offsets gives numerically identical MLEs to fitting the full multi-state model — no specialist multi-state software required.

The practical consequence: `statsmodels.GLM(family=Poisson, offset=log_exposure)` is all the estimation machinery you need.

## Data format

Raw panel data (one row per observation interval per individual) is restructured at age-last-birthday boundaries. An individual observed from age 70.5 to 71.9 with a healthy-to-disabled transition generates:

| Transition | Age | Exposure | Event |
|------------|-----|----------|-------|
| hd         | 70  | 0.5      | 0     |
| hd         | 71  | 0.9      | 1     |
| hx         | 70  | 0.5      | 0     |
| hx         | 71  | 0.9      | 0     |

This is the exact restructuring from Appendix A of the paper. The `PanelDataBuilder` class handles it.

## Fairness methods

**Post-processing (recommended for FCA compliance): `DiscriminationFreeRates`**

Extends Lindholm et al. (2022) from premium level to transition-rate level. For each transition m, compute the marginalised rate:

```
λ*_m(z, x) = (1/n) Σ_k λ̂_m(z, x, s_k)
```

This removes proxy discrimination: even if z contains covariates correlated with S, the marginalisation corrects for the pathway z → S → λ. The fair long-term premium is computed from λ*_m via Kolmogorov equations.

**Pre-processing: `OptimalTransportTransformer`**

Wasserstein barycenter transformation that makes Z⊥S before fitting. Theoretically stronger than reweighting but limited to continuous covariates. Requires `pip install insurance-fair-longterm[ot]`.

**Pre-processing (categorical-friendly): `ExposureReweighter`**

Inverse probability weights: w_k = P*(S=s_k) / P(S=s_k|Z=z_k). Handles categorical covariates (occupation class, region). Requires scikit-learn.

**In-processing (research only): `AdversarialDebiaser`**

Encoder-regressor-adversary network. Most flexible but not interpretable by standard actuarial audit procedures. Not the recommended compliance path. Requires `pip install insurance-fair-longterm[nn]`.

## UK personal lines applications

**Income protection (primary target)**

The CMI IP11 framework uses occupation class as the primary non-age rating factor for inception rates. Occupation correlates with ethnicity and socioeconomic status (Equality Act Section 19 risk). Use `IP4StateModel` with `DiscriminationFreeRates` on the inception rate transition to correct for occupation-ethnicity correlation.

```python
from insurance_fair_longterm import IP4StateModel

preset = IP4StateModel(
    covariate_cols=["occupation_class"],
    sensitive_col="ethnicity",
)
fitter = preset.make_fitter()
fitter.fit(df_poisson)
calculator = preset.make_calculator(fitter, benefit_amount=30_000, max_age=65)
```

**Motor renewal pricing**

Use `MotorNCDModel` for a 3-state model {Active, Claimed, Lapsed}. The postcode-lapse correlation is the fairness concern — adjust the lapse transition (al, cl) for postcode-ethnicity correlation.

```python
from insurance_fair_longterm import MotorNCDModel

preset = MotorNCDModel(
    covariate_cols=["vehicle_age", "region"],
    sensitive_col="ethnicity_proxy",
)
```

## FCA Consumer Duty audit report

`FairnessAuditReport` generates a 7-section HTML report covering:

1. Model description (state space, GLM specifications)
2. Sensitive attribute identification
3. Transition rate disparities (pre-adjustment)
4. Premium disparities by group at ages 30, 40, 50 (Standardised Premium Gap)
5. Fairness adjustment method and accuracy-fairness tradeoff
6. Post-adjustment disparities
7. Governance sign-off with regulatory references

Regulatory references included: Equality Act 2010 s.19, FCA PRIN 2A.4.3-4.6, FCA FG22/5 paras 8.8-8.12, FCA TR24/2, FCA EP25/2.

The SPG target is |SPG| < 0.1 post-adjustment. No hard FCA threshold exists but this is a defensible internal standard.

## Installation

```bash
pip install insurance-fair-longterm                    # core: numpy, scipy, statsmodels, pandas, jinja2
pip install insurance-fair-longterm[ot]                # + optimal transport (POT)
pip install insurance-fair-longterm[nn]                # + adversarial debiasing (torch)
```

## Presets

```python
from insurance_fair_longterm import IP4StateModel, MotorNCDModel

# Income protection: 4 states, 6 transitions, benefit_state=sick
IP4StateModel(covariate_cols=["occupation_class"], sensitive_col="ethnicity")

# Motor NCD: 3 states, 4 transitions, benefit_state=claimed
MotorNCDModel(covariate_cols=["vehicle_age", "region"], sensitive_col="postcode_deprivation")
```

## Relationship to other Burning Cost libraries

| Library | Scope | Relationship |
|---------|-------|-------------|
| insurance-fairness | Cross-sectional GLM fairness | DiscriminationFreeRates here extends Lindholm (2022) to transition-rate level |
| insurance-fairness-ot | OT covariate transform | OptimalTransportTransformer uses same approach, applied pre-GLM |
| insurance-survival | Single-event survival | Complementary: single-event vs multi-state |
| insurance-competing-risks | Competing risks | Strict subset of multi-state (non-re-entrant) |
| insurance-recurrent | Recurrent claims | Overlap: recurrent claims = re-entrant multi-state |

## References

- arXiv:2602.04791 — "Fair Pricing in Long-Term Insurance: A Unified Framework" (Feb 2026)
- Lindholm, Richman, Tsanakas, Wuthrich (2022). Discrimination-Free Insurance Pricing. ASTIN Bulletin 52(1):55-89
- Lindholm et al. (2024b). What is fair? Proxy discrimination vs. demographic disparities in insurance pricing
- CMI Working Paper 203 (2025). IP11 graduated rates
- FCA Consumer Duty Guidance FG22/5 (2022)
- Beutel et al. (2017). Data decisions and theoretical implications when adversarially learning fair representations

## Performance

No formal benchmark yet. The library's value is correctness of the fairness adjustment, not raw predictive speed. The Poisson-survival equivalence means estimation is as fast as fitting M independent GLMs — typically seconds for datasets up to 100k observation intervals. The premium calculation via Kolmogorov forward equations involves matrix exponentiation, which is O(k^3) in the number of states but negligible for the typical 3-6 state models used in UK income protection and motor. The fairness adjustment does not materially degrade premium accuracy: the Lindholm marginalisation preserves the portfolio mean premium while redistributing across sensitive groups. For the SPG (Standardised Premium Gap) target of |SPG| < 0.1, expect the DiscriminationFreeRates adjuster to reduce SPG to near zero when the sensitive attribute is directly observable; ExposureReweighter is less aggressive but more robust to high-cardinality sensitive attributes.


## License

MIT

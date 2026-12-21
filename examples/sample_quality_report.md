# ZeroAPI AutoEDA — Dataset Comparison & Quality Report

- **Report Schema Version:** `1`
- **Application Version:** `0.4.2-dev`
- **Dataset:** Metro Housing Market
- **Comparison Status:** `ok`
- **Fingerprint Schema Version:** `3`
- **Original Fingerprint:** `ae2df739a654bd8e950dfc512835ffc80e7ac8c446b0ab7a4d4e4832cb3e27bf`
- **Current Fingerprint:** `32f52657326b76b650ed93028b78d8d20ba4a59c6872bf0e0fb6706be5dd5634`
- **Datasets Identical:** `No`
- **Shapes (Original → Current):** `256 × 8` → `250 × 8`

## Privacy & Scope Notice

> This local report contains dataset fingerprints, column names, aggregate statistics, and transformation metadata. It omits raw dataset rows, detailed category labels, and fitted parameter values by default. Column names, aggregate summaries, and metadata can still carry sensitive information; this report is NOT guaranteed anonymous or privacy-preserving.

## 1. Dataset-Level Quality Metrics

| Metric | Original | Current | Change |
| :--- | ---: | ---: | ---: |
| Rows | 256 | 250 | -6 (Retention: 97.66%) |
| Columns | 8 | 8 | +0 |
| Total Cells | 2,048 | 2,000 | -48 |
| Missing Cells | 13 (0.63%) | 0 (0.00%) | -13 (-0.63 pp) |
| Rows with Missing | 13 (5.08%) | 0 (0.00%) | -13 (-5.08 pp) |
| Exact Duplicate Rows | 6 (2.34%) | 0 (0.00%) | -6 (-2.34 pp) |
| Infinite Numeric Values | 0 | 0 | +0 |
| Numeric / Categorical / Boolean / Other Cols | 7 / 1 / 0 / 0 | 7 / 1 / 0 / 0 | N/A |

## 2. Schema Differences

- **Shared Columns:** 8
- **Added Columns:** 0
- **Removed Columns:** 0
- **Reordered Columns:** 0
- **Dtype-Changed Columns:** 0
- **Role-Changed Columns:** 0

| Column | Status | Original Dtype | Current Dtype | Original Role | Current Role | Reordered |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| property\_id | shared | int64 | int64 | numeric | numeric | No |
| sqft\_living | shared | float64 | float64 | numeric | numeric | No |
| bedrooms | shared | float64 | float64 | numeric | numeric | No |
| lot\_acres | shared | float64 | float64 | numeric | numeric | No |
| home\_age\_years | shared | float64 | float64 | numeric | numeric | No |
| transit\_score | shared | float64 | float64 | numeric | numeric | No |
| district | shared | object | object | categorical | categorical | No |
| sale\_price | shared | float64 | float64 | numeric | numeric | No |

## 3. Missingness Comparison

| Column | Status | Orig Missing | Curr Missing | Delta | Attribution |
| :--- | :--- | ---: | ---: | ---: | :--- |
| property\_id | shared | 0 (0.00%) | 0 (0.00%) | +0 | no\_change |
| sqft\_living | shared | 6 (2.34%) | 0 (0.00%) | -6 | imputation |
| bedrooms | shared | 0 (0.00%) | 0 (0.00%) | +0 | no\_change |
| lot\_acres | shared | 0 (0.00%) | 0 (0.00%) | +0 | no\_change |
| home\_age\_years | shared | 0 (0.00%) | 0 (0.00%) | +0 | no\_change |
| transit\_score | shared | 4 (1.56%) | 0 (0.00%) | -4 | imputation |
| district | shared | 3 (1.17%) | 0 (0.00%) | -3 | imputation |
| sale\_price | shared | 0 (0.00%) | 0 (0.00%) | +0 | no\_change |

## 4. Numerical Distribution Comparisons

| Column | Status | Finite (Orig → Curr) | Mean (Orig → Curr) | Std (Orig → Curr) | KS Distance | Wasserstein (Native Units) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| property\_id | comparable | 256 → 250 | 10123.902 → 10125.500 | 72.597 → 72.313 | 0.0105 | 1.5982 |
| sqft\_living | comparable | 250 → 250 | 1836.024 → 1832.136 | 481.487 → 467.653 | 0.0120 | 12.0560 |
| bedrooms | comparable | 256 → 250 | 2.922 → 2.924 | 1.049 → 1.044 | 0.0025 | 0.0069 |
| lot\_acres | comparable | 256 → 250 | 0.454 → 0.303 | 1.506 → 0.231 | 0.0781 | 0.1539 |
| home\_age\_years | comparable | 256 → 250 | 36.812 → 36.996 | 21.422 → 21.565 | 0.0080 | 0.2916 |
| transit\_score | comparable | 252 → 250 | 62.190 → 62.578 | 16.928 → 16.343 | 0.0145 | 0.5490 |
| sale\_price | comparable | 256 → 250 | 639673.438 → 625554.750 | 216990.066 → 141174.948 | 0.0195 | 14929.5164 |

## 5. Categorical Distribution Summaries

| Column | Role | Non-Missing (Orig → Curr) | Distinct (Orig → Curr) | +Added / -Removed | Top Share (Orig → Curr) | TVD |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| district | categorical | 253 → 250 | 4 → 4 | +0 / -0 | 30.43% → 31.20% | 0.0077 |

## 6. Correlation Changes

- **Analyzed Numeric Columns (7):** property\_id, sqft\_living, bedrooms, lot\_acres, home\_age\_years, transit\_score, sale\_price
- **Minimum Valid Pairs:** `5`

| Method | Pair | Original r | Current r | Signed Delta | Valid Pairs (Orig → Curr) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| pearson | property\_id vs sqft\_living | -0.0299 | -0.0328 | -0.0029 | 250 → 250 | comparable |
| pearson | property\_id vs bedrooms | -0.0902 | -0.0808 | +0.0095 | 256 → 250 | comparable |
| pearson | property\_id vs lot\_acres | -0.0413 | -0.0526 | -0.0112 | 256 → 250 | comparable |
| pearson | property\_id vs home\_age\_years | -0.0385 | -0.0448 | -0.0062 | 256 → 250 | comparable |
| pearson | property\_id vs transit\_score | 0.1165 | 0.0952 | -0.0213 | 252 → 250 | comparable |
| pearson | property\_id vs sale\_price | -0.0383 | -0.0324 | +0.0059 | 256 → 250 | comparable |
| pearson | sqft\_living vs bedrooms | 0.8029 | 0.7875 | -0.0154 | 250 → 250 | comparable |
| pearson | sqft\_living vs lot\_acres | -0.0991 | -0.0811 | +0.0180 | 250 → 250 | comparable |
| pearson | sqft\_living vs home\_age\_years | -0.0428 | -0.0419 | +0.0010 | 250 → 250 | comparable |
| pearson | sqft\_living vs transit\_score | -0.0158 | 0.0030 | +0.0188 | 246 → 250 | comparable |
| pearson | sqft\_living vs sale\_price | 0.4420 | 0.7805 | +0.3385 | 250 → 250 | comparable |
| pearson | bedrooms vs lot\_acres | -0.0834 | -0.0816 | +0.0018 | 256 → 250 | comparable |
| pearson | bedrooms vs home\_age\_years | -0.0310 | -0.0344 | -0.0034 | 256 → 250 | comparable |
| pearson | bedrooms vs transit\_score | 0.0053 | 0.0247 | +0.0194 | 252 → 250 | comparable |
| pearson | bedrooms vs sale\_price | 0.4256 | 0.7111 | +0.2855 | 256 → 250 | comparable |
| pearson | lot\_acres vs home\_age\_years | -0.0016 | -0.0314 | -0.0298 | 256 → 250 | comparable |
| pearson | lot\_acres vs transit\_score | -0.0559 | -0.0904 | -0.0344 | 252 → 250 | comparable |
| pearson | lot\_acres vs sale\_price | -0.0340 | 0.0213 | +0.0553 | 256 → 250 | comparable |
| pearson | home\_age\_years vs transit\_score | 0.0968 | 0.0866 | -0.0102 | 252 → 250 | comparable |
| pearson | home\_age\_years vs sale\_price | -0.2242 | -0.2750 | -0.0508 | 256 → 250 | comparable |
| pearson | transit\_score vs sale\_price | 0.0261 | 0.1310 | +0.1049 | 252 → 250 | comparable |
| spearman | property\_id vs sqft\_living | -0.0799 | -0.0753 | +0.0046 | 250 → 250 | comparable |
| spearman | property\_id vs bedrooms | -0.0860 | -0.0767 | +0.0093 | 256 → 250 | comparable |
| spearman | property\_id vs lot\_acres | -0.0442 | -0.0430 | +0.0013 | 256 → 250 | comparable |
| spearman | property\_id vs home\_age\_years | -0.0359 | -0.0434 | -0.0076 | 256 → 250 | comparable |
| spearman | property\_id vs transit\_score | 0.1062 | 0.0898 | -0.0164 | 252 → 250 | comparable |
| spearman | property\_id vs sale\_price | -0.0787 | -0.0736 | +0.0051 | 256 → 250 | comparable |
| spearman | sqft\_living vs bedrooms | 0.8036 | 0.7883 | -0.0153 | 250 → 250 | comparable |
| spearman | sqft\_living vs lot\_acres | -0.0316 | -0.0242 | +0.0074 | 250 → 250 | comparable |
| spearman | sqft\_living vs home\_age\_years | -0.0469 | -0.0425 | +0.0043 | 250 → 250 | comparable |
| spearman | sqft\_living vs transit\_score | -0.0273 | -0.0032 | +0.0240 | 246 → 250 | comparable |
| spearman | sqft\_living vs sale\_price | 0.8366 | 0.8136 | -0.0230 | 250 → 250 | comparable |
| spearman | bedrooms vs lot\_acres | -0.0181 | -0.0234 | -0.0053 | 256 → 250 | comparable |
| spearman | bedrooms vs home\_age\_years | -0.0324 | -0.0357 | -0.0033 | 256 → 250 | comparable |
| spearman | bedrooms vs transit\_score | 0.0145 | 0.0279 | +0.0134 | 252 → 250 | comparable |
| spearman | bedrooms vs sale\_price | 0.7372 | 0.7421 | +0.0048 | 256 → 250 | comparable |
| spearman | lot\_acres vs home\_age\_years | -0.0247 | -0.0371 | -0.0124 | 256 → 250 | comparable |
| spearman | lot\_acres vs transit\_score | -0.0503 | -0.0576 | -0.0072 | 252 → 250 | comparable |
| spearman | lot\_acres vs sale\_price | 0.0304 | 0.0415 | +0.0110 | 256 → 250 | comparable |
| spearman | home\_age\_years vs transit\_score | 0.0905 | 0.0842 | -0.0063 | 252 → 250 | comparable |
| spearman | home\_age\_years vs sale\_price | -0.2775 | -0.2768 | +0.0007 | 256 → 250 | comparable |
| spearman | transit\_score vs sale\_price | 0.1079 | 0.1329 | +0.0250 | 252 → 250 | comparable |

## 7. Transformation Impact Attribution

- **Provenance Status:** `verified`
- **Provenance Note:** Verified contiguous SHA-256 fingerprint chain and shape/count invariants across 1 active step(s); step metadata relies on trusted TransformationSession records and is not cryptographically signed by an author.
- **Active Steps:** `1`
- **Total Removed Rows:** `6`
- **Cumulative Modification Events:** `44`
- **Workflow-Wide Unique Changed Cells:** `44` (Single-step workflow; step distinct retained changed cells equals workflow-wide unique changed cells.)

| Step | Operation | Rows (In → Out) | Removed | Step Distinct Changed Cells | Mod Events | Target Override |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | apply\_recommended\_fixes | 256 → 250 | 6 | 44 | 44 | No |

## 8. Information-Loss & Analytical Advisories

| Code | Level | Column / Scope | Observed | Threshold | Explanation |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `NUMERIC\_STD\_REDUCTION` | `warning` | lot\_acres | 0.846364 | 0.5 | Column &\#x27;lot\_acres&\#x27; standard deviation decreased by 84.6% (advisory threshold: 50.0%). Inspect whether capping, imputation, or row filtering compressed legitimate dispersion. |
| `CORRELATION\_SHIFT` | `warning` | sqft\_living vs sale\_price | 0.338504 | 0.3 | Pearson correlation between &\#x27;sqft\_living&\#x27; and &\#x27;sale\_price&\#x27; changed by +0.339 (0.442 -&gt; 0.780; advisory threshold: 0.30). |

## 9. Numerical & Interpretation Limitations

- Comparisons are purely descriptive over dependent original and transformed samples; no hypothesis tests, p-values, or causal claims are reported.
- Advisory warning thresholds are configurable application defaults, not universal statistical standards.
- No single composite quality score is computed; dataset quality changes are multidimensional.
- Wasserstein distances are expressed in each feature&\#x27;s native units and must not be aggregated across incompatible features.

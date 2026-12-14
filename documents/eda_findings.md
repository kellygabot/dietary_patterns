# Exploratory Data Analysis (EDA) Findings

## 1. Cohort Selection & Filtering Rationale

### 1.1 Dietary Recall Reliability (`DRXDRSTZ == 1`)

In NHANES, `DRXDRSTZ` (*Dietary Recall Status*) is the CDC/USDA quality flag assigned to each 24-hour dietary recall interview collected through the 5-step Automated Multiple-Pass Method (AMPM). Retaining only `DRXDRSTZ == 1` on Day-1 recalls (`survey_day == 1`) ensures all observations come from complete, verified interviews:

| `DRXDRSTZ` | Official NHANES Definition | Day-1 Rows | Rows w/ `DRXTKCAL` | Rationale for Inclusion / Exclusion |
| :--- | :--- | ---: | ---: | :--- |
| **`1`** | **Reliable & met minimum criteria** | 116,945 | 116,945 | **Included.** Completed at least the first 4 AMPM steps with usable foods and amounts for every reported eating occasion. |
| **`2`** | **Not reliable / did not meet minimum criteria** | 1,916 | 117 | **Excluded.** Incomplete, cut-short, or proxy-limited recalls (median age `5`, median energy `1,090.1 kcal`). The `117` non-null records represent partial intakes that introduce artificial low-intake outliers. |
| **`4`** | **Reported consuming breast milk** | 1,792 | 4 | **Excluded.** Infants and young children aged `0–3` (median age `0`). Human breast milk volume is unquantified in 24-hour recalls; the `4` non-null rows (median `488.9 kcal`) reflect only partial solid food/formula intake. |
| **`5`** | **Not done** | 6,288 | 0 | **Excluded.** Participant did not complete the dietary recall interview; zero nutrient records exist. |
| **`9` / `NaN`** | **Missing / Blank** | 643 | 0 | **Excluded.** Missing recall status (`9` in legacy NHANES III, `NaN` in later cycles; in addition, all `117,180` derived `survey_day == 0` rows leave `DRXDRSTZ` null). Zero nutrient records exist. |

**Takeaway:** Filtering to `DRXDRSTZ == 1` sacrifices zero usable nutrient observations from codes `5`, `9`, or `NaN` while removing `121` incomplete or unquantified recalls (`DRXDRSTZ` codes `2` and `4`) that would otherwise distort unsupervised cluster centroids and density estimates.

---

### 1.2 Adult Age Cutoff (`RIDAGEYR >= 20`)

The modeling cohort is restricted to adults aged **20 years and older** (`RIDAGEYR >= 20`) for three complementary methodological reasons:

1. **Official NHANES adult reporting convention:** Both CDC/NCHS and the USDA (*What We Eat in America*) standardize adult NHANES dietary reporting at aged 20 and over (typically grouped as `20–39`, `40–59`, and `60+`).
2. **Alignment with Dietary Reference Intake (DRI) benchmarks:** Benchmarking discovered clusters against established DRI guidelines requires matching a consistent life-stage target set. Infants, children, and adolescents have markedly different physiological nutrient requirements (calcium, fat composition, fiber, sodium) than adult DRI brackets (`19–30`, `31–50`, `51–70`, `70+`).
3. **Preventing trivial life-stage clusters in unsupervised models:** Because K-Means, GMM, and HDBSCAN operate without target labels, pooling infants and children with adults causes algorithms to partition respondents primarily by developmental eating stage rather than adult dietary pattern differences:

| Age Bracket | Day-1 Reliable Rows (`DRXDRSTZ == 1`) | Median Energy (`DRXTKCAL`, kcal) | % Reporting Alcohol (`DRXTALCO > 0`) |
| :--- | ---: | ---: | ---: |
| `0–1` (Infant) | 8,055 | 959.0 | 0.5% |
| `2–5` (Toddler) | 11,711 | 1,486.0 | 1.1% |
| `6–11` (Child) | 13,447 | 1,853.0 | 1.7% |
| `12–19` (Adolescent) | 19,013 | 2,023.0 | 6.3% |
| `20–39` (Adult) | 23,393 | 2,162.0 | 25.7% |
| `40–59` (Adult) | 19,759 | 1,983.0 | 25.9% |
| `60+` (Older Adult) | 21,567 | 1,637.0 | 17.8% |

**Resulting Cohort:** Filtering Day-1 reliable recalls (`survey_day == 1`, `DRXDRSTZ == 1`) to `RIDAGEYR >= 20` produces `64,719` unique adult respondents (`64,713` after excluding `6` zero-calorie records with `DRXTKCAL == 0` required for nutrient-density normalization per 1,000 kcal). Downstream feature selection (`feat_sel.ipynb`), feature engineering (`feat_eng.ipynb`), clustering models, and DRI benchmarking should adhere to this same cohort boundary for consistency.

---

### 1.3 Single-Day Selection (`survey_day == 1` vs. Day 2 and Synthetic Day 0)

Each NHANES participant (`SEQN_new`) in the harmonized dataset can appear in up to three rows distinguished by `survey_day`:

| `survey_day` | Definition | Total Rows | Reliable Adult Rows (`DRXDRSTZ == 1, Age >= 20`) | Inclusion Decision |
| :--- | :--- | ---: | ---: | :--- |
| **`1`** | Day-1 in-person MEC 24-hour recall | 127,584 | 64,719 | **Included.** Primary standardized intake recall across all cycles (`-1` through `10`). |
| **`2`** | Day-2 telephone follow-up recall (3–10 days later) | 79,610 | 36,301 | **Excluded.** Absent in cycles `-1` and `1–2`; requiring both Day 1 and Day 2 drops `44.0%` of reliable adults (`36,273` paired rows). |
| **`0`** | Derived "usual intake" estimate (dataset-authored shrinkage) | 117,180 | 0 (`DRXDRSTZ` is 100% `NaN`) | **Excluded.** Synthetic modeled values rather than raw observed intakes; shrinks adult `DRXTKCAL` std from `1,017.2` to `529.4`, eliminates all alcohol non-consumers (`76.86%` zeros on Day 1 → `0.0%` on Day 0), and retains `235` respondents whose Day-1 recall was unreliable, breast-fed, or missing. |

**Takeaway:** Retaining only `survey_day == 1` preserves the full 1988–2018 cross-section (`n = 64,713` after `DRXTKCAL > 0`), avoids duplicate-person clustering, and avoids mixing observed recalls with synthetic smoothed records. Note as a study limitation that single-day 24-hour recalls capture higher within-person day-to-day variance than multi-day usual-intake averages.

---

### 1.4 Dataset Reduction & Export Footprint

* **Raw dataset (`data/raw/dietary_clean.parquet`):** `324,374` rows × `325` columns.
* **Column subsetting & renaming (`df_renamed`):** Reduced to `20` human-readable columns (`6` respondent/survey fields: `Respondent ID`, `Survey Day`, `Survey Cycle`, `Recall Status`, `Age`, `Sex`; `1` energy denominator: `Energy (KCal)`; and `13` candidate nutrients).
* **Filtered cohort (`cohort`):** `64,713` rows × `20` columns after applying `survey_day == 1`, `DRXDRSTZ == 1`, `RIDAGEYR >= 20`, and `DRXTKCAL > 0`.
* **Baseline nutrient-density matrix (`density`):** `64,713` rows × `13` nutrients expressed per `1,000 kcal`, with **`0` `NaN` values** and **`0` infinities**. Exported `cohort` to `datasets/eda_data.csv` alongside a reproducible `10,000`-row EDA sample (`random_state=42`).

---

## 2. Empirical Findings from EDA Tables & Figures

### 2.1 Nutrient Distribution & Energy-Correlation Summary

Computed across Day-1 reliable adults (`n = 64,719` before removing the `6` zero-calorie records):

| Nutrient Column | Skew | % Zeroes | Median | Max | Raw `r` vs. `kcal` | Density `r` vs. `kcal` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DRXTKCAL` (`Energy (KCal)`) | 1.71 | 0.01% | 1,913.0 | 17,739.0 | 1.000 | +0.000 |
| `DRXTTFAT` (`Total Fat (gm)`) | 1.83 | 0.06% | 70.0 | 856.2 | 0.878 | +0.156 |
| `DRXTCARB` (`Carbohydrates (gm)`) | 1.67 | 0.01% | 233.1 | 2,087.2 | 0.875 | -0.159 |
| `DRXTSFAT` (`Saturated Fatty Acids (gm)`) | 2.01 | 0.06% | 22.2 | 282.4 | 0.818 | +0.142 |
| `DRXTPROT` (`Protein (gm)`) | 1.82 | 0.02% | 72.2 | 718.4 | 0.797 | -0.153 |
| `DRXTSODI` (`Sodium (mg)`) | 1.76 | 0.01% | 3,019.0 | 33,967.0 | 0.781 | -0.120 |
| `DRXTPOTA` (`Potassium (mg)`) | 1.49 | 0.01% | 2,435.3 | 20,572.0 | 0.718 | -0.279 |
| `DRXTIRON` (`Iron (mg)`) | 2.49 | 0.01% | 12.7 | 180.2 | 0.615 | -0.160 |
| `DRXTCALC` (`Calcium (mg)`) | 2.12 | 0.01% | 734.0 | 10,002.0 | 0.598 | -0.126 |
| `DRXTFIBE` (`Fiber (gm)`) | 1.80 | 0.14% | 14.2 | 147.6 | 0.531 | -0.194 |
| `DRXTCHOL` (`Total Cholesterol (mg)`) | 2.29 | 0.39% | 223.2 | 3,752.0 | 0.528 | -0.054 |
| `DRXTALCO` (`Alcohol (gm)`) | 6.61 | 76.86% | 0.0 | 939.0 | 0.316 | +0.149 |
| `DRXTVC` (`Vitamin C (mg)`) | 3.40 | 0.62% | 60.9 | 2,261.0 | 0.270 | -0.147 |
| `DRXTCAFF` (`Caffeine (mg)`) | 5.04 | 14.45% | 96.0 | 5,151.0 | 0.140 | -0.111 |

**Key Findings:**
1. **Severe raw energy confounding:** Major macronutrients and minerals track total calorie intake tightly (`r = 0.528` to `0.878`). Clustering on unadjusted intakes would primarily separate low-calorie vs. high-calorie eaters rather than dietary composition.
2. **Efficacy of nutrient density normalization:** Dividing each nutrient by `Energy (KCal) / 1,000` collapses linear energy correlation across all 13 nutrients to `[-0.279, +0.156]`.
3. **Universal right-skew and extreme single-day maxima:** All 14 raw features have positive skewness (`1.49` to `6.61`) with extreme upper-tail recalls (`17,739 kcal`, `33,967 mg` sodium, `939 g` alcohol, `5,151 mg` caffeine).
4. **Zero-inflation in discretionary intakes:** `Alcohol` (`76.86%` zeros, median `0.0 g`) and `Caffeine` (`14.45%` zeros) behave as semi-continuous/zero-inflated behaviors rather than ubiquitous nutrients.
5. **Division-by-zero edge case:** `0.01%` (`6` adult recalls) report `0 kcal`, requiring `DRXTKCAL > 0` before computing ratios.
6. **Multi-order unit scale spread:** Medians span from `12.7 mg` (`Iron`) and `14.2 g` (`Fiber`) to `2,435.3 mg` (`Potassium`) and `3,019.0 mg` (`Sodium`), making feature scaling mandatory prior to clustering.

---

### 2.2 Day-1 Missingness (%) by Survey Cycle

Evaluating missingness across all `127,584` Day-1 rows (`survey_day == 1`) grouped by `SDDSRVYR` (`-1` through `10`) shows **100% uniform missingness across all 14 selected features within every cycle**:

* **Cycles `-1` through `6`:** `5.6%–7.8%` missing across all 14 columns (`5.6%` in cycle `-1`, `6.0%` in `1`, `7.4%` in `2`, `7.8%` in `3–4`, `6.6%` in `5`, `6.1%` in `6`).
* **Cycles `7` through `10`:** `10.2%–14.0%` missing across all 14 columns (`10.2%` in `7`, `13.1%` in `8`, `12.8%` in `9`, `14.0%` in `10`).

**Interpretation:** Missingness in these 14 features reflects **row-level recall non-response** (interviews coded `DRXDRSTZ` `2`, `4`, `5`, `9`, or `NaN`), not variable discontinuation across survey years. Once restricted to `DRXDRSTZ == 1`, all 14 columns have **`0.0%` missing values** across every cycle from 1988 to 2018 — no imputation is needed. *(Note: if Stage 2a considers expanding beyond these 13 candidate nutrients to variables such as added sugars or Vitamin D, cycle-level structural missingness must be re-checked first.)*

---

### 2.3 Respondent Details Distribution (`Age` & `Sex`, `n = 64,713`)

* **Age:** Spans `20–90` years with mean `49.1` (std `18.5`), median `48.0`, and IQR `33.0–64.0`. Sharp histogram spikes appear at **`80` (`2,296` rows)** and **`85` (`632` rows)** due to official NHANES privacy **top-coding** of older adults (`>= 80` or `>= 85` depending on cycle), not data corruption.
* **Sex:** Balanced representation — **`30,975` Male (`47.87%`)** and **`33,738` Female (`52.13%`)**.
* **Implication:** The cohort covers every adult DRI life-stage group (`19–30`, `31–50`, `51–70`, `70+`) with near-even sex balance. Nutrient density normalization prevents cluster separation from trivially mirroring sex-based differences in total energy consumption.

---

### 2.4 Raw Intake vs. Nutrient Density Correlation Heatmaps

Comparing pairwise Pearson correlations among raw intakes vs. per-1,000-kcal densities shows two structural shifts:

1. **Positive energy confounding disappears, exposing genuine dietary trade-offs:**
   * `Carbohydrates (gm) <-> Total Fat (gm)`: flips from **`+0.630`** (raw) to **`-0.690`** (density) — the primary high-carbohydrate vs. high-fat dietary axis.
   * `Carbohydrates (gm) <-> Saturated Fatty Acids (gm)`: flips from **`+0.590`** to **`-0.531`**.
   * `Protein (gm) <-> Carbohydrates (gm)`: flips from **`+0.574`** to **`-0.415`**.
   * `Carbohydrates (gm) <-> Total Cholesterol (mg)`: flips from **`+0.305`** to **`-0.399`**.
   * `Carbohydrates (gm) <-> Alcohol (gm)`: flips from **`+0.098`** to **`-0.345`**.
2. **Distinct nutritional groupings and collinearities emerge in density space:**
   * **Collinear fat pair:** `Total Fat (gm) <-> Saturated Fatty Acids (gm)` drops from `+0.923` (raw) to **`+0.756`** (density), remaining the strongest correlation in the matrix because saturated fat is a strict component of total fat.
   * **Plant/micronutrient-dense axis:** `Fiber <-> Potassium` (`+0.517`), `Potassium <-> Vitamin C` (`+0.440`), `Fiber <-> Iron` (`+0.365`), `Carbohydrates <-> Fiber` (`+0.320`).
   * **Animal/savory protein axis:** `Protein <-> Total Cholesterol` (`+0.411`), `Protein <-> Potassium` (`+0.359`), `Protein <-> Sodium` (`+0.319`).
   * **Low-calorie beverage effect:** `Potassium <-> Caffeine` rises from `+0.227` (raw) to **`+0.429`** (density), reflecting coffee/tea consumption on low-calorie recall days (coffee provides potassium and caffeine with minimal calories).

---

### 2.5 Raw vs. `log1p` Distributions & Density Ratio Blow-Up

Inspecting the 14 raw vs. `np.log1p(raw)` distribution pairs reveals important nuances between raw skewness and post-density skewness:

* **In raw space:** `log1p` reduces skew across every feature (e.g., `Iron` `2.49 → -0.11`, `Fiber` `1.80 → -0.45`, `Caffeine` `5.04 → -0.78`), while `Alcohol` remains bimodal and right-skewed (`6.61 → +1.63`) because `76.86%` of observations sit at exact zero.
* **In density space (`nutrient / Energy * 1000`):** Dividing by energy *already* removes positive skew from primary macronutrients (`Total Fat` density skew `-0.00`, `Carbohydrates` density skew `0.06`, `Saturated Fatty Acids` `0.52`). Applying `log1p` blindly to macronutrient densities **over-skews them to the left** (`Total Fat` `-1.98`, `Carbohydrates` `-1.38`).
* **Low-calorie ratio blow-up:** Retaining `DRXTKCAL > 0` without a lower plausibility floor preserves **`21` recalls `< 100 kcal`** (minimum `3.0 kcal`) and **`606` recalls `< 500 kcal` (`0.94%`)**. Dividing non-caloric micronutrients or beverages by tiny denominators produces extreme density outliers:
  * `Caffeine` density skew spikes to **`70.07`** (max **`29,000.0 mg / 1,000 kcal`** from a `5.92 kcal` recall).
  * `Calcium` density skew spikes to **`17.04`** (max **`24,333.3 mg / 1,000 kcal`**).
  * `Sodium` density skew spikes to **`15.88`** (max **`62,857.1 mg / 1,000 kcal`** from a `14.0 kcal` recall).
  * `Vitamin C` density hits **`2,356.7 mg / 1,000 kcal`** (from a `60.0 kcal` recall).

---

### 2.6 Raw Nutrient Intake vs. Energy Hexbin Grid (`n = 64,713`)

Log-scaled hexbin density plots of all 13 nutrients against `Energy (KCal)` expose structures hidden by scatter-plot overplotting:

* **Heteroscedastic linear fans:** `Total Fat` (`r = 0.88`), `Carbohydrates` (`r = 0.88`), `Saturated Fatty Acids` (`r = 0.82`), `Protein` (`r = 0.80`), `Sodium` (`r = 0.78`), and `Potassium` (`r = 0.72`) form widening cones as `kcal` rises — confirming that raw intake variance scales directly with total energy.
* **Stoichiometric energy ceilings:** `Total Fat` and `Carbohydrates` exhibit sharp diagonal upper boundaries enforced by caloric conversion bounds (`9 kcal/g` fat, `4 kcal/g` carbs).
* **Zero-floor bands:** `Alcohol` (`r = 0.32`) and `Caffeine` (`r = 0.14`) show dense horizontal concentration along `y = 0` across every calorie level, confirming zero-inflated behavioral patterns rather than calorie-proportional intake.
* **Isolated upper-tail energy recalls:** Sparse points extend well beyond typical daily intake — **`933` rows (`1.44%`) exceed `5,000 kcal`**, **`362` (`0.56%`) exceed `6,000 kcal`**, **`78` (`0.12%`) exceed `8,000 kcal`**, and **`23` (`0.04%`) exceed `10,000 kcal`** (up to `17,739.0 kcal`).

---

## 3. Downstream Decisions for Feature Selection, Feature Engineering & Modeling

### 3.1 Decisions for Feature Selection (`feat_sel.ipynb`)

1. **Separate clustering inputs from metadata:** Exclude `Energy (KCal)`, `Respondent ID`, `Survey Day`, `Survey Cycle`, `Recall Status`, `Age`, and `Sex` from the clustering feature matrix. Retain `Energy (KCal)`, `Age`, and `Sex` strictly as post-hoc profiling and DRI benchmarking metadata.
2. **Audit collinearity and compositional closure:**
   * Address **`Total Fat` vs. `Saturated Fatty Acids` (`dens r = +0.756`)** via VIF / redundancy analysis — test replacing `Total Fat` with **Unsaturated Fat (`Total Fat - Sat Fat`)** or dropping redundant dimensions if VIF is high, so fat does not effectively double-weight distance metrics.
   * Check linear dependence across macronutrient energy shares (`4·Protein + 4·Carbs + 9·Fat + 7·Alcohol ≈ 1,000 kcal`, reflected in `Carbs <-> Total Fat r = -0.690`), which affects Euclidean weighting and GMM covariance conditioning.
3. **Explicitly test zero-inflated discretionaries (`Alcohol` and `Caffeine`):**
   * Evaluate clustering stability and silhouette sensitivity **with vs. without** `Alcohol` (`76.86%` zeros) and `Caffeine` (`14.45%` zeros), since both can dominate distance metrics or create coffee/alcohol-only micro-clusters unrelated to broader dietary quality.
4. **Retain all remaining candidate nutrients with zero missingness bias:** All 13 nutrients have `0.0%` missingness in the reliable Day-1 adult cohort across all NHANES cycles; none need removal for missingness.

---

### 3.2 Decisions for Feature Engineering (`feat_eng.ipynb`)

1. **Apply energy plausibility bounds before computing densities:**
   * `DRXTKCAL > 0` alone permits near-zero-calorie recalls (`< 100–500 kcal`) that blow up nutrient density ratios (`Sodium` up to `62,857 mg/1,000 kcal`; `Caffeine` skew `70.07`).
   * Enforce established nutritional epidemiology plausibility cutoffs (e.g., `500–5,000 kcal/day`, sex-specific cutoffs such as `500–3,500` female / `800–4,000` male, or `1st–99th` percentile trimming `~512–5,365 kcal`) prior to density division and record exact excluded row counts.
2. **Use nutrient density per `1,000 kcal` as the core normalization:** Verified to decouple nutrient intake from portion size (`|r| <= 0.28` vs. `kcal`).
3. **Transform skewness selectively — do not uniformly `log1p` all density columns:**
   * Because macronutrient densities (`Carbohydrates`, `Total Fat`) are already near-symmetric after energy division (`skew ≈ 0.00–0.06`), prefer **per-feature adaptive transformations** such as `PowerTransformer(method="yeo-johnson")` or apply `log1p` only to right-skewed micronutrient/discretionary densities (`Fiber`, `Sodium`, `Calcium`, `Potassium`, `Iron`, `Cholesterol`, `Vitamin C`, `Caffeine`, `Alcohol`).
4. **Winsorize residual upper-tail outliers:** Cap extreme post-density tails (e.g., at the `99th` or `99.5th` percentile) before scaling so single-day intake spikes do not distort centroids or covariance estimates.
5. **Standardize all engineered features (`StandardScaler` or `RobustScaler`):** Mandatory to equalize numeric scales (`~6 mg` Iron vs. `~1,576 mg` Sodium per `1,000 kcal`).
6. **Optional dimensionality reduction (`PCA`):** Consider fitting `PCA` (e.g., retaining `85%–95%` variance) as an engineered representation or diagnostic variant—particularly to mitigate high-dimensional distance concentration in HDBSCAN—while always mapping cluster labels back to **unscaled nutrient densities** for DRI benchmarking.

---

### 3.3 Decisions for Modeling (`kmeans_model.py`, `gmm_model.py`, `hdbscan_model.py`, `modeling.ipynb`)

1. **Evaluation & runtime strategy at `n ≈ 63,000–64,713`:**
   * Full pairwise `silhouette_score` is `O(n^2)` and slow at `~64k` rows; standardize evaluation across models using `silhouette_score(..., sample_size=10_000, random_state=42)` alongside full-cohort Calinski-Harabasz and Davies-Bouldin indices.
   * Because continuous dietary densities lack hard geometric gaps, expect modest Silhouette values (`~0.10–0.30`); select optimal hyperparameters jointly using internal validity metrics, subsample/seed stability, and nutritional interpretability against DRIs.
2. **K-Means (`kmeans_model.py`):**
   * Requires plausibility-filtered, Winsorized, skew-corrected, standardized density inputs; otherwise heavy tails and low-kcal ratio blow-ups will pull centroids into tiny outlier clusters.
   * Tune `k` (e.g., `2–10`) with `init="k-means++"` and `n_init >= 10`, inspecting Inertia/Elbow, Silhouette, Davies-Bouldin, and cluster size balance.
3. **Gaussian Mixture Models (`gmm_model.py`):**
   * Well-matched to elliptical, correlated dietary axes (`Carb <-> Fat -0.69`, `Fiber <-> Potassium +0.52`) using `covariance_type` sweeps (`"full"`, `"tied"`, `"diag"`).
   * Guard against covariance collapse from macronutrient near-collinearity and the `76.86%` zero spike in `Alcohol` by transforming features (`Yeo-Johnson`), setting `reg_covar` (e.g., `1e-5`–`1e-4`), selecting `(n_components, covariance_type)` via **BIC / AIC**, and verifying component weights remain non-trivial.
4. **HDBSCAN (`hdbscan_model.py`):**
   * Advantageous for heavy-tailed 24-hour recall data because it isolates extreme single-day records as noise (`-1`) instead of distorting centroids.
   * On a dense continuous `~13D` dietary manifold, default settings risk collapsing into one giant cluster + high noise or splitting strictly on `Alcohol == 0` vs. `> 0`. Tune `min_cluster_size` (e.g., `500–3,000`), `min_samples`, and `cluster_selection_method` (`"eom"` vs. `"leaf"`), test `PCA`-reduced coordinates if needed, and report both **noise fraction (%)** and internal validation scores computed on clustered points.



# Codex Build Spec: Kaggle Climate Trend Explorer (Region Over Time)

<img width="1045" height="399" alt="image" src="https://github.com/user-attachments/assets/76987e1e-7b6b-4f6e-a467-bfcac333fe5c" />

<img width="1014" height="286" alt="image" src="https://github.com/user-attachments/assets/21ba2453-0997-4105-bafb-df65c129cc12" />

<img width="1035" height="393" alt="image" src="https://github.com/user-attachments/assets/3fc06c40-0e30-4669-8302-ca750a232909" />


## Goal

Build a Kaggle notebook that provides an **interactive analytics UI** for climate/environment time series, focused on:

* Selecting a **region** (country/continent/state/lat-lon derived region)
* Selecting a **metric** (e.g., temp anomaly, CO₂, sea level, precipitation)
* Selecting **time range** + **aggregation** (monthly/yearly)
* Optional **smoothing** (rolling mean window)
* Showing multiple **charts** and **summary statistics**
* Optional simple **trend modeling** (linear regression slope per decade) + model metrics

Notebook must run on **Kaggle Notebooks** using only common Python libs (Pandas/NumPy/scikit-learn/Matplotlib). Use Plotly optionally. Use ipywidgets if supported; if widgets fail in Kaggle environment, fall back to a **parameter-cell** style (variables at top + rerun).

---

## Constraints / Requirements (Kaggle)

1. **No external internet calls** (assume offline execution).
2. Must run in Kaggle with:

   * `pandas`, `numpy`, `scikit-learn`, `matplotlib`
   * Optional: `plotly`
   * Optional: `ipywidgets` (but implement fallback if unavailable)
3. Data source:

   * Prefer reading from Kaggle input: `../input/<dataset-name>/...`
   * If multiple files exist, auto-detect and pick the most relevant CSV.
4. Code style:

   * Clean functions
   * Reusable preprocessing pipeline
   * Clear section headers
5. Output:

   * Interactive UI (widgets if possible) OR parameterized configuration section
   * 3–4 charts
   * A small “Insights” section generated from the selected view

---

## Dataset Assumptions & Adapter Layer

Because dataset formats vary, implement an **adapter** that converts arbitrary climate datasets into this **tidy canonical schema**:

### Canonical schema (must produce):

* `date` (datetime64)
* `region` (string)
* `metric` (string)
* `value` (float)

### Supported input patterns (auto-detect):

A) Already tidy-ish:

* has columns like: date/time + region/country + one or more metrics columns

B) Wide metrics:

* `date`, `region`, `temp`, `co2`, `sea_level` → melt metrics into `metric/value`

C) Geographic (lat/lon):

* `date`, `lat`, `lon`, `value` (or multiple metrics)

  * If no region label exists, create `region` as either:

    * `"lat:{lat_bin}_lon:{lon_bin}"` using binning (e.g., 5° grid), OR
    * basic hemisphere buckets (N/S + E/W)
  * Choose a simple, deterministic mapping.

### Adapter requirements:

* Detect date column among common names:

  * `date`, `datetime`, `time`, `timestamp`, `dt`, `year`, `month`, `day`
* If only `year` exists: create `date = year-01-01`
* If `year` + `month`: create first day of month
* Ensure numeric `value` and drop non-numeric rows
* Handle missing values:

  * drop rows where `date` or `value` is null
  * for modeling, optionally interpolate within a region/metric series

---

## Notebook Sections (must implement)

### 0) Title + Problem Statement

* “Climate Trend Explorer: Region-based time series analytics”
* Explain use cases: identify trends, compare regions, detect changes.

### 1) Imports + Config

* Imports
* Global config:

  * `DATA_DIR = "../input/<FILL_OR_AUTODETECT>"`
  * `DEFAULT_REGION`, `DEFAULT_METRIC`
  * `AGG = "Yearly"` default
  * `SMOOTH_WINDOW = 6` (months) or 3 (years)

### 2) Load Data

* List files under `../input/` to find CSVs.
* If multiple CSVs:

  * Prefer those containing keywords: `temperature`, `temp`, `climate`, `co2`, `sea`, `precip`, `anomaly`
* Read with `pd.read_csv()`, handle encoding issues.

### 3) Build Canonical Tidy DataFrame

Implement:

* `infer_date_column(df) -> date_series`
* `infer_region_column(df) -> region_series` (or derive)
* `infer_metric_columns(df) -> list[str]` OR infer single metric/value columns
* `to_tidy(df) -> tidy_df` with columns `[date, region, metric, value]`

Also compute:

* `min_year`, `max_year`
* available `regions`, available `metrics`

### 4) Precompute Aggregations (for speed)

Create precomputed views:

* Monthly: group by (region, metric, year-month)
* Yearly: group by (region, metric, year)
  Store in dict: `views = {"Monthly": df_month, "Yearly": df_year}`

### 5) Interactive UI (Primary) + Fallback (Secondary)

#### Primary UI (preferred):

Use `ipywidgets` if available:

* Dropdown: region
* Dropdown: metric
* IntRangeSlider: year range
* Dropdown: aggregation (Monthly/Yearly)
* IntSlider: smoothing window (0..24 months OR 0..10 years)
* Checkbox: show trendline + slope
* Optional: second region dropdown for comparison mode

Render function:

* `render(region, metric, year_range, agg, smooth, show_trend, compare_region=None)`

#### Fallback UI:

If `ipywidgets` import fails:

* Provide a “PARAMETERS” cell with:

  * `REGION = "..."`, `METRIC="..."`, `START_YEAR=...`, `END_YEAR=...`, etc.
* Then run the same `render()` with those variables.

### 6) Charts (minimum 3)

For selected region+metric+range:

1. **Time series line chart** (raw + smoothed)
2. **Year-over-year (YoY) change** (difference or pct change)
3. **Distribution / seasonality**:

   * If Monthly: heatmap month×year (optional with matplotlib imshow)
   * Else: histogram or boxplot by decade
4. Optional (if compare mode): overlay time series for two regions

Use Matplotlib by default. Plotly optional.

### 7) Trend Modeling (simple, explainable)

Compute slope and R² on **yearly aggregated** data in range:

* Use `LinearRegression()` from scikit-learn
* X = year (or numeric index), y = value
* Report:

  * slope per year
  * slope per decade
  * intercept
  * R²
* Show trendline overlay if enabled

### 8) “Auto Insights” Text Block

Generate a short insights summary (no LLM needed):

* “From START to END, metric changed by …”
* “Trend slope ~ … per decade”
* “Top 3 largest YoY increases occurred in years: …”
* “Volatility (std dev) = …”
* If compare mode: “Region A trend is X% faster than Region B”

### 9) Export / Reusability

Add a function to export filtered data:

* `export_view_to_csv(region, metric, start_year, end_year, agg, path="view.csv")`
  Write to `/kaggle/working/view.csv`

---

## Acceptance Criteria (Definition of Done)

* Notebook runs end-to-end on Kaggle without manual edits except dataset path.
* Produces a tidy DataFrame with columns exactly: `date, region, metric, value`.
* UI works via widgets OR fallback parameters.
* Generates at least 3 charts + trend stats.
* Includes robust date parsing and handles common dataset formats.
* Clean, readable code with functions and comments.

---

## Implementation Details (Codex must follow)

### Function API (must create)

* `load_dataset(data_dir: str) -> pd.DataFrame`
* `to_tidy(df: pd.DataFrame) -> pd.DataFrame`
* `build_views(tidy_df: pd.DataFrame) -> dict[str, pd.DataFrame]`
* `get_series(view_df, region, metric, start_year, end_year) -> pd.DataFrame`
* `compute_trend(yearly_df) -> dict` (slope, r2, intercept)
* `render(...) -> None`

### Robustness

* If region column is missing:

  * derive from lat/lon bins or set `region="Global"`
* If only one metric exists:

  * set metric name from file or column
* If dataset is global-only:

  * UI still works but region list will be size 1

### Performance

* Avoid repeated groupbys inside render:

  * precompute monthly/yearly views once
* Keep plots fast (limit data points if extremely dense)

---

## Suggested “Nice to Have” Enhancements (if time)

* Compare two regions mode
* Top N regions by trend slope
* Simple anomaly detection on residuals (IsolationForest on diff series)
* Small “data quality” panel (missing ratio per region/metric)

---

## Deliverables

1. A single Kaggle notebook (`.ipynb`) with all sections above.
2. Output file optional: `view.csv` in `/kaggle/working/`

---

## Notes for Codex

* Start by writing the adapter so it’s dataset-agnostic.
* If you need a default dataset assumption, prefer one with:

  * date + country/region + temperature anomaly
* Keep the notebook **portfolio-grade**: clear narrative + clean visuals + interpretable ML.

---

If you want, paste the **dataset name + columns** you’ll use and I’ll tailor this spec into a **dataset-specific adapter** (so Codex can build with fewer guesses).

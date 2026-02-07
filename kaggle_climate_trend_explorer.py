"""
Kaggle Climate Trend Explorer (Region Over Time)
Single-file notebook script - copy/paste into a Kaggle notebook cell.

Goal: interactive analytics UI for climate/environment time series.
Works with pandas/numpy/sklearn/matplotlib. Optional: plotly, ipywidgets.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression


# =========================
# 0) Title + Problem Statement
# =========================
print("Climate Trend Explorer: Region-based time series analytics")
print("Use to identify trends, compare regions, and detect changes over time.\n")


# =========================
# 1) Imports + Config
# =========================
import kagglehub

# Download latest version
path = kagglehub.dataset_download(
    "berkeleyearth/climate-change-earth-surface-temperature-data"
)

print("Path to dataset files:", path)

DATA_DIR = path  # "../input/climate-change-earth-surface-temperature-data/GlobalLandTemperaturesByCountry.csv"
DATASET_HINT = None  # optional substring to prefer a specific file

DEFAULT_REGION = None
DEFAULT_METRIC = None
DEFAULT_AGG = "Yearly"  # "Monthly" or "Yearly"
DEFAULT_SMOOTH = 0
DEFAULT_SHOW_TREND = True


# =========================
# 2) Load Data
# =========================
KEYWORDS = [
    "temperature",
    "temp",
    "climate",
    "co2",
    "carbon",
    "emission",
    "sea",
    "precip",
    "rain",
    "anomaly",
    "ice",
    "ghg",
]


def list_csv_files(root: str) -> List[Path]:
    root_path = Path(root)
    if not root_path.exists():
        return []
    files = list(root_path.rglob("*.csv")) + list(root_path.rglob("*.csv.gz"))
    return sorted(files)


def score_path(path: Path, hint: Optional[str] = None) -> Tuple[int, int]:
    name = str(path).lower()
    score = sum(1 for kw in KEYWORDS if kw in name)
    if hint and hint.lower() in name:
        score += 5
    if "sample" in name:
        score -= 1
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return score, size


def choose_csv(files: List[Path], hint: Optional[str] = None) -> Optional[Path]:
    if not files:
        return None
    scored = [(score_path(f, hint), f) for f in files]
    scored.sort(key=lambda x: (x[0][0], x[0][1]), reverse=True)
    return scored[0][1]


def read_csv_robust(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, low_memory=False, encoding="latin1")
    except TypeError:
        # Older pandas compatibility
        return pd.read_csv(path, low_memory=False, error_bad_lines=False, warn_bad_lines=True)  # type: ignore


def load_dataset(data_dir: str) -> pd.DataFrame:
    csv_files = list_csv_files(data_dir)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under: {data_dir}")
    chosen = choose_csv(csv_files, DATASET_HINT)
    if chosen is None:
        raise FileNotFoundError("No suitable CSV found.")
    print(f"Loading dataset: {chosen}")
    df = read_csv_robust(chosen)
    return df


# =========================
# 3) Build Canonical Tidy DataFrame
# =========================
DATE_CANDIDATES = [
    "date",
    "datetime",
    "time",
    "timestamp",
    "dt",
]

REGION_CANDIDATES = [
    "region",
    "country",
    "state",
    "province",
    "area",
    "continent",
    "location",
    "city",
    "station",
    "site",
]

METRIC_CANDIDATES = [
    "metric",
    "variable",
    "measure",
    "indicator",
]

VALUE_CANDIDATES = [
    "value",
    "val",
    "measurement",
    "obs",
    "observation",
]


def _lower_cols(df: pd.DataFrame) -> Dict[str, str]:
    return {c.lower(): c for c in df.columns}


def infer_date_column(df: pd.DataFrame) -> pd.Series:
    cols = _lower_cols(df)

    # Year / month / day structured columns
    year_col = cols.get("year")
    month_col = cols.get("month")
    day_col = cols.get("day")
    if year_col:
        year = pd.to_numeric(df[year_col], errors="coerce")
        if month_col:
            month = pd.to_numeric(df[month_col], errors="coerce").fillna(1).astype(int)
        else:
            month = 1
        if day_col:
            day = pd.to_numeric(df[day_col], errors="coerce").fillna(1).astype(int)
        else:
            day = 1
        date = pd.to_datetime(
            dict(
                year=year,
                month=month,
                day=day,
            ),
            errors="coerce",
        )
        if date.notna().mean() > 0.5:
            return date

    # Named date columns
    best_col = None
    best_ratio = 0.0
    for cand in DATE_CANDIDATES:
        if cand in cols:
            series = pd.to_datetime(
                df[cols[cand]], errors="coerce", infer_datetime_format=True
            )
            ratio = series.notna().mean()
            if ratio > best_ratio:
                best_ratio = ratio
                best_col = cols[cand]
    # Any column that looks like a date
    if best_col is None:
        for col in df.columns:
            series = pd.to_datetime(
                df[col], errors="coerce", infer_datetime_format=True
            )
            ratio = series.notna().mean()
            if ratio > best_ratio:
                best_ratio = ratio
                best_col = col

    if best_col is None or best_ratio < 0.3:
        raise ValueError(
            "Could not infer a date column. Add/rename date columns or year/month."
        )

    return pd.to_datetime(df[best_col], errors="coerce", infer_datetime_format=True)


def infer_region_column(df: pd.DataFrame) -> Tuple[pd.Series, Optional[str]]:
    cols = _lower_cols(df)
    for cand in REGION_CANDIDATES:
        if cand in cols:
            series = df[cols[cand]].astype(str)
            if series.nunique(dropna=True) > 1:
                return series.fillna("Unknown"), cols[cand]

    # Try to derive from lat/lon if present
    lat_col = None
    lon_col = None
    for key in ["lat", "latitude"]:
        if key in cols:
            lat_col = cols[key]
            break
    for key in ["lon", "lng", "longitude", "long"]:
        if key in cols:
            lon_col = cols[key]
            break

    if lat_col and lon_col:
        lat = pd.to_numeric(df[lat_col], errors="coerce")
        lon = pd.to_numeric(df[lon_col], errors="coerce")
        lat_bin = (np.floor(lat / 5) * 5).astype("Int64")
        lon_bin = (np.floor(lon / 5) * 5).astype("Int64")
        region = "lat:" + lat_bin.astype(str) + "_lon:" + lon_bin.astype(str)
        return region.fillna("Unknown"), None

    # Global fallback
    return pd.Series(["Global"] * len(df)), None


def infer_metric_value_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    cols = _lower_cols(df)
    metric_col = None
    value_col = None
    for cand in METRIC_CANDIDATES:
        if cand in cols:
            metric_col = cols[cand]
            break
    for cand in VALUE_CANDIDATES:
        if cand in cols:
            value_col = cols[cand]
            break
    return metric_col, value_col


def infer_metric_columns(df: pd.DataFrame, exclude: List[str]) -> List[str]:
    exclude_set = {c.lower() for c in exclude}
    candidates = []
    for col in df.columns:
        if col.lower() in exclude_set:
            continue
        name = col.lower()
        if any(k in name for k in ["lat", "lon", "lng", "long", "id", "index"]):
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().mean() > 0.5:
            candidates.append(col)
    return candidates


def to_tidy(df: pd.DataFrame) -> pd.DataFrame:
    date = infer_date_column(df)
    region, region_col = infer_region_column(df)
    metric_col, value_col = infer_metric_value_columns(df)

    tidy = None
    if metric_col and value_col:
        tidy = pd.DataFrame(
            {
                "date": date,
                "region": region.astype(str),
                "metric": df[metric_col].astype(str),
                "value": pd.to_numeric(df[value_col], errors="coerce"),
            }
        )
    else:
        exclude = [c for c in [region_col, metric_col, value_col] if c]
        exclude += ["year", "month", "day"]
        metric_cols = infer_metric_columns(df, exclude)
        if not metric_cols:
            raise ValueError(
                "Could not infer metric columns. Add a numeric metric/value column."
            )
        tidy = df.copy()
        tidy["date"] = date
        tidy["region"] = region.astype(str)
        tidy = tidy.melt(
            id_vars=["date", "region"],
            value_vars=metric_cols,
            var_name="metric",
            value_name="value",
        )
        tidy["value"] = pd.to_numeric(tidy["value"], errors="coerce")

    tidy = tidy.dropna(subset=["date", "value"])
    tidy["metric"] = tidy["metric"].astype(str)
    tidy["region"] = tidy["region"].astype(str)
    return tidy[["date", "region", "metric", "value"]]


# =========================
# 4) Precompute Aggregations (for speed)
# =========================
def build_views(tidy_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    df = tidy_df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    df_month = df.groupby(["region", "metric", "year", "month"], as_index=False)[
        "value"
    ].mean()
    df_month["date"] = pd.to_datetime(
        dict(year=df_month["year"], month=df_month["month"], day=1)
    )

    df_year = df.groupby(["region", "metric", "year"], as_index=False)["value"].mean()
    df_year["date"] = pd.to_datetime(dict(year=df_year["year"], month=1, day=1))

    return {"Monthly": df_month, "Yearly": df_year}


# =========================
# 5) Accessors and Trend Modeling
# =========================
def get_series(
    view_df: pd.DataFrame,
    region: str,
    metric: str,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    mask = (
        (view_df["region"] == region)
        & (view_df["metric"] == metric)
        & (view_df["year"] >= start_year)
        & (view_df["year"] <= end_year)
    )
    series = view_df.loc[mask].copy()
    return series.sort_values("date")


def compute_trend(yearly_df: pd.DataFrame) -> Dict[str, float]:
    if yearly_df is None or len(yearly_df) < 2:
        return {
            "slope_per_year": np.nan,
            "slope_per_decade": np.nan,
            "intercept": np.nan,
            "r2": np.nan,
        }
    X = yearly_df["year"].values.reshape(-1, 1)
    y = yearly_df["value"].values
    model = LinearRegression()
    model.fit(X, y)
    r2 = model.score(X, y)
    slope = float(model.coef_[0])
    intercept = float(model.intercept_)
    return {
        "slope_per_year": slope,
        "slope_per_decade": slope * 10.0,
        "intercept": intercept,
        "r2": float(r2),
    }


# =========================
# 6) Charts + Insights + Export
# =========================
def _apply_smoothing(df: pd.DataFrame, window: int) -> pd.Series:
    if window <= 1:
        return df["value"]
    return df["value"].rolling(window=window, min_periods=max(1, window // 2)).mean()


def _format_num(x: float, digits: int = 3) -> str:
    if x is None or np.isnan(x):
        return "n/a"
    return f"{x:.{digits}f}"


def export_view_to_csv(
    region: str,
    metric: str,
    start_year: int,
    end_year: int,
    agg: str,
    path: str = "/kaggle/working/view.csv",
) -> str:
    view_df = VIEWS[agg]
    series = get_series(view_df, region, metric, start_year, end_year)
    series.to_csv(path, index=False)
    return path


def render(
    region: str,
    metric: str,
    year_range: Tuple[int, int],
    agg: str,
    smooth: int,
    show_trend: bool,
    compare_region: Optional[str] = None,
) -> None:
    start_year, end_year = year_range
    view_df = VIEWS[agg]
    series = get_series(view_df, region, metric, start_year, end_year)

    if series.empty:
        print("No data for selected options.")
        return

    series["smoothed"] = _apply_smoothing(series, smooth)

    if compare_region and compare_region != region:
        series_cmp = get_series(view_df, compare_region, metric, start_year, end_year)
        if not series_cmp.empty:
            series_cmp["smoothed"] = _apply_smoothing(series_cmp, smooth)
        else:
            series_cmp = None
    else:
        series_cmp = None

    # Chart 1: Time series
    plt.figure(figsize=(10, 4))
    plt.plot(series["date"], series["value"], label=f"{region} (raw)", alpha=0.6)
    plt.plot(
        series["date"], series["smoothed"], label=f"{region} (smoothed)", linewidth=2
    )
    if series_cmp is not None:
        plt.plot(
            series_cmp["date"],
            series_cmp["value"],
            label=f"{compare_region} (raw)",
            alpha=0.6,
        )
        plt.plot(
            series_cmp["date"],
            series_cmp["smoothed"],
            label=f"{compare_region} (smoothed)",
            linewidth=2,
        )

    # Trendline overlay (based on yearly data)
    trend_stats = None
    if show_trend:
        yearly_df = get_series(VIEWS["Yearly"], region, metric, start_year, end_year)
        trend_stats = compute_trend(yearly_df)
        if len(yearly_df) >= 2:
            yhat = (
                trend_stats["slope_per_year"] * yearly_df["year"].values
                + trend_stats["intercept"]
            )
            plt.plot(yearly_df["date"], yhat, "--", label="Trendline")

    plt.title(f"{metric} - {region} ({agg})")
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Chart 2: Year-over-year / period-over-period change
    plt.figure(figsize=(10, 3))
    delta = series["value"].diff()
    plt.bar(series["date"], delta, width=20 if agg == "Yearly" else 5, alpha=0.7)
    plt.title("Change vs previous period")
    plt.xlabel("Date")
    plt.ylabel("Delta")
    plt.tight_layout()
    plt.show()

    # Chart 3: Distribution / seasonality
    if agg == "Monthly":
        pivot = series.pivot_table(
            index="year", columns="month", values="value", aggfunc="mean"
        )
        plt.figure(figsize=(10, 4))
        plt.imshow(pivot.values, aspect="auto", origin="lower")
        plt.colorbar(label="Value")
        plt.title("Seasonality Heatmap (Year x Month)")
        plt.xlabel("Month")
        plt.ylabel("Year")
        plt.xticks(ticks=np.arange(12), labels=list(range(1, 13)))
        plt.yticks(ticks=np.arange(len(pivot.index)), labels=pivot.index)
        plt.tight_layout()
        plt.show()
    else:
        series["decade"] = (series["year"] // 10) * 10
        data_by_decade = [
            series.loc[series["decade"] == dec, "value"].values
            for dec in sorted(series["decade"].unique())
        ]
        labels = [str(dec) for dec in sorted(series["decade"].unique())]
        plt.figure(figsize=(10, 4))
        plt.boxplot(data_by_decade, labels=labels, showfliers=False)
        plt.title("Distribution by Decade")
        plt.xlabel("Decade")
        plt.ylabel("Value")
        plt.tight_layout()
        plt.show()

    # 8) Auto Insights
    change = series["value"].iloc[-1] - series["value"].iloc[0]
    volatility = series["value"].std()
    yoy_top = series.assign(delta=series["value"].diff()).dropna().nlargest(3, "delta")
    top_years = ", ".join(str(int(y)) for y in yoy_top["year"].tolist())

    print("Insights")
    print("-" * 40)
    print(
        f"From {start_year} to {end_year}, {metric} changed by {_format_num(change)}."
    )
    if trend_stats:
        print(
            f"Trend slope ~ {_format_num(trend_stats['slope_per_decade'])} per decade (R2={_format_num(trend_stats['r2'])})."
        )
    print(f"Top 3 largest period increases occurred in years: {top_years or 'n/a'}.")
    print(f"Volatility (std dev) = {_format_num(volatility)}.")
    if series_cmp is not None and trend_stats:
        trend_cmp = compute_trend(
            get_series(VIEWS["Yearly"], compare_region, metric, start_year, end_year)
        )
        if not np.isnan(trend_cmp["slope_per_decade"]):
            if trend_stats["slope_per_decade"] != 0:
                ratio = (
                    trend_cmp["slope_per_decade"] / trend_stats["slope_per_decade"]
                ) * 100.0
                print(f"{compare_region} trend is {ratio:.1f}% of {region}'s trend.")


# =========================
# Run Pipeline
# =========================
raw_df = load_dataset(DATA_DIR)
tidy_df = to_tidy(raw_df)
VIEWS = build_views(tidy_df)

min_year = int(tidy_df["date"].dt.year.min())
max_year = int(tidy_df["date"].dt.year.max())
regions = sorted(tidy_df["region"].unique().tolist())
metrics = sorted(tidy_df["metric"].unique().tolist())

if DEFAULT_REGION is None:
    DEFAULT_REGION = regions[0]
if DEFAULT_METRIC is None:
    DEFAULT_METRIC = metrics[0]


# =========================
# 5) Interactive UI (Primary) + Fallback (Secondary)
# =========================
HAS_WIDGETS = False
try:
    import ipywidgets as widgets
    from IPython.display import display

    HAS_WIDGETS = True
except Exception:
    HAS_WIDGETS = False


if HAS_WIDGETS:
    region_dd = widgets.Dropdown(
        options=regions, value=DEFAULT_REGION, description="Region"
    )
    metric_dd = widgets.Dropdown(
        options=metrics, value=DEFAULT_METRIC, description="Metric"
    )
    year_slider = widgets.IntRangeSlider(
        value=[min_year, max_year],
        min=min_year,
        max=max_year,
        step=1,
        description="Years",
    )
    agg_dd = widgets.Dropdown(
        options=["Monthly", "Yearly"], value=DEFAULT_AGG, description="Agg"
    )
    smooth_slider = widgets.IntSlider(
        value=DEFAULT_SMOOTH,
        min=0,
        max=24,
        step=1,
        description="Smooth",
    )
    trend_chk = widgets.Checkbox(value=DEFAULT_SHOW_TREND, description="Trend")
    compare_dd = widgets.Dropdown(
        options=["(none)"] + regions,
        value="(none)",
        description="Compare",
    )

    def _compare_value(x: str) -> Optional[str]:
        return None if x == "(none)" else x

    ui = widgets.VBox(
        [
            region_dd,
            metric_dd,
            year_slider,
            agg_dd,
            smooth_slider,
            trend_chk,
            compare_dd,
        ]
    )

    def _render_from_widgets(
        region, metric, year_range, agg, smooth, show_trend, compare_region
    ):
        render(
            region=region,
            metric=metric,
            year_range=year_range,
            agg=agg,
            smooth=smooth,
            show_trend=show_trend,
            compare_region=_compare_value(compare_region),
        )

    out = widgets.interactive_output(
        _render_from_widgets,
        {
            "region": region_dd,
            "metric": metric_dd,
            "year_range": year_slider,
            "agg": agg_dd,
            "smooth": smooth_slider,
            "show_trend": trend_chk,
            "compare_region": compare_dd,
        },
    )

    display(ui, out)
else:
    # Fallback parameters if widgets are unavailable in Kaggle
    REGION = DEFAULT_REGION
    METRIC = DEFAULT_METRIC
    START_YEAR = min_year
    END_YEAR = max_year
    AGG = DEFAULT_AGG  # "Monthly" or "Yearly"
    SMOOTH = DEFAULT_SMOOTH  # window in periods
    SHOW_TREND = DEFAULT_SHOW_TREND
    COMPARE_REGION = None

    render(
        region=REGION,
        metric=METRIC,
        year_range=(START_YEAR, END_YEAR),
        agg=AGG,
        smooth=SMOOTH,
        show_trend=SHOW_TREND,
        compare_region=COMPARE_REGION,
    )

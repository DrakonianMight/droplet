"""
Droplet – Interactive weather forecast application.

Select any location on the map to view a 7-day atmospheric forecast.
Coastal / ocean locations also include a marine (oceanographic) forecast.
Export the full report to HTML or PDF using the buttons in the sidebar.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import re

import numpy as np
import folium
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import streamlit as st
from streamlit_folium import st_folium

import om_extract
import export_utils


# ─────────────────────────────────────────────────────────────────────────────
# Page config & CSS
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Droplet – Weather Forecast",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme palettes ─────────────────────────────────────────────────────────
THEME_LIGHT = {
    "page_bg":       "#ffffff",
    "sidebar_bg":    "#f7f9fc",
    "sidebar_border":"#e2e8f0",
    "text":          "#1a202c",
    "text_muted":    "#64748b",
    "card_bg":       "#ffffff",
    "card_border":   "#e2e8f0",
    "accent":        "#2563eb",
    "accent_muted":  "#dbeafe",
    "divider":       "#e2e8f0",
    # plot
    "plot_bg":       "#ffffff",
    "paper_bg":      "#ffffff",
    "grid_color":    "#f1f5f9",
    "axis_color":    "#94a3b8",
    "title_color":   "#1e293b",
    "legend_bg":     "rgba(255,255,255,0.9)",
    "now_line":      "rgba(220,38,38,0.5)",
}
THEME_DARK = {
    "page_bg":       "#0f172a",
    "sidebar_bg":    "#1e293b",
    "sidebar_border":"#334155",
    "text":          "#e2e8f0",
    "text_muted":    "#94a3b8",
    "card_bg":       "#1e293b",
    "card_border":   "#334155",
    "accent":        "#60a5fa",
    "accent_muted":  "#1e3a5f",
    "divider":       "#334155",
    # plot
    "plot_bg":       "#1e293b",
    "paper_bg":      "#1e293b",
    "grid_color":    "#2d3f55",
    "axis_color":    "#64748b",
    "title_color":   "#e2e8f0",
    "legend_bg":     "rgba(30,41,59,0.9)",
    "now_line":      "rgba(248,113,113,0.6)",
}

def _build_css(t: dict) -> str:
    return f"""
    <style>
    /* ── base ── */
    [data-testid="stAppViewContainer"]  {{ background: {t['page_bg']}; }}
    [data-testid="stSidebar"]           {{ background: {t['sidebar_bg']};
                                          border-right: 1px solid {t['sidebar_border']}; }}
    [data-testid="stSidebar"] *         {{ color: {t['text']} !important; }}
    body, .stMarkdown, p, li, span      {{ color: {t['text']}; }}
    .block-container {{ padding-top: 1.2rem !important; }}

    /* ── brand header ── */
    .brand-header {{
        background: linear-gradient(135deg, #2563eb 0%, #0d9488 100%);
        border-radius: 8px;
        padding: .9rem 1.4rem;
        margin-bottom: 1.2rem;
        color: #fff;
    }}
    .brand-header h1 {{ margin: 0; font-size: 1.7rem; font-weight: 700; }}
    .brand-header p  {{ margin: .15rem 0 0; opacity: .8; font-size: .88rem; }}

    /* ── section cards ── */
    .section-card {{
        background: {t['card_bg']};
        border: 1px solid {t['card_border']};
        border-radius: 8px;
        padding: 1rem 1.3rem;
        margin-bottom: 1.1rem;
    }}
    .section-title {{
        font-size: .9rem;
        font-weight: 700;
        color: {t['accent']};
        text-transform: uppercase;
        letter-spacing: .04em;
        border-bottom: 1px solid {t['divider']};
        padding-bottom: .3rem;
        margin-bottom: .75rem;
    }}

    /* ── ocean badge ── */
    .ocean-badge {{
        display: inline-block;
        background: #0d9488;
        color: #fff !important;
        font-size: .74rem;
        font-weight: 600;
        border-radius: 20px;
        padding: .15rem .65rem;
        margin-left: .5rem;
        vertical-align: middle;
    }}

    /* ── textarea ── */
    .stTextArea textarea {{
        font-size: .9rem;
        line-height: 1.65;
        border-radius: 6px;
        background: {t['card_bg']};
        color: {t['text']};
        border: 1px solid {t['card_border']};
    }}

    /* ── plotly chart container ── */
    .stPlotlyChart {{ border-radius: 6px; overflow: hidden; }}
    </style>
    """

_THEME_OPTIONS = ["Light", "Dark"]

# Apply initial CSS before any other widget (will be re-applied after sidebar renders)
if "theme" not in st.session_state:
    st.session_state["theme"] = "Light"
_T = THEME_LIGHT if st.session_state["theme"] == "Light" else THEME_DARK
st.markdown(_build_css(_T), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Constants & helpers
# ─────────────────────────────────────────────────────────────────────────────

DAILY_UNITS: dict = {
    "temperature_2m_max":          {"label": "Max Temp",         "unit": "°C"},
    "temperature_2m_min":          {"label": "Min Temp",         "unit": "°C"},
    "apparent_temperature_max":    {"label": "Feels-like Max",   "unit": "°C"},
    "apparent_temperature_min":    {"label": "Feels-like Min",   "unit": "°C"},
    "precipitation_sum":           {"label": "Total Rain",       "unit": "mm"},
    "precipitation_hours":         {"label": "Rain Hours",       "unit": "h"},
    "wind_speed_10m_max":          {"label": "Max Wind",         "unit": "km/h"},
    "wind_gusts_10m_max":          {"label": "Max Gust",         "unit": "km/h"},
    "wind_direction_10m_dominant": {"label": "Wind Direction",   "unit": "°"},
    "uv_index_max":                {"label": "UV Index Max",     "unit": ""},
    "sunshine_duration":           {"label": "Sunshine",         "unit": "h"},
    "weather_code":                {"label": "Conditions",       "unit": ""},
    "sunrise":                     {"label": "Sunrise",          "unit": ""},
    "sunset":                      {"label": "Sunset",           "unit": ""},
}

# Groups of hourly variables to show together on one subplot panel
ATM_PLOT_GROUPS = [
    {
        "title": "🌡️ Temperature",
        "type":  "atm",
        "vars":  ["temperature_2m", "apparent_temperature"],
        "unit":  "°C",
        "colors": ["#e63946", "#f4a261"],
    },
    {
        "title": "💨 Wind Speed & Gusts",
        "type":  "atm",
        "vars":  ["wind_speed_10m", "wind_gusts_10m"],
        "unit":  "km/h",
        "colors": ["#457b9d", "#1d3557"],
    },
    {
        "title": "🌧️ Precipitation & Probability",
        "type":  "atm",
        "vars":  ["precipitation"],
        "prob_var": "precipitation_probability",
        "unit":  "mm",
        "colors": ["#0077b6"],
        "bar": True,
    },
    {
        "title": "☁️ Cloud Cover & Humidity",
        "type":  "atm",
        "vars":  ["cloud_cover", "relative_humidity_2m"],
        "unit":  "%",
        "colors": ["#8ecae6", "#219ebc"],
    },
    {
        "title": "🌬️ Surface Pressure",
        "type":  "atm",
        "vars":  ["surface_pressure"],
        "unit":  "hPa",
        "colors": ["#6a4c93"],
    },
    {
        "title": "☀️ Shortwave Radiation & UV",
        "type":  "atm",
        "vars":  ["shortwave_radiation", "uv_index"],
        "unit":  "W/m² / index",
        "colors": ["#f9c74f", "#f3722c"],
    },
]

MARINE_PLOT_GROUPS = [
    {
        "title": "🌊 Wave Height",
        "type":  "marine",
        "vars":  ["wave_height", "wind_wave_height", "swell_wave_height"],
        "unit":  "m",
        "colors": ["#0077b6", "#00b4d8", "#90e0ef"],
    },
    {
        "title": "⏱️ Wave Period",
        "type":  "marine",
        "vars":  ["wave_period", "wind_wave_period", "swell_wave_period"],
        "unit":  "s",
        "colors": ["#2d6a4f", "#52b788", "#95d5b2"],
    },
    {
        "title": "🧭 Wave Direction",
        "type":  "marine",
        "vars":  ["wave_direction", "wind_wave_direction", "swell_wave_direction"],
        "unit":  "°",
        "colors": ["#e07a5f", "#f2cc8f", "#81b29a"],
    },
    {
        "title": "🌡️ Sea Surface Temperature",
        "type":  "marine",
        "vars":  ["sea_surface_temperature"],
        "unit":  "°C",
        "colors": ["#e63946"],
    },
    {
        "title": "🌊 Ocean Current",
        "type":  "marine",
        "vars":  ["ocean_current_velocity"],
        "unit":  "m/s",
        "colors": ["#0d9488"],
    },
]

# Fast lookups by title
_ATM_GROUP_MAP    = {g["title"]: g for g in ATM_PLOT_GROUPS}
_MARINE_GROUP_MAP = {g["title"]: g for g in MARINE_PLOT_GROUPS}
_ALL_GROUPS       = ATM_PLOT_GROUPS + MARINE_PLOT_GROUPS


def _default_panel_config() -> pd.DataFrame:
    """Return the default panel config DataFrame used by the data_editor."""
    rows = []
    for i, g in enumerate(_ALL_GROUPS):
        rows.append({
            "Show":  True,
            "Order": i + 1,
            "Panel": g["title"],
            "Type":  "Atmospheric" if g["type"] == "atm" else "Marine",
        })
    return pd.DataFrame(rows)

# ── Friendly display names
VAR_LABELS: dict[str, str] = {
    "temperature_2m":             "Air Temperature (°C)",
    "apparent_temperature":       "Feels-like Temp (°C)",
    "precipitation":              "Precipitation (mm)",
    "precipitation_probability":  "Precip. Probability (%)",
    "cloud_cover":                "Cloud Cover (%)",
    "wind_speed_10m":             "Wind Speed (km/h)",
    "wind_gusts_10m":             "Wind Gusts (km/h)",
    "relative_humidity_2m":       "Relative Humidity (%)",
    "surface_pressure":           "Surface Pressure (hPa)",
    "uv_index":                   "UV Index",
    "shortwave_radiation":        "Shortwave Radiation (W/m²)",
    "wave_height":                "Wave Height (m)",
    "wind_wave_height":           "Wind Wave Height (m)",
    "swell_wave_height":          "Swell Wave Height (m)",
    "wave_period":                "Wave Period (s)",
    "wind_wave_period":           "Wind Wave Period (s)",
    "swell_wave_period":          "Swell Wave Period (s)",
    "wave_direction":             "Wave Direction (°)",
    "wind_wave_direction":        "Wind Wave Direction (°)",
    "swell_wave_direction":       "Swell Wave Direction (°)",
    "sea_surface_temperature":    "Sea Surface Temperature (°C)",
    "ocean_current_velocity":     "Ocean Current Speed (m/s)",
}


def _label(v: str) -> str:
    return VAR_LABELS.get(v, v.replace("_", " ").title())


def _hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    """Convert a #rrggbb colour to an rgba(...) string with the given alpha."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _ens_cols(ensemble_df: pd.DataFrame, var: str) -> list[str]:
    """Return sorted ensemble member column names for a given base variable."""
    pat = re.compile(rf"^{re.escape(var)}_member\d+$")
    return sorted(c for c in ensemble_df.columns if pat.match(c))


def make_atm_figure(
    group: dict,
    hourly_df: pd.DataFrame,
    t: dict,
    ensemble_df: Optional[pd.DataFrame] = None,
    ensemble_mode: str = "Raw members",
) -> go.Figure:
    """Create a single Plotly figure for one atmospheric variable group."""
    prob_var = group.get("prob_var")
    has_prob = bool(prob_var and prob_var in hourly_df.columns)
    is_bar = group.get("bar", False)
    now = datetime.now(timezone.utc)

    if has_prob:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
    else:
        fig = go.Figure()

    for i, var in enumerate(group["vars"]):
        if var not in hourly_df.columns:
            continue
        color = group["colors"][i % len(group["colors"])]
        series = hourly_df[var]

        if is_bar:
            trace = go.Bar(
                x=series.index, y=series.values,
                name=_label(var),
                marker_color=color,
                marker_opacity=0.75,
            )
        else:
            trace = go.Scatter(
                x=series.index, y=series.values,
                mode="lines",
                name=_label(var),
                line=dict(color=color, width=1.8),
            )

        if has_prob:
            fig.add_trace(trace, secondary_y=False)
        else:
            fig.add_trace(trace)

    # Ensemble member traces – raw members or percentile band
    if ensemble_df is not None:
        _ens_seen: set[str] = set()
        for i, var in enumerate(group["vars"]):
            if var not in om_extract.ENSEMBLE_VARS:
                continue
            base_color = group["colors"][i % len(group["colors"])]
            _add = (lambda tr: fig.add_trace(tr, secondary_y=False)) if has_prob else fig.add_trace
            _add_ensemble_traces(_add, ensemble_df, var, base_color, ensemble_mode, _ens_seen)

    # Precipitation probability on secondary axis – line only, no fill
    if has_prob:
        prob = hourly_df[prob_var]
        fig.add_trace(
            go.Scatter(
                x=prob.index, y=prob.values,
                mode="lines",
                name=_label(prob_var),
                line=dict(color="#38bdf8", width=1.5, dash="dot"),
            ),
            secondary_y=True,
        )
        fig.update_yaxes(
            title_text="%",
            secondary_y=True,
            range=[0, 100],
            showgrid=False,
            tickfont=dict(size=10, color="#38bdf8"),
            title_font=dict(color="#38bdf8"),
            color=t["axis_color"],
        )
        fig.update_yaxes(
            title_text=group.get("unit", ""),
            secondary_y=False,
            showgrid=True,
            gridcolor=t["grid_color"],
            color=t["axis_color"],
            title_font=dict(size=11),
        )

    fig.add_vline(
        x=now.timestamp() * 1000,
        line_width=1.2, line_dash="dash", line_color=t["now_line"],
        annotation_text="Now", annotation_position="top right",
        annotation_font=dict(color=t["now_line"], size=9),
    )

    layout_kwargs = dict(
        title_text=group["title"],
        title_x=0,
        title_font=dict(size=12, color=t["title_color"], weight=600),
        height=260,
        margin=dict(t=32, b=32, l=48, r=48),
        paper_bgcolor=t["paper_bg"],
        plot_bgcolor=t["plot_bg"],
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(size=10, color=t["text_muted"]),
            bgcolor=t["legend_bg"], borderwidth=0,
        ),
        hovermode="x unified",
        xaxis=dict(
            showgrid=True, gridcolor=t["grid_color"],
            tickfont=dict(size=10, color=t["axis_color"]),
            linecolor=t["grid_color"], zeroline=False,
        ),
    )
    if not has_prob:
        layout_kwargs["yaxis"] = dict(
            showgrid=True, gridcolor=t["grid_color"],
            title=group.get("unit", ""), title_font=dict(size=11),
            tickfont=dict(size=10, color=t["axis_color"]),
            linecolor=t["grid_color"], zeroline=False,
        )

    fig.update_layout(**layout_kwargs)
    return fig


def make_marine_figure(
    group: dict,
    marine_df: pd.DataFrame,
    t: dict,
    ensemble_df: Optional[pd.DataFrame] = None,
    ensemble_mode: str = "Raw members",
) -> Optional[go.Figure]:
    """Create a single Plotly figure for one marine variable group."""
    available = [v for v in group["vars"] if v in marine_df.columns]
    if not available:
        return None

    fig = go.Figure()
    now = datetime.now(timezone.utc)

    for i, var in enumerate(available):
        color = group["colors"][i % len(group["colors"])]
        series = marine_df[var]
        fig.add_trace(go.Scatter(
            x=series.index, y=series.values,
            mode="lines",
            name=_label(var),
            line=dict(color=color, width=1.8),
        ))

    # Ensemble member traces – raw members or percentile band
    if ensemble_df is not None:
        _ens_seen: set[str] = set()
        for i, var in enumerate(available):
            base_color = group["colors"][i % len(group["colors"])]
            _add_ensemble_traces(fig.add_trace, ensemble_df, var, base_color, ensemble_mode, _ens_seen)

    fig.add_vline(
        x=now.timestamp() * 1000,
        line_width=1.2, line_dash="dash", line_color=t["now_line"],
        annotation_text="Now", annotation_position="top right",
        annotation_font=dict(color=t["now_line"], size=9),
    )
    fig.update_layout(
        title_text=group["title"],
        title_x=0,
        title_font=dict(size=12, color=t["title_color"], weight=600),
        height=260,
        margin=dict(t=32, b=32, l=48, r=48),
        paper_bgcolor=t["paper_bg"],
        plot_bgcolor=t["plot_bg"],
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(size=10, color=t["text_muted"]),
            bgcolor=t["legend_bg"], borderwidth=0,
        ),
        xaxis=dict(
            showgrid=True, gridcolor=t["grid_color"],
            tickfont=dict(size=10, color=t["axis_color"]),
            linecolor=t["grid_color"], zeroline=False,
        ),
        yaxis=dict(
            showgrid=True, gridcolor=t["grid_color"],
            title=group.get("unit", ""), title_font=dict(size=11),
            tickfont=dict(size=10, color=t["axis_color"]),
            linecolor=t["grid_color"], zeroline=False,
        ),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Ensemble rendering helper
# ---------------------------------------------------------------------------

def _add_ensemble_traces(
    add_fn,                          # callable: trace -> None (wraps fig.add_trace)
    ensemble_df: pd.DataFrame,
    var: str,
    base_color: str,
    ensemble_mode: str,
    legend_seen: set,
) -> None:
    """Add raw-member lines or p10/p50/p90 band traces to a figure via add_fn."""
    members = _ens_cols(ensemble_df, var)
    if not members:
        return
    if ensemble_mode == "Percentiles (p10/p50/p90)":
        arr       = ensemble_df[members].values.astype(float)
        p10_vals  = np.percentile(arr, 10, axis=1)
        p50_vals  = np.percentile(arr, 50, axis=1)
        p90_vals  = np.percentile(arr, 90, axis=1)
        fill_col  = _hex_to_rgba(base_color, 0.18)
        first     = var not in legend_seen
        # lower bound (invisible anchor)
        add_fn(go.Scatter(
            x=ensemble_df.index, y=p10_vals, mode="lines",
            line=dict(color=fill_col, width=0),
            showlegend=False, hoverinfo="skip",
            legendgroup=f"pct_{var}",
        ))
        # upper bound fills back to lower
        add_fn(go.Scatter(
            x=ensemble_df.index, y=p90_vals, mode="lines",
            fill="tonexty", fillcolor=fill_col,
            line=dict(color=fill_col, width=0),
            name=f"{_label(var)} p10\u2013p90",
            legendgroup=f"pct_{var}",
            showlegend=first, hoverinfo="skip",
        ))
        # median
        add_fn(go.Scatter(
            x=ensemble_df.index, y=p50_vals, mode="lines",
            line=dict(color=base_color, width=1.5, dash="dash"),
            name=f"{_label(var)} p50",
            legendgroup=f"pct_{var}",
            showlegend=True,
        ))
    else:
        ens_color = _hex_to_rgba(base_color, 0.12)
        for m_col in members:
            first = var not in legend_seen
            add_fn(go.Scatter(
                x=ensemble_df.index, y=ensemble_df[m_col].values,
                mode="lines",
                name=f"{_label(var)} ensemble",
                line=dict(color=ens_color, width=0.7),
                legendgroup=f"ens_{var}",
                showlegend=first, hoverinfo="skip",
            ))
    legend_seen.add(var)


# ---------------------------------------------------------------------------
# Exceedance figure
# ---------------------------------------------------------------------------

_EXC_COLORS = ["#7c3aed", "#dc2626", "#d97706"]


def make_exceedance_figure(
    var: str,
    thresholds: list[float],
    ensemble_df: pd.DataFrame,
    t: dict,
) -> go.Figure:
    """
    For each timestep plot the fraction of ensemble members that exceed each
    threshold (expressed as a probability 0–100%).
    """
    fig  = go.Figure()
    now  = datetime.now(timezone.utc)
    members = _ens_cols(ensemble_df, var)

    if not members:
        fig.add_annotation(
            text=f"No ensemble data for {_label(var)}",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        )
    else:
        arr       = ensemble_df[members].values.astype(float)  # (N_time, N_members)
        n_members = arr.shape[1]
        for ti, threshold in enumerate(thresholds[:3]):
            prob  = (arr > threshold).sum(axis=1) / n_members * 100
            color = _EXC_COLORS[ti % len(_EXC_COLORS)]
            fig.add_trace(go.Scatter(
                x=ensemble_df.index, y=prob,
                mode="lines",
                name=f"> {threshold:.2g}",
                line=dict(color=color, width=1.8),
            ))

    fig.add_vline(
        x=now.timestamp() * 1000,
        line_width=1.2, line_dash="dash", line_color=t["now_line"],
        annotation_text="Now", annotation_position="top right",
        annotation_font=dict(color=t["now_line"], size=9),
    )
    # 50 % reference
    fig.add_hline(y=50, line_dash="dot", line_color=t["axis_color"],
                  line_width=0.8, opacity=0.5)
    fig.update_layout(
        title_text=f"📊 Exceedance – {_label(var)}",
        title_x=0,
        title_font=dict(size=12, color=t["title_color"], weight=600),
        height=260,
        margin=dict(t=32, b=32, l=48, r=48),
        paper_bgcolor=t["paper_bg"],
        plot_bgcolor=t["plot_bg"],
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(size=10, color=t["text_muted"]),
            bgcolor=t["legend_bg"], borderwidth=0,
            title=dict(text="Threshold"),
        ),
        xaxis=dict(
            showgrid=True, gridcolor=t["grid_color"],
            tickfont=dict(size=10, color=t["axis_color"]),
            linecolor=t["grid_color"], zeroline=False,
        ),
        yaxis=dict(
            showgrid=True, gridcolor=t["grid_color"],
            title="Prob. exceedance (%)", title_font=dict(size=11),
            tickfont=dict(size=10, color=t["axis_color"]),
            linecolor=t["grid_color"], zeroline=False,
            range=[0, 100],
        ),
        hovermode="x unified",
    )
    return fig


def auto_overview(daily_df: pd.DataFrame, is_ocean: bool) -> str:
    """Generate a default weather summary from daily data."""
    lines: list[str] = []
    try:
        codes = daily_df.get("weather_code")
        descs = []
        if codes is not None:
            descs = [om_extract.wmo_description(c) for c in codes if not pd.isna(c)]
        dominant = max(set(descs), key=descs.count) if descs else "Variable"

        tmax = daily_df["temperature_2m_max"] if "temperature_2m_max" in daily_df else None
        tmin = daily_df["temperature_2m_min"] if "temperature_2m_min" in daily_df else None
        rain = daily_df["precipitation_sum"]  if "precipitation_sum"  in daily_df else None
        wind = daily_df["wind_speed_10m_max"] if "wind_speed_10m_max" in daily_df else None
        uv   = daily_df["uv_index_max"]       if "uv_index_max"       in daily_df else None

        lines.append(f"Conditions: {dominant} expected over the forecast period.")

        if tmax is not None and tmin is not None:
            lines.append(
                f"Temperatures range from {tmin.min():.0f}°C (min) to {tmax.max():.0f}°C (max)."
            )
        if rain is not None:
            total = rain.sum()
            lines.append(f"Total accumulated precipitation: {total:.1f} mm over 7 days.")
        if wind is not None:
            lines.append(f"Peak wind speed: {wind.max():.0f} km/h.")
        if uv is not None:
            lines.append(f"Maximum UV index: {uv.max():.0f}.")
        if is_ocean:
            lines.append(
                "This location is coastal or over open ocean – marine / oceanographic data is available below."
            )
    except Exception:
        lines = ["Unable to auto-generate summary. Please add your own overview above."]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Cached data fetchers
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_hourly(lat: float, lon: float, tz: str) -> pd.DataFrame:
    return om_extract.get_hourly_forecast(lat, lon, tz)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_daily(lat: float, lon: float, tz: str) -> pd.DataFrame:
    return om_extract.get_daily_forecast(lat, lon, tz)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_marine(lat: float, lon: float, tz: str) -> Optional[pd.DataFrame]:
    return om_extract.get_marine_forecast(lat, lon, tz)


@st.cache_data(ttl=3600, show_spinner=False)
def check_ocean(lat: float, lon: float) -> bool:
    return om_extract.is_ocean_location(lat, lon)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ensemble(lat: float, lon: float, tz: str) -> Optional[pd.DataFrame]:
    try:
        return om_extract.get_ensemble_forecast(lat, lon, tz)
    except RuntimeError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "sel_lat": None,
        "sel_lon": None,
        "location_name": "",
        "overview_text": "",
        "map_center": [20.0, 0.0],
        "map_zoom": 2,
        "theme": "Light",
        "exceedance_defs": [],
        "exc_next_id": 0,
        "forecast_name": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # Seed per-panel toggle/order keys on first run
    _seed_panel_state()


def _seed_panel_state(reset: bool = False) -> None:
    """Initialise (or reset) the per-panel show/order keys in session_state."""
    default_df = _default_panel_config()
    for i, row in default_df.iterrows():
        sk = f"panel_show_{i}"
        ok = f"panel_order_{i}"
        if reset or sk not in st.session_state:
            st.session_state[sk] = bool(row["Show"])
        if reset or ok not in st.session_state:
            st.session_state[ok] = int(row["Order"])


_init_state()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar – controls & location picker
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        "<div style='font-size:1.3rem;font-weight:700;margin-bottom:.2rem;'>🌧️ Droplet</div>"
        "<div style='font-size:.8rem;opacity:.7;margin-bottom:1rem;'>Global weather forecasts</div>",
        unsafe_allow_html=True,
    )

    chosen_theme = st.radio(
        "Theme", _THEME_OPTIONS,
        index=_THEME_OPTIONS.index(st.session_state["theme"]),
        horizontal=True,
    )
    if chosen_theme != st.session_state["theme"]:
        st.session_state["theme"] = chosen_theme
        st.rerun()
    _T = THEME_LIGHT if st.session_state["theme"] == "Light" else THEME_DARK
    # Re-inject CSS now the sidebar has rendered
    st.markdown(_build_css(_T), unsafe_allow_html=True)
    st.divider()

    # Manual lat/lon entry as an alternative to clicking the map
    st.markdown("<div style='font-size:.85rem;font-weight:600;margin-bottom:.3rem;'>Location</div>",
                unsafe_allow_html=True)


    lat_input = st.number_input(
        "Latitude", min_value=-90.0, max_value=90.0,
        value=float(st.session_state["sel_lat"]) if st.session_state["sel_lat"] else -33.87,
        step=0.01, format="%.4f",
    )
    lon_input = st.number_input(
        "Longitude", min_value=-180.0, max_value=180.0,
        value=float(st.session_state["sel_lon"]) if st.session_state["sel_lon"] else 151.21,
        step=0.01, format="%.4f",
    )
    loc_name_input = st.text_input(
        "Location name (optional)",
        value=st.session_state["location_name"] or "",
        placeholder="e.g. Sydney, Australia",
    )
    forecast_name_input = st.text_input(
        "Forecast name (optional)",
        value=st.session_state["forecast_name"] or "",
        placeholder="e.g. East Coast Swell Event",
        help="Used as the filename when exporting HTML or PDF.",
        key="forecast_name_widget",
    )
    st.session_state["forecast_name"] = forecast_name_input

    if st.button("📍 Load forecast", use_container_width=True, type="primary"):
        st.session_state["sel_lat"] = lat_input
        st.session_state["sel_lon"] = lon_input
        st.session_state["location_name"] = loc_name_input or f"{lat_input:.4f}°, {lon_input:.4f}°"
        st.session_state["overview_text"] = ""

    st.divider()

    TIMEZONES = [
        "UTC", "Australia/Sydney", "Australia/Brisbane", "Australia/Perth",
        "Australia/Adelaide", "America/New_York", "America/Los_Angeles",
        "America/Chicago", "Europe/London", "Europe/Paris", "Asia/Tokyo",
        "Asia/Singapore", "Pacific/Auckland",
    ]
    selected_tz = st.selectbox("Timezone", TIMEZONES, index=0)
    st.divider()
    show_marine_toggle = st.checkbox("Show marine data (if available)", value=True)
    show_ensemble      = st.checkbox(
        "Show ensemble spread", value=False,
        help="Overlay ECMWF IFS ensemble member lines (~51 members) for supported atmospheric variables.",
    )
    ensemble_mode = "Raw members"
    if show_ensemble:
        ensemble_mode = st.radio(
            "Ensemble display",
            ["Raw members", "Percentiles (p10/p50/p90)"],
            horizontal=True,
            key="ensemble_mode_radio",
            label_visibility="collapsed",
        )
    st.divider()

    with st.expander("⚙️ Plot panels", expanded=False):
        st.caption("Toggle panels on/off and set **Order** to control display sequence.")
        default_df = _default_panel_config()
        _col_hdr = st.columns([1, 2, 5])
        _col_hdr[0].markdown("**Show**")
        _col_hdr[1].markdown("**Order**")
        _col_hdr[2].markdown("**Panel**")
        for i, row in default_df.iterrows():
            sk = f"panel_show_{i}"
            ok = f"panel_order_{i}"
            badge = "<span style='color:#0f766e;font-size:.7rem;'>\u25a0</span>" if row["Type"] == "Marine" \
                    else "<span style='color:#1d4ed8;font-size:.7rem;'>\u25a0</span>"
            c1, c2, c3 = st.columns([1, 2, 5])
            with c1:
                st.checkbox("​", key=sk, label_visibility="collapsed")
            with c2:
                st.number_input("​", key=ok, min_value=1, max_value=99, step=1,
                                label_visibility="collapsed")
            with c3:
                # Strip emoji prefix so the line isn't too wide
                short = row["Panel"].split(" ", 1)[-1] if " " in row["Panel"] else row["Panel"]
                st.markdown(
                    f"<div style='padding-top:.35rem;font-size:.8rem;line-height:1.2;'>"
                    f"{badge} {short}</div>",
                    unsafe_allow_html=True,
                )
        if st.button("↩️ Reset to defaults", use_container_width=True):
            _seed_panel_state(reset=True)
            st.rerun()
        # Exceedance panels – show/order controls alongside fixed panels
        exc_defs = st.session_state.get("exceedance_defs", [])
        if exc_defs:
            st.markdown(
                "<div style='font-size:.8rem;font-weight:600;margin:.6rem 0 .2rem;color:#7c3aed;'>"
                "📊 Exceedance panels</div>",
                unsafe_allow_html=True,
            )
            for exc in exc_defs:
                eid     = exc["id"]
                sk, ok  = f"exc_show_{eid}", f"exc_order_{eid}"
                thr_str = ", ".join(f"{th:.2g}" for th in exc["thresholds"])
                ec1, ec2, ec3 = st.columns([1, 2, 5])
                with ec1:
                    st.checkbox("​", key=sk, label_visibility="collapsed")
                with ec2:
                    st.number_input("​", key=ok, min_value=1, max_value=99, step=1,
                                    label_visibility="collapsed")
                with ec3:
                    st.markdown(
                        f"<div style='padding-top:.35rem;font-size:.8rem;line-height:1.2;'>"
                        f"<span style='color:#7c3aed;'>■</span> Exc: {_label(exc['var'])} &gt; {thr_str}</div>",
                        unsafe_allow_html=True,
                    )

    with st.expander("📊 Exceedance plots", expanded=False):
        st.caption(
            "For each forecast timestep, shows the fraction of ensemble members exceeding a threshold. "
            "Requires **Show ensemble spread** to be enabled."
        )
        with st.form("exc_form", clear_on_submit=True):
            exc_var = st.selectbox(
                "Variable",
                options=om_extract.ENSEMBLE_VARS,
                format_func=_label,
            )
            tc1, tc2, tc3 = st.columns(3)
            thr1_s = tc1.text_input("Threshold 1", placeholder="e.g. 25.0")
            thr2_s = tc2.text_input("Threshold 2", placeholder="optional")
            thr3_s = tc3.text_input("Threshold 3", placeholder="optional")
            submitted = st.form_submit_button("➕ Add exceedance plot", use_container_width=True)
            if submitted:
                thresholds: list[float] = []
                ok_flag = True
                for ts in [thr1_s, thr2_s, thr3_s]:
                    ts = ts.strip()
                    if ts:
                        try:
                            thresholds.append(float(ts))
                        except ValueError:
                            st.error(f"Invalid threshold: {ts!r}")
                            ok_flag = False
                if ok_flag:
                    if not thresholds:
                        st.warning("Enter at least one threshold value.")
                    else:
                        eid = st.session_state["exc_next_id"]
                        n_ex = len(st.session_state["exceedance_defs"])
                        st.session_state["exceedance_defs"].append(
                            {"id": eid, "var": exc_var, "thresholds": thresholds}
                        )
                        st.session_state[f"exc_show_{eid}"]  = True
                        st.session_state[f"exc_order_{eid}"] = len(_default_panel_config()) + n_ex + 1
                        st.session_state["exc_next_id"] += 1
        # List existing exceedance definitions with remove buttons
        for exc in list(st.session_state.get("exceedance_defs", [])):
            eid     = exc["id"]
            thr_str = ", ".join(f"{th:.2g}" for th in exc["thresholds"])
            cl, cr  = st.columns([5, 1])
            cl.markdown(f"**{_label(exc['var'])}** &gt; {thr_str}")
            if cr.button("✕", key=f"exc_rm_{eid}"):
                st.session_state["exceedance_defs"] = [
                    e for e in st.session_state["exceedance_defs"] if e["id"] != eid
                ]
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main content
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<div class='brand-header'>"
    "<h1>🌧️ Droplet</h1>"
    "<p>Select a location on the map or enter coordinates in the sidebar, then click <b>Load forecast</b>.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ── Map ──────────────────────────────────────────────────────────────────────

st.markdown("<div class='section-card'><div class='section-title'>📍 Select Location</div>",
            unsafe_allow_html=True)

map_center = (
    [st.session_state["sel_lat"], st.session_state["sel_lon"]]
    if st.session_state["sel_lat"] is not None
    else st.session_state["map_center"]
)
zoom = 7 if st.session_state["sel_lat"] is not None else st.session_state["map_zoom"]

m = folium.Map(location=map_center, zoom_start=zoom, tiles="CartoDB Positron", control_scale=True)

# Draw a click-info popup using JS
folium.LatLngPopup().add_to(m)

# Show existing selection marker
if st.session_state["sel_lat"] is not None:
    folium.Marker(
        location=[st.session_state["sel_lat"], st.session_state["sel_lon"]],
        popup=(
            f"<b>{st.session_state['location_name']}</b><br>"
            f"Lat: {st.session_state['sel_lat']:.4f}°<br>"
            f"Lon: {st.session_state['sel_lon']:.4f}°"
        ),
        tooltip=st.session_state["location_name"],
        icon=folium.Icon(color="blue", icon="cloud", prefix="fa"),
    ).add_to(m)

map_result = st_folium(m, height=360, use_container_width=True, returned_objects=["last_clicked"])

# Capture map click → update sidebar lat/lon inputs and trigger a rerun
if map_result and map_result.get("last_clicked"):
    clicked = map_result["last_clicked"]
    new_lat = round(clicked["lat"], 4)
    new_lon = round(clicked["lng"], 4)
    if new_lat != st.session_state.get("sel_lat") or new_lon != st.session_state.get("sel_lon"):
        st.session_state["sel_lat"] = new_lat
        st.session_state["sel_lon"] = new_lon
        st.session_state["location_name"] = f"{new_lat:.4f}°, {new_lon:.4f}°"
        st.session_state["overview_text"] = ""
        st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

# ── Guard: nothing selected yet ───────────────────────────────────────────────

if st.session_state["sel_lat"] is None:
    st.info("⬆️ Click anywhere on the map above, or enter coordinates in the sidebar and press **Load forecast**.")
    st.stop()


# ── Resolve current selection ─────────────────────────────────────────────────

LAT: float = float(st.session_state["sel_lat"])
LON: float = float(st.session_state["sel_lon"])
LOC: str   = st.session_state["location_name"] or f"{LAT:.4f}°, {LON:.4f}°"

# Build a filesystem-safe stem for export filenames
_fname_raw   = st.session_state.get("forecast_name", "").strip() or LOC
EXPORT_STEM  = re.sub(r"[^\w\-]", "_", _fname_raw).strip("_")


# ── Data loading ──────────────────────────────────────────────────────────────

with st.spinner("Fetching forecast data from Open-Meteo…"):
    try:
        hourly_df = fetch_hourly(LAT, LON, selected_tz)
        daily_df  = fetch_daily(LAT, LON, selected_tz)
    except RuntimeError as err:
        st.error(f"Failed to retrieve forecast data: {err}")
        st.stop()

    is_ocean = check_ocean(LAT, LON) if show_marine_toggle else False
    marine_df:   Optional[pd.DataFrame] = fetch_marine(LAT, LON, selected_tz) if is_ocean else None
    ensemble_df: Optional[pd.DataFrame] = fetch_ensemble(LAT, LON, selected_tz) if show_ensemble else None
    if show_ensemble and ensemble_df is None:
        st.warning("Ensemble data unavailable for this location — deterministic forecast shown only.")


# ─────────────────────────────────────────────────────────────────────────────
# Build section: Overview text box
# ─────────────────────────────────────────────────────────────────────────────

ocean_badge = "<span class='ocean-badge'>🌊 Marine data available</span>" if is_ocean else ""

st.markdown(
    f"<div class='section-card'>"
    f"<div class='section-title'>📋 Forecast Overview – {LOC}{ocean_badge}</div>",
    unsafe_allow_html=True,
)

# Auto-generate if empty
if not st.session_state["overview_text"]:
    st.session_state["overview_text"] = auto_overview(daily_df, is_ocean)

new_text = st.text_area(
    "Weather summary (edit freely):",
    value=st.session_state["overview_text"],
    height=130,
    key=f"ovv_{LAT}_{LON}",
    label_visibility="collapsed",
)
st.session_state["overview_text"] = new_text

st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Build section: Daily summary
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div class='section-card'><div class='section-title'>📅 Daily Summary</div>",
            unsafe_allow_html=True)

# Key metrics row (today)
today = daily_df.iloc[0] if not daily_df.empty else None
if today is not None:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    def _metric(col, label: str, value, unit: str):
        col.metric(label, f"{value:.1f} {unit}" if isinstance(value, (int, float)) and not pd.isna(value) else "–")

    _metric(c1, "🌡️ Max Temp",      today.get("temperature_2m_max", float("nan")), "°C")
    _metric(c2, "🌡️ Min Temp",      today.get("temperature_2m_min", float("nan")), "°C")
    _metric(c3, "🌧️ Rain",          today.get("precipitation_sum",  float("nan")), "mm")
    _metric(c4, "💨 Max Wind",       today.get("wind_speed_10m_max", float("nan")), "km/h")
    _metric(c5, "☀️ UV Index",       today.get("uv_index_max",       float("nan")), "")
    # sunrise / sunset
    sr = today.get("sunrise",  "–")
    ss = today.get("sunset",   "–")
    c6.metric("🌅 Sunrise / Sunset",
              f"{str(sr)[11:16] if len(str(sr)) > 10 else str(sr)} / {str(ss)[11:16] if len(str(ss)) > 10 else str(ss)}")

st.markdown("<br>", unsafe_allow_html=True)

# Full daily table
display_daily = daily_df.copy()
# Format weather codes
if "weather_code" in display_daily.columns:
    display_daily["weather_code"] = display_daily["weather_code"].apply(om_extract.wmo_description)
# Format sunrise/sunset to HH:MM
for col in ["sunrise", "sunset"]:
    if col in display_daily.columns:
        display_daily[col] = display_daily[col].astype(str).str[11:16]
# Rename columns for display
rename_map = {k: v["label"] for k, v in DAILY_UNITS.items() if k in display_daily.columns}
display_daily = display_daily.rename(columns=rename_map)
display_daily.index = display_daily.index.strftime("%a %d %b")

# Transpose: dates as columns
transposed = display_daily.T
st.dataframe(
    transposed.style.format(
        {c: lambda x: f"{x:.1f}" if isinstance(x, float) else x for c in transposed.columns},
        na_rep="–",
    ).set_properties(**{"text-align": "center"}),
    use_container_width=True,
    height=min(40 + 30 * len(transposed), 600),
)

st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Build section: Combined time series plots (user-configured order)
# ─────────────────────────────────────────────────────────────────────────────

# Resolve active panel list – read per-panel keys seeded in session_state
_default_df = _default_panel_config()
_panel_rows = [
    {
        "Show":  st.session_state.get(f"panel_show_{i}", True),
        "Order": st.session_state.get(f"panel_order_{i}", int(row["Order"])),
        "Panel": row["Panel"],
        "Type":  row["Type"],
    }
    for i, row in _default_df.iterrows()
]
for _exc in st.session_state.get("exceedance_defs", []):
    _eid = _exc["id"]
    _panel_rows.append({
        "Show":  st.session_state.get(f"exc_show_{_eid}", True),
        "Order": st.session_state.get(f"exc_order_{_eid}", 99),
        "Panel": f"__exc_{_eid}__",
        "Type":  "Exceedance",
    })
active_panels = (
    pd.DataFrame(_panel_rows)
    .pipe(lambda df: df[df["Show"]])
    .sort_values("Order")
    .reset_index(drop=True)
)

has_marine_panels = any(row["Type"] == "Marine" for _, row in active_panels.iterrows())

if is_ocean and not show_marine_toggle and has_marine_panels:
    st.info("🌊 Marine data is available for this location – enable it in the sidebar to show marine panels.")

st.markdown(
    "<div class='section-card'><div class='section-title'>📈 Forecast Time Series</div>",
    unsafe_allow_html=True,
)

atm_figs:    list[go.Figure] = []
marine_figs: list[go.Figure] = []

_TYPE_BADGE = {
    "Atmospheric": "<span style='font-size:.7rem;font-weight:600;background:#dbeafe;"
                   "color:#1d4ed8;border-radius:4px;padding:.1rem .45rem;"
                   "margin-left:.4rem;vertical-align:middle;'>ATM</span>",
    "Marine":      "<span style='font-size:.7rem;font-weight:600;background:#ccfbf1;"
                   "color:#0f766e;border-radius:4px;padding:.1rem .45rem;"
                   "margin-left:.4rem;vertical-align:middle;'>MARINE</span>",
    "Exceedance":  "<span style='font-size:.7rem;font-weight:600;background:#ede9fe;"
                   "color:#7c3aed;border-radius:4px;padding:.1rem .45rem;"
                   "margin-left:.4rem;vertical-align:middle;'>EXC</span>",
}

for _, row in active_panels.iterrows():
    panel_title  = row["Panel"]
    panel_type   = row["Type"]
    display_title = panel_title
    fig: Optional[go.Figure] = None

    if panel_type == "Marine":
        if not (is_ocean and marine_df is not None and show_marine_toggle):
            continue
        group = _MARINE_GROUP_MAP.get(panel_title)
        if group is None:
            continue
        fig = make_marine_figure(group, marine_df, _T,
                                 ensemble_df=ensemble_df, ensemble_mode=ensemble_mode)
        if fig is None:
            continue
        marine_figs.append(fig)

    elif panel_type == "Exceedance":
        try:
            eid = int(panel_title.replace("__exc_", "").replace("__", ""))
        except ValueError:
            continue
        exc_def = next(
            (e for e in st.session_state.get("exceedance_defs", []) if e["id"] == eid), None
        )
        if exc_def is None:
            continue
        if ensemble_df is None:
            st.info(
                f"ℹ️ Exceedance plot for **{_label(exc_def['var'])}** requires "
                "**Show ensemble spread** to be enabled in the sidebar."
            )
            continue
        fig = make_exceedance_figure(exc_def["var"], exc_def["thresholds"], ensemble_df, _T)
        thr_str = ", ".join(f"{th:.2g}" for th in exc_def["thresholds"])
        display_title = f"📊 Exceedance – {_label(exc_def['var'])} &gt; {thr_str}"
        atm_figs.append(fig)

    else:  # Atmospheric
        group = _ATM_GROUP_MAP.get(panel_title)
        if group is None:
            continue
        fig = make_atm_figure(group, hourly_df, _T,
                              ensemble_df=ensemble_df, ensemble_mode=ensemble_mode)
        atm_figs.append(fig)

    if fig is None:
        continue

    # Render a thin label above each chart so users know the panel type
    st.markdown(
        f"<div style='font-size:.78rem;color:#64748b;margin-bottom:-.4rem;'>"
        f"{display_title}{_TYPE_BADGE[panel_type]}</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Export section
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div class='section-card'><div class='section-title'>📤 Export Forecast Report</div>",
            unsafe_allow_html=True)

exp_col1, exp_col2, exp_col3 = st.columns([1, 1, 3])

with exp_col1:
    if st.button("⬇️ Download HTML", use_container_width=True):
        with st.spinner("Building HTML report…"):
            try:
                html_str = export_utils.export_html(
                    location_name=LOC,
                    lat=LAT,
                    lon=LON,
                    overview_text=st.session_state["overview_text"],
                    daily_df=daily_df,
                    daily_units=DAILY_UNITS,
                    atm_figs=atm_figs,
                    marine_figs=marine_figs if marine_figs else None,
                )
                fname = f"droplet_{EXPORT_STEM}_{datetime.utcnow().strftime('%Y%m%d')}.html"
                st.download_button(
                    label="📄 Click to save HTML",
                    data=html_str.encode("utf-8"),
                    file_name=fname,
                    mime="text/html",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"HTML export failed: {e}")

with exp_col2:
    if st.button("⬇️ Download PDF", use_container_width=True):
        with st.spinner("Rendering PDF…"):
            try:
                import reportlab  # noqa: F401
            except ImportError:
                st.warning("PDF export requires `reportlab`.\n\n```\npip install reportlab\n```")
                st.stop()

            try:
                pdf_bytes = export_utils.export_pdf(
                    location_name=LOC,
                    lat=LAT,
                    lon=LON,
                    overview_text=st.session_state["overview_text"],
                    daily_df=daily_df,
                    daily_units=DAILY_UNITS,
                    atm_figs=atm_figs,
                    marine_figs=marine_figs if marine_figs else None,
                )
                fname = f"droplet_{EXPORT_STEM}_{datetime.utcnow().strftime('%Y%m%d')}.pdf"
                st.download_button(
                    label="📄 Click to save PDF",
                    data=pdf_bytes,
                    file_name=fname,
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"PDF export failed: {e}")

with exp_col3:
    st.caption(
        "HTML export is self-contained with interactive charts (requires internet for Plotly CDN). "
        "PDF export renders charts via matplotlib + ReportLab — no browser or system dependencies required."
    )

st.markdown("</div>", unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='text-align:center;font-size:.8rem;color:#aaa;padding:1rem 0 .5rem;'>"
    "Droplet &bull; Powered by <a href='https://open-meteo.com/' style='color:#1a6ebd;'>Open-Meteo</a> "
    "(free, open-source weather API) &bull; No API key required"
    "</div>",
    unsafe_allow_html=True,
)

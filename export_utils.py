"""
Export utilities for Droplet – generates self-contained HTML and PDF reports.

HTML export uses Plotly's built-in to_html with full_html=False so every
chart is embedded as a <div> in one page.

PDF export uses ReportLab (Platypus) + matplotlib to render charts as PNG
images embedded in a structured PDF document.
No Chromium / kaleido / fpdf2 dependency required.
"""

from __future__ import annotations

import io
import base64
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, must be set before pyplot import
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import plotly.graph_objs as go
import plotly.io as pio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Matplotlib colour cycle used when a trace colour can't be parsed
_MPL_CYCLE = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def _plotly_color(trace, idx: int) -> str:
    """Best-effort extraction of a trace line/marker colour."""
    try:
        c = trace.line.color
        if c:
            return c
    except AttributeError:
        pass
    try:
        c = trace.marker.color
        if c and isinstance(c, str):
            return c
    except AttributeError:
        pass
    return _MPL_CYCLE[idx % len(_MPL_CYCLE)]


def _fig_to_png_b64(fig: go.Figure, width: int = 1200, height: int = 400) -> str:
    """
    Render a Plotly figure to PNG using matplotlib (no kaleido / Chromium needed).
    Traces are read from fig.data; shapes are used for the 'Now' vline.
    """
    dpi = 120
    fig_w = width  / dpi
    fig_h = height / dpi

    # Detect whether any trace uses a secondary y-axis
    has_y2 = any(getattr(t, "yaxis", "y") == "y2" for t in fig.data)

    mpl_fig, ax1 = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax2 = ax1.twinx() if has_y2 else None

    # Style
    mpl_fig.patch.set_facecolor("white")
    ax1.set_facecolor("white")
    ax1.grid(True, color="#e2e8f0", linewidth=0.6, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.tick_params(labelsize=8)
    if ax2:
        ax2.spines[["top"]].set_visible(False)
        ax2.tick_params(labelsize=8)

    for idx, trace in enumerate(fig.data):
        x = list(trace.x) if trace.x is not None else []
        y = list(trace.y) if trace.y is not None else []
        if not x or not y:
            continue

        color  = _plotly_color(trace, idx)
        label  = trace.name or ""
        on_y2  = getattr(trace, "yaxis", "y") == "y2"
        ax     = ax2 if (on_y2 and ax2) else ax1
        dash   = getattr(getattr(trace, "line", None), "dash", None)
        ls     = {"dot": ":", "dash": "--", "longdash": "--",
                  "dashdot": "-.", "longdashdot": "-."}  .get(dash, "-")

        if isinstance(trace, go.Bar):
            ax.bar(x, y, label=label, color=color, alpha=0.75, zorder=2,
                   width=0.035)  # fractional day width
        else:
            ax.plot(x, y, label=label, color=color, linewidth=1.5,
                    linestyle=ls, zorder=3)

    # y-axis labels from layout
    try:
        ax1.set_ylabel(fig.layout.yaxis.title.text or "", fontsize=8)
    except Exception:
        pass
    if ax2:
        try:
            ax2.set_ylabel(fig.layout.yaxis2.title.text or "", fontsize=8,
                           color="#38bdf8")
            ax2.tick_params(colors="#38bdf8")
            if fig.layout.yaxis2.range:
                ax2.set_ylim(fig.layout.yaxis2.range)
        except Exception:
            pass

    # Title
    try:
        title = fig.layout.title.text or ""
        # Strip emoji (characters outside latin-1)
        title = title.encode("ascii", "ignore").decode()
        ax1.set_title(title.strip(), fontsize=10, loc="left", fontweight="semibold",
                      color="#1e293b", pad=4)
    except Exception:
        pass

    # 'Now' vline from shapes
    for shape in (fig.layout.shapes or []):
        try:
            if shape.type == "line" and shape.x0 == shape.x1:
                import pandas as _pd
                ax1.axvline(x=_pd.Timestamp(shape.x0), color="#ef4444",
                            linewidth=1, linestyle="--", alpha=0.6, zorder=4)
        except Exception:
            pass

    # x-axis date formatting
    try:
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax1.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        mpl_fig.autofmt_xdate(rotation=30, ha="right")
    except Exception:
        pass

    # Legend
    handles, labels = ax1.get_legend_handles_labels()
    if ax2:
        h2, l2 = ax2.get_legend_handles_labels()
        handles += h2
        labels  += l2
    if handles:
        ax1.legend(handles, labels, fontsize=7.5, loc="upper right",
                   framealpha=0.85, edgecolor="#e2e8f0")

    mpl_fig.tight_layout(pad=0.6)
    buf = io.BytesIO()
    mpl_fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(mpl_fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _fig_to_html_div(fig: go.Figure) -> str:
    """Return a Plotly figure as a self-contained HTML div (no extra JS)."""
    return pio.to_html(
        fig, full_html=False, include_plotlyjs=False, config={"displayModeBar": False}
    )


def _daily_table_html(daily_df: pd.DataFrame, units: dict) -> str:
    """Build an HTML table from the daily summary DataFrame."""
    rows = []
    for col in daily_df.columns:
        label = units.get(col, {}).get("label", col.replace("_", " ").title())
        unit = units.get(col, {}).get("unit", "")
        for date, val in daily_df[col].items():
            if pd.isna(val):
                continue
            try:
                val_str = f"{val:.1f} {unit}".strip() if isinstance(val, float) else str(val)
            except Exception:
                val_str = str(val)
            rows.append((date.strftime("%a %d %b"), label, val_str))

    # Pivot so dates are columns
    pivot: dict[str, dict[str, str]] = {}
    for date_str, label, val_str in rows:
        pivot.setdefault(label, {})[date_str] = val_str

    dates = sorted({r[0] for r in rows})
    thead = "<tr><th>Variable</th>" + "".join(f"<th>{d}</th>" for d in dates) + "</tr>"
    tbody = ""
    for label, date_vals in pivot.items():
        cells = "".join(f"<td>{date_vals.get(d, '–')}</td>" for d in dates)
        tbody += f"<tr><td><b>{label}</b></td>{cells}</tr>"

    return f"<table class='summary-table'><thead>{thead}</thead><tbody>{tbody}</tbody></table>"


# ---------------------------------------------------------------------------
# HTML export
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Droplet – {title}</title>
<script src="https://cdn.plot.ly/plotly-2.30.0.min.js"></script>
<style>
  body {{ font-family: 'Segoe UI', Helvetica, Arial, sans-serif;
          background: #f4f7fb; color: #222; margin: 0; padding: 0; }}
  header {{ background: #1a6ebd; color: white; padding: 1.2rem 2rem; }}
  header h1 {{ margin: 0; font-size: 1.8rem; }}
  header p {{ margin: 0.25rem 0 0; font-size: 0.9rem; opacity: 0.85; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 1.5rem; }}
  .card {{ background: white; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,.1);
           padding: 1.2rem 1.5rem; margin-bottom: 1.5rem; }}
  .card h2 {{ font-size: 1.1rem; color: #1a6ebd; margin-top: 0; border-bottom: 1px solid #e0e8f0; padding-bottom: .4rem; }}
  .overview-text {{ white-space: pre-wrap; font-size: 0.95rem; line-height: 1.6; color: #333; }}
  .summary-table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; margin-top: .5rem; }}
  .summary-table th, .summary-table td {{ border: 1px solid #d0d8e8; padding: .45rem .7rem; text-align: center; }}
  .summary-table th {{ background: #e8f0fb; color: #1a6ebd; }}
  .summary-table tr:nth-child(even) {{ background: #f9fbff; }}
  footer {{ text-align: center; font-size: 0.8rem; color: #888; padding: 1rem; }}
</style>
</head>
<body>
<header>
  <h1>&#127783; Droplet – Weather Forecast</h1>
  <p>{subtitle}</p>
</header>
<div class="container">
  <div class="card">
    <h2>Overview</h2>
    <div class="overview-text">{overview_text}</div>
  </div>

  <div class="card">
    <h2>Daily Summary</h2>
    {daily_table}
  </div>

  <div class="card">
    <h2>Atmospheric Forecast</h2>
    {atm_charts}
  </div>

  {marine_section}
</div>
<footer>Generated by Droplet &bull; {generated_at}</footer>
</body>
</html>
"""

_MARINE_SECTION_TEMPLATE = """\
<div class="card">
  <h2>🌊 Marine Forecast</h2>
  {marine_charts}
</div>
"""


def export_html(
    location_name: str,
    lat: float,
    lon: float,
    overview_text: str,
    daily_df: pd.DataFrame,
    daily_units: dict,
    atm_figs: list[go.Figure],
    marine_figs: Optional[list[go.Figure]] = None,
) -> str:
    """
    Assemble everything into a self-contained HTML string.

    Parameters
    ----------
    location_name : human-readable name for the location
    lat, lon      : coordinates
    overview_text : user's written weather summary
    daily_df      : daily summary DataFrame (formatted labels as index or columns)
    daily_units   : dict mapping column -> {label, unit}
    atm_figs      : list of atmospheric Plotly figures
    marine_figs   : list of marine Plotly figures (or None)
    """
    subtitle = f"{location_name} | {lat:.4f}°, {lon:.4f}° | Forecast generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"

    daily_table = _daily_table_html(daily_df, daily_units)

    atm_charts = "\n".join(_fig_to_html_div(f) for f in atm_figs)

    marine_section = ""
    if marine_figs:
        marine_charts = "\n".join(_fig_to_html_div(f) for f in marine_figs)
        marine_section = _MARINE_SECTION_TEMPLATE.format(marine_charts=marine_charts)

    html = _HTML_TEMPLATE.format(
        title=location_name,
        subtitle=subtitle,
        overview_text=overview_text or "(No overview provided)",
        daily_table=daily_table,
        atm_charts=atm_charts,
        marine_section=marine_section,
        generated_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    )
    return html


# ---------------------------------------------------------------------------
# PDF export  (ReportLab + matplotlib)
# ---------------------------------------------------------------------------

# Characters that standard PDF fonts cannot encode → ASCII substitutions
_UNICODE_SUBS: list[tuple[str, str]] = [
    ("\u2013", "-"),   # en dash
    ("\u2014", "-"),   # em dash
    ("\u2018", "'"),   # left single quote
    ("\u2019", "'"),   # right single quote
    ("\u201c", '"'),   # left double quote
    ("\u201d", '"'),   # right double quote
    ("\u2026", "..."), # ellipsis
    ("\u00b0", "deg"), # degree sign  (Helvetica has it but guard anyway)
    ("\u00b2", "2"),   # superscript 2
    ("\u2014", "-"),   # em dash (duplicate guard)
    ("\u00e9", "e"),   # é
    ("\u00e8", "e"),   # è
    ("\u00e0", "a"),   # à
    ("\u00fc", "u"),   # ü
    ("\u00f6", "o"),   # ö
    ("\u00e4", "a"),   # ä
    # Emoji / misc symbols – strip entirely
    ("\U0001f321", ""),  # thermometer
    ("\U0001f327", ""),  # cloud with rain
    ("\U0001f32a", ""),  # tornado
    ("\u2600", ""),      # sun
    ("\u2601", ""),      # cloud
    ("\u23f1", ""),      # stopwatch
    ("\U0001f9ed", ""),  # compass
    ("\U0001f30a", ""),  # wave
    ("\U0001f4a8", ""),  # wind
    ("\U0001f31e", ""),  # sun with face
    ("\U0001f305", ""),  # sunrise
]


def _pdf_safe(text: str) -> str:
    """Replace Unicode characters unsupported by Helvetica with ASCII equivalents."""
    for src, dst in _UNICODE_SUBS:
        text = text.replace(src, dst)
    # Final fallback: encode to latin-1, replacing anything still unmappable
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_pdf(
    location_name: str,
    lat: float,
    lon: float,
    overview_text: str,
    daily_df: pd.DataFrame,
    daily_units: dict,
    atm_figs: list[go.Figure],
    marine_figs: Optional[list[go.Figure]] = None,
) -> bytes:
    """
    Generate a PDF report and return its bytes.

    Requires: reportlab  (pip install reportlab)
              matplotlib (pip install matplotlib)  – for chart rendering
    """
    try:
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Image,
            Table, TableStyle, PageBreak, HRFlowable,
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.lib.colors import HexColor, white
    except ImportError as exc:
        raise ImportError("reportlab is required for PDF export: pip install reportlab") from exc

    BLUE       = HexColor("#1a6ebd")
    LIGHT_BLUE = HexColor("#e8f0fb")
    RULE_COLOR = HexColor("#c8d7f0")
    GREY       = HexColor("#646464")
    ROW_ALT    = HexColor("#f9fbff")
    ERR_RED    = HexColor("#a00000")

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DropTitle", parent=styles["Heading1"],
        fontSize=13, textColor=BLUE, spaceAfter=2, spaceBefore=0,
    )
    h2_style = ParagraphStyle(
        "DropH2", parent=styles["Heading2"],
        fontSize=11, textColor=BLUE, spaceBefore=10, spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "DropBody", parent=styles["Normal"],
        fontSize=10, leading=15, spaceAfter=4,
    )
    small_style = ParagraphStyle(
        "DropSmall", parent=styles["Normal"],
        fontSize=8, textColor=GREY, spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "DropCell", parent=styles["Normal"],
        fontSize=8, leading=10,
    )
    err_style = ParagraphStyle(
        "DropErr", parent=styles["Normal"],
        fontSize=9, textColor=ERR_RED,
    )

    buf = io.BytesIO()

    # -- Header / footer drawn on every page via canvas callback --
    def _on_page(canvas, doc):
        canvas.saveState()
        # Blue header bar
        canvas.setFillColor(BLUE)
        canvas.rect(0, A4[1] - 1.4 * cm, A4[0], 1.4 * cm, fill=1, stroke=0)
        canvas.setFillColor(white)
        canvas.setFont("Helvetica-Bold", 11)
        canvas.drawString(1.5 * cm, A4[1] - 1.0 * cm,
                          "Droplet \u2013 Weather Forecast Report")
        # Footer page number
        canvas.setFillColor(GREY)
        canvas.setFont("Helvetica-Oblique", 8)
        canvas.drawCentredString(
            A4[0] / 2, 0.6 * cm,
            f"Generated by Droplet  |  Page {doc.page}",
        )
        canvas.restoreState()

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm,
        topMargin=2.0 * cm, bottomMargin=1.8 * cm,
        title=f"Droplet \u2013 {location_name}",
        author="Droplet Weather App",
    )

    story: list = []

    # ── Location heading ────────────────────────────────────────────────────
    story.append(Paragraph(_pdf_safe(location_name), title_style))
    story.append(Paragraph(
        _pdf_safe(
            f"Lat {lat:.4f}\u00b0  Lon {lon:.4f}\u00b0  |  "
            f"Forecast generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"
        ),
        small_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=LIGHT_BLUE, spaceAfter=4))

    # ── Overview ─────────────────────────────────────────────────────────────
    story.append(Paragraph("Overview", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=RULE_COLOR, spaceAfter=4))
    overview_safe = _pdf_safe(overview_text or "(No overview provided)").replace("\n", "<br/>")
    story.append(Paragraph(overview_safe, body_style))

    # ── Daily summary table ──────────────────────────────────────────────────
    story.append(Paragraph("Daily Summary", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=RULE_COLOR, spaceAfter=4))

    dates      = [d.strftime("%a %d") for d in daily_df.index]
    page_w     = A4[0] - 3 * cm
    n_date_cols = len(dates)
    label_cw   = page_w * 0.35
    date_cw    = (page_w - label_cw) / max(n_date_cols, 1)
    col_widths = [label_cw] + [date_cw] * n_date_cols

    tbl_data = [["Variable"] + dates]
    for col in daily_df.columns:
        meta  = daily_units.get(col, {})
        label = meta.get("label", col.replace("_", " ").title())
        unit  = meta.get("unit", "")
        row   = [Paragraph(_pdf_safe(label), cell_style)]
        for val in daily_df[col]:
            if pd.isna(val):
                row.append("-")
            elif isinstance(val, float):
                row.append(f"{val:.1f}{' ' + unit if unit else ''}")
            else:
                row.append(_pdf_safe(str(val)))
        tbl_data.append(row)

    tbl = Table(tbl_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0),  (-1, 0),  LIGHT_BLUE),
        ("TEXTCOLOR",     (0, 0),  (-1, 0),  BLUE),
        ("FONTNAME",      (0, 0),  (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0),  (-1, -1), 8),
        ("ALIGN",         (1, 0),  (-1, -1), "CENTER"),
        ("ALIGN",         (0, 0),  (0, -1),  "LEFT"),
        ("ROWBACKGROUNDS",(0, 1),  (-1, -1), [white, ROW_ALT]),
        ("GRID",          (0, 0),  (-1, -1), 0.5, RULE_COLOR),
        ("VALIGN",        (0, 0),  (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0),  (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0),  (-1, -1), 3),
    ]))
    story.append(tbl)

    # ── Atmospheric charts ───────────────────────────────────────────────────
    story.append(Paragraph("Atmospheric Forecast", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=RULE_COLOR, spaceAfter=4))

    img_w = page_w
    img_h = img_w * 380 / 1100

    for fig in atm_figs:
        try:
            png_b64   = _fig_to_png_b64(fig, width=1100, height=380)
            img_bytes = base64.b64decode(png_b64)
            story.append(Image(io.BytesIO(img_bytes), width=img_w, height=img_h))
            story.append(Spacer(1, 0.2 * cm))
        except Exception as exc:
            story.append(Paragraph(_pdf_safe(f"[Chart not rendered: {exc}]"), err_style))

    # ── Marine charts ────────────────────────────────────────────────────────
    if marine_figs:
        story.append(PageBreak())
        story.append(Paragraph("Marine / Oceanographic Forecast", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.5, color=RULE_COLOR, spaceAfter=4))

        for fig in marine_figs:
            try:
                png_b64   = _fig_to_png_b64(fig, width=1100, height=380)
                img_bytes = base64.b64decode(png_b64)
                story.append(Image(io.BytesIO(img_bytes), width=img_w, height=img_h))
                story.append(Spacer(1, 0.2 * cm))
            except Exception as exc:
                story.append(Paragraph(_pdf_safe(f"[Chart not rendered: {exc}]"), err_style))

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return buf.getvalue()

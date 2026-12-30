"""Reusable Plotly chart wrappers styled for AquaMetric enterprise SaaS analytics.

Pure-Python layout helpers remain importable without Plotly or Streamlit.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from dashboard.components.layout import render_empty_state
from dashboard.config import PALETTE

_FONT_STACK: str = (
    "Plus Jakarta Sans, DM Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
)

_SERIES_COLORS: tuple[str, ...] = (
    PALETTE["ocean"],
    PALETTE["teal"],
    PALETTE["navy"],
    PALETTE["amber"],
    PALETTE["crimson"],
)


def build_base_layout(
    title: str,
    x_title: str,
    y_title: str,
    *,
    y_zero_base: bool = False,
    height: int = 380,
) -> dict[str, Any]:
    """Return a standardized AquaMetric Plotly layout dict honoring palette, typography, and units."""
    yaxis: dict[str, Any] = {
        "title": {
            "text": y_title,
            "font": {"size": 12, "color": PALETTE["text_muted"]},
            "standoff": 10,
        },
        "gridcolor": PALETTE["grid"],
        "gridwidth": 1,
        "zerolinecolor": PALETTE["border_strong"],
        "zerolinewidth": 1,
        "showline": False,
        "tickfont": {"size": 11, "color": PALETTE["text_muted"]},
        "automargin": True,
        "separatethousands": True,
    }
    if y_zero_base:
        yaxis["rangemode"] = "tozero"

    xaxis: dict[str, Any] = {
        "title": {
            "text": x_title,
            "font": {"size": 12, "color": PALETTE["text_muted"]},
            "standoff": 10,
        },
        "showgrid": False,
        "linecolor": PALETTE["border"],
        "linewidth": 1,
        "tickfont": {"size": 11, "color": PALETTE["text_muted"]},
        "automargin": True,
    }

    return {
        "title": {
            "text": title,
            "x": 0.01,
            "xanchor": "left",
            "font": {"family": _FONT_STACK, "color": PALETTE["navy"], "size": 14},
            "pad": {"b": 8},
        },
        "xaxis": xaxis,
        "yaxis": yaxis,
        "plot_bgcolor": PALETTE["surface"],
        "paper_bgcolor": PALETTE["surface"],
        "font": {"family": _FONT_STACK, "color": PALETTE["text_primary"], "size": 12},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.01,
            "bgcolor": "rgba(255,255,255,0)",
            "borderwidth": 0,
            "font": {"size": 11, "color": PALETTE["text_muted"]},
        },
        "hoverlabel": {
            "bgcolor": PALETTE["navy"],
            "bordercolor": PALETTE["navy"],
            "font": {"family": _FONT_STACK, "size": 12, "color": "#FFFFFF"},
        },
        "margin": {"l": 64, "r": 24, "t": 68, "b": 52},
        "height": height,
        "hovermode": "x unified",
    }


def build_line_figure(
    title: str,
    x_values: Sequence[Any],
    series: dict[str, Sequence[Any]],
    *,
    x_title: str,
    y_title: str,
    y_zero_base: bool = False,
    height: int = 380,
) -> Any | None:
    """Build a gap-preserving AquaMetric line chart; returns ``None`` when input data is empty."""
    if not x_values or not series or all(len(vals) == 0 for vals in series.values()):
        return None
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Plotly is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    fig = go.Figure()
    for idx, (label, vals) in enumerate(series.items()):
        color = _SERIES_COLORS[idx % len(_SERIES_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=list(x_values),
                y=list(vals),
                mode="lines",
                name=label,
                line={"color": color, "width": 2.2},
                hovertemplate="%{y:,.2f}<extra>" + label + "</extra>",
                connectgaps=False,  # Never visually bridge missing intervals
            )
        )
    fig.update_layout(
        **build_base_layout(
            title=title,
            x_title=x_title,
            y_title=y_title,
            y_zero_base=y_zero_base,
            height=height,
        )
    )
    return fig


def build_bar_figure(
    title: str,
    categories: Sequence[Any],
    series: dict[str, Sequence[Any]],
    *,
    x_title: str,
    y_title: str,
    barmode: str = "group",
    height: int = 360,
) -> Any | None:
    """Build a zero-baseline AquaMetric bar chart; returns ``None`` when data is empty."""
    if not categories or not series or all(len(vals) == 0 for vals in series.values()):
        return None
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Plotly is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    fig = go.Figure()
    for idx, (label, vals) in enumerate(series.items()):
        color = _SERIES_COLORS[idx % len(_SERIES_COLORS)]
        fig.add_trace(
            go.Bar(
                x=list(categories),
                y=list(vals),
                name=label,
                marker={"color": color, "line": {"width": 0}},
                hovertemplate="%{x}<br>%{y:,.2f}<extra>" + label + "</extra>",
            )
        )
    layout = build_base_layout(
        title=title,
        x_title=x_title,
        y_title=y_title,
        y_zero_base=True,  # Bars always start at zero to avoid misleading scaling
        height=height,
    )
    layout["barmode"] = barmode
    layout["bargap"] = 0.28
    layout["bargroupgap"] = 0.12
    fig.update_layout(**layout)
    return fig


def build_histogram_figure(
    title: str,
    values: Sequence[Any],
    *,
    x_title: str,
    y_title: str = "Count (days)",
    nbins: int = 25,
    height: int = 360,
) -> Any | None:
    """Build a zero-baseline AquaMetric histogram excluding ``None`` values."""
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Plotly is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=clean,
            nbinsx=nbins,
            marker={
                "color": PALETTE["ocean"],
                "opacity": 0.88,
                "line": {"color": PALETTE["surface"], "width": 0.8},
            },
            name=x_title,
            hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>",
        )
    )
    layout = build_base_layout(
        title=title,
        x_title=x_title,
        y_title=y_title,
        y_zero_base=True,
        height=height,
    )
    layout["hovermode"] = "closest"
    layout["showlegend"] = False
    fig.update_layout(**layout)
    return fig


def build_forecast_with_band_figure(
    title: str,
    dates: Sequence[Any],
    actual_values: Sequence[Any],
    predicted_values: Sequence[Any],
    *,
    lower_80_values: Sequence[Any] | None = None,
    upper_80_values: Sequence[Any] | None = None,
    predicted_label: str = "Predicted (L/day)",
    x_title: str = "Date",
    y_title: str = "Water Demand (L/day)",
    height: int = 410,
) -> Any | None:
    """Build a gap-preserving forecast chart with an optional shaded 80% conformal band."""
    if not dates or (not actual_values and not predicted_values):
        return None
    has_non_null = any(v is not None for v in actual_values) or any(
        v is not None for v in predicted_values
    )
    if not has_non_null:
        return None
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Plotly is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    fig = go.Figure()

    if (
        lower_80_values is not None
        and upper_80_values is not None
        and len(lower_80_values) == len(dates)
        and len(upper_80_values) == len(dates)
        and any(l is not None and u is not None for l, u in zip(lower_80_values, upper_80_values))
    ):
        fig.add_trace(
            go.Scatter(
                x=list(dates),
                y=list(upper_80_values),
                mode="lines",
                line={"width": 0.6, "color": "rgba(23, 107, 135, 0.25)"},
                showlegend=False,
                hoverinfo="skip",
                connectgaps=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(dates),
                y=list(lower_80_values),
                mode="lines",
                line={"width": 0.6, "color": "rgba(23, 107, 135, 0.25)"},
                fill="tonexty",
                fillcolor="rgba(23, 107, 135, 0.14)",
                name="80% Split-Conformal Band",
                hovertemplate="%{y:,.1f}<extra>Lower 80%</extra>",
                connectgaps=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=list(dates),
            y=list(actual_values),
            mode="lines+markers",
            name="Actual (L/day)",
            line={"color": PALETTE["navy"], "width": 2.2},
            marker={"size": 4.5, "color": PALETTE["navy"]},
            hovertemplate="%{y:,.1f} L/day<extra>Actual</extra>",
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(dates),
            y=list(predicted_values),
            mode="lines+markers",
            name=predicted_label,
            line={"color": PALETTE["teal"], "width": 2.1, "dash": "dash"},
            marker={"size": 4, "color": PALETTE["teal"]},
            hovertemplate="%{y:,.1f} L/day<extra>" + predicted_label + "</extra>",
            connectgaps=False,
        )
    )
    fig.update_layout(
        **build_base_layout(
            title=title,
            x_title=x_title,
            y_title=y_title,
            y_zero_base=False,
            height=height,
        )
    )
    return fig


def build_anomaly_timeline_figure(
    title: str,
    dates: Sequence[Any],
    demand_values: Sequence[Any],
    flagged_dates: Sequence[Any] = (),
    flagged_values: Sequence[Any] = (),
    truth_dates: Sequence[Any] = (),
    truth_values: Sequence[Any] = (),
    *,
    x_title: str = "Date",
    y_title: str = "Water Demand (L/day)",
    height: int = 415,
) -> Any | None:
    """Build a gap-preserving anomaly timeline with distinct flag and truth markers."""
    if not dates or not any(v is not None for v in demand_values):
        return None
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Plotly is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(dates),
            y=list(demand_values),
            mode="lines",
            name="Observed Demand (L/day)",
            line={"color": PALETTE["navy"], "width": 1.9},
            hovertemplate="%{y:,.0f} L/day<extra>Observed</extra>",
            connectgaps=False,
        )
    )
    if flagged_dates and flagged_values:
        fig.add_trace(
            go.Scatter(
                x=list(flagged_dates),
                y=list(flagged_values),
                mode="markers",
                name="Detector Flag (Binary)",
                marker={
                    "color": PALETTE["amber"],
                    "size": 10,
                    "symbol": "diamond",
                    "line": {"color": PALETTE["navy"], "width": 1.1},
                },
                hovertemplate="%{x}<br>%{y:,.0f} L/day<extra>Detector Flag</extra>",
            )
        )
    if truth_dates and truth_values:
        fig.add_trace(
            go.Scatter(
                x=list(truth_dates),
                y=list(truth_values),
                mode="markers",
                name="Injected Synthetic Truth",
                marker={
                    "color": PALETTE["crimson"],
                    "size": 13,
                    "symbol": "circle-open",
                    "line": {"color": PALETTE["crimson"], "width": 2.3},
                },
                hovertemplate="%{x}<br>%{y:,.0f} L/day<extra>Injected Truth</extra>",
            )
        )
    fig.update_layout(
        **build_base_layout(
            title=title,
            x_title=x_title,
            y_title=y_title,
            y_zero_base=False,
            height=height,
        )
    )
    return fig


def build_reference_line_figure(
    title: str,
    x_values: Sequence[Any],
    series: dict[str, Sequence[Any]],
    *,
    x_title: str,
    y_title: str,
    reference_lines: Sequence[tuple[str, float, str]] = (),
    y_zero_base: bool = False,
    height: int = 385,
) -> Any | None:
    """Build a gap-preserving line chart with optional dashed horizontal threshold lines."""
    if not x_values or not series or all(
        len(vals) == 0 or all(v is None for v in vals) for vals in series.values()
    ):
        return None
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Plotly is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    fig = go.Figure()
    for idx, (label, vals) in enumerate(series.items()):
        color = _SERIES_COLORS[idx % len(_SERIES_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=list(x_values),
                y=list(vals),
                mode="lines",
                name=label,
                line={"color": color, "width": 2.2},
                hovertemplate="%{y:,.1f}<extra>" + label + "</extra>",
                connectgaps=False,
            )
        )
    for ref_label, ref_val, ref_color in reference_lines:
        fig.add_trace(
            go.Scatter(
                x=list(x_values),
                y=[ref_val] * len(x_values),
                mode="lines",
                name=ref_label,
                line={"color": ref_color, "width": 1.6, "dash": "dash"},
                hovertemplate="%{y:,.1f}<extra>" + ref_label + "</extra>",
                connectgaps=False,
            )
        )
    fig.update_layout(
        **build_base_layout(
            title=title,
            x_title=x_title,
            y_title=y_title,
            y_zero_base=y_zero_base,
            height=height,
        )
    )
    return fig


def build_pareto_scatter_figure(
    title: str,
    points: Sequence[dict[str, Any]],
    *,
    x_key: str,
    y_key: str,
    x_title: str,
    y_title: str,
    label_key: str = "name",
    group_key: str = "feasibility_classification",
    highlight_names: Sequence[str] = (),
    height: int = 415,
) -> Any | None:
    """Build a Pareto trade-off scatter plot separating feasibility classes and highlights."""
    valid = [p for p in points if p.get(x_key) is not None and p.get(y_key) is not None]
    if not valid:
        return None
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Plotly is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    group_colors = {
        "BOTH_FEASIBLE": PALETTE["teal"],
        "FORECAST_ONLY_FEASIBLE": PALETTE["amber"],
        "ROBUST_ONLY_FEASIBLE": PALETTE["ocean"],
        "BOTH_INFEASIBLE": PALETTE["crimson"],
    }
    group_labels = {
        "BOTH_FEASIBLE": "Both Feasible",
        "FORECAST_ONLY_FEASIBLE": "Forecast-Only Feasible",
        "ROBUST_ONLY_FEASIBLE": "Robust-Only Feasible",
        "BOTH_INFEASIBLE": "Both Infeasible",
    }
    highlight_set = set(highlight_names)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for pt in valid:
        g = str(pt.get(group_key) or "Other")
        grouped.setdefault(g, []).append(pt)

    fig = go.Figure()
    for grp_name, grp_pts in sorted(grouped.items()):
        disp_name = group_labels.get(grp_name, grp_name)
        fig.add_trace(
            go.Scatter(
                x=[p[x_key] for p in grp_pts],
                y=[p[y_key] for p in grp_pts],
                mode="markers+text",
                name=disp_name,
                text=[
                    str(p.get(label_key, "")) if str(p.get(label_key, "")) in highlight_set else ""
                    for p in grp_pts
                ],
                textposition="top center",
                textfont={"size": 10, "color": PALETTE["navy"]},
                hovertext=[str(p.get(label_key, "")) for p in grp_pts],
                hovertemplate=(
                    "<b>%{hovertext}</b><br>"
                    + x_title
                    + ": %{x:,.1f}<br>"
                    + y_title
                    + ": %{y:,.1f}<extra>"
                    + disp_name
                    + "</extra>"
                ),
                marker={
                    "color": group_colors.get(grp_name, PALETTE["navy"]),
                    "size": [
                        15 if str(p.get(label_key, "")) in highlight_set else 9.5
                        for p in grp_pts
                    ],
                    "symbol": [
                        "star" if str(p.get(label_key, "")) in highlight_set else "circle"
                        for p in grp_pts
                    ],
                    "line": {"color": PALETTE["navy"], "width": 1.1},
                },
            )
        )
    layout = build_base_layout(
        title=title,
        x_title=x_title,
        y_title=y_title,
        y_zero_base=True,
        height=height,
    )
    layout["hovermode"] = "closest"
    fig.update_layout(**layout)
    return fig


def render_chart_or_empty(
    figure: Any | None,
    *,
    empty_message: str = "No data available for this chart under the current selection.",
    caption: str | None = None,
) -> None:
    """Render a Plotly figure with clean AquaMetric config or a refined empty-state box."""
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed in this environment. Install requirements.txt locally to render charts."
        ) from exc

    if figure is None:
        render_empty_state("Chart Unavailable", empty_message)
        return
    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displaylogo": False, "responsive": True},
    )
    if caption:
        st.caption(caption)


__all__ = [
    "build_anomaly_timeline_figure",
    "build_bar_figure",
    "build_base_layout",
    "build_forecast_with_band_figure",
    "build_histogram_figure",
    "build_line_figure",
    "build_pareto_scatter_figure",
    "build_reference_line_figure",
    "render_chart_or_empty",
]

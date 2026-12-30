"""Reusable enterprise KPI card primitive with units, context, provenance, status, and unavailable states."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import html
from typing import Any

from dashboard.utils.formatting import UNAVAILABLE_LABEL

_VALID_STATUS_TONES: frozenset[str] = frozenset(
    {"nominal", "info", "warning", "critical", "neutral"}
)
_VALID_ACCENTS: frozenset[str] = frozenset(
    {"navy", "ocean", "teal", "amber", "crimson"}
)


@dataclass(frozen=True)
class KpiDisplaySpec:
    """Pure-Python specification for a single enterprise KPI card."""

    label: str
    value_text: str
    unit: str = ""
    context: str = ""
    is_unavailable: bool = False
    provenance: str = ""
    status_label: str = ""
    status_tone: str = ""
    accent: str = ""


def build_kpi_spec(
    label: str,
    value_text: str | None,
    unit: str = "",
    context: str = "",
    *,
    provenance: str = "",
    status_label: str = "",
    status_tone: str = "",
    accent: str = "",
) -> KpiDisplaySpec:
    """Normalize a KPI card spec without turning missing values into ``0``."""
    safe_tone = status_tone if status_tone in _VALID_STATUS_TONES else "neutral"
    safe_accent = accent if accent in _VALID_ACCENTS else ""

    if value_text is None or not str(value_text).strip():
        return KpiDisplaySpec(
            label=label,
            value_text=UNAVAILABLE_LABEL,
            unit="",
            context=context,
            is_unavailable=True,
            provenance=provenance,
            status_label=status_label or "Unavailable",
            status_tone="warning" if not status_label else safe_tone,
            accent="amber" if not safe_accent else safe_accent,
        )

    text = str(value_text).strip()
    is_unavail = text == UNAVAILABLE_LABEL
    return KpiDisplaySpec(
        label=label,
        value_text=text,
        unit="" if is_unavail else unit,
        context=context,
        is_unavailable=is_unavail,
        provenance=provenance,
        status_label=status_label,
        status_tone=safe_tone if status_label else "",
        accent=safe_accent,
    )


def build_kpi_card_html(spec: KpiDisplaySpec) -> str:
    """Render a KPI card spec to safely escaped enterprise HTML."""
    classes = ["scwi-kpi-card"]
    if spec.is_unavailable:
        classes.append("unavailable")
    if spec.accent in _VALID_ACCENTS:
        classes.append(f"accent-{spec.accent}")

    status_html = ""
    if spec.status_label:
        tone = spec.status_tone if spec.status_tone in _VALID_STATUS_TONES else "neutral"
        status_html = f'<span class="am-kpi-status {tone}">{html.escape(spec.status_label)}</span>'

    unit_html = (
        f'<span class="scwi-kpi-unit">{html.escape(spec.unit)}</span>' if spec.unit else ""
    )
    context_html = (
        f'<div class="scwi-kpi-context">{html.escape(spec.context)}</div>' if spec.context else ""
    )
    provenance_html = (
        f'<div class="am-kpi-provenance">{html.escape(spec.provenance)}</div>'
        if spec.provenance
        else ""
    )

    return (
        f'<div class="{" ".join(classes)}">'
        '<div class="am-kpi-top">'
        f'<div class="scwi-kpi-label">{html.escape(spec.label)}</div>'
        f"{status_html}"
        "</div>"
        f'<div class="scwi-kpi-value">{html.escape(spec.value_text)}{unit_html}</div>'
        f"{context_html}"
        f"{provenance_html}"
        "</div>"
    )


def render_kpi_row(specs: Sequence[KpiDisplaySpec], columns_per_row: int = 4) -> None:
    """Render KPI cards in a responsive Streamlit column grid."""
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed in this environment. Install requirements.txt locally to render KPI cards."
        ) from exc

    if not specs:
        st.info("No KPI metrics available for the current selection.")
        return

    cols_count = max(1, min(columns_per_row, len(specs)))
    for start in range(0, len(specs), cols_count):
        batch = specs[start : start + cols_count]
        cols = st.columns(len(batch))
        for col, spec in zip(cols, batch):
            with col:
                st.markdown(build_kpi_card_html(spec), unsafe_allow_html=True)


__all__ = [
    "KpiDisplaySpec",
    "build_kpi_card_html",
    "build_kpi_spec",
    "render_kpi_row",
]

"""Reusable layout primitives, AquaMetric brand header, grouped sidebar nav, and provenance notices."""

from __future__ import annotations

from collections.abc import Sequence
import html
from pathlib import Path
from typing import Any

from dashboard.config import (
    BRAND_NAME,
    BRAND_TAGLINE,
    BRAND_VERSION,
    DATA_DISCLAIMER,
    NAV_GROUPS,
    PLANNED_PAGES,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    RELEASE_READINESS_STATUS,
    PageSpec,
    STYLES_CSS_PATH,
)

# Restrained geometric monogram/water-drop logo SVG (no gradients, no neon)
_AQUAMETRIC_LOGO_SVG_LIGHT: str = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M12 2.8C12 2.8 5.2 10.2 5.2 14.9C5.2 18.7 8.24 21.7 12 21.7'
    'C15.76 21.7 18.8 18.7 18.8 14.9C18.8 10.2 12 2.8 12 2.8Z" '
    'stroke="#13B8A6" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M8.6 15.6C9.5 14.7 10.6 14.7 12 15.6C13.4 16.5 14.5 16.5 15.4 15.6" '
    'stroke="#EAF4F7" stroke-width="1.6" stroke-linecap="round"/>'
    '<circle cx="12" cy="12" r="1.25" fill="#13B8A6"/>'
    "</svg>"
)

_AQUAMETRIC_LOGO_SVG_HEADER: str = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M12 2.5C12 2.5 5 10.1 5 14.9C5 18.8 8.13 22 12 22'
    'C15.87 22 19 18.8 19 14.9C19 10.1 12 2.5 12 2.5Z" '
    'stroke="#13B8A6" stroke-width="1.9" stroke-linejoin="round"/>'
    '<path d="M8.3 15.6C9.3 14.5 10.6 14.5 12 15.6C13.4 16.7 14.7 16.7 15.7 15.6" '
    'stroke="#EAF4F7" stroke-width="1.7" stroke-linecap="round"/>'
    '<circle cx="12" cy="11.6" r="1.35" fill="#13B8A6"/>'
    "</svg>"
)

# Restrained geometric nav affordance glyphs (clean unicode outline icons)
_PAGE_ICONS: dict[str, str] = {
    "executive_overview": "◫",
    "water_consumption": "≈",
    "demand_forecasting": "↗",
    "anomaly_monitoring": "△",
    "tank_water_balance": "▤",
    "pump_energy": "⚡",
    "optimization_lab": "◈",
    "data_transparency": "≡",
}

_NOTICE_ICONS: dict[str, str] = {
    "warning": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "info": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    ),
    "critical": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/>'
        '<line x1="9" y1="9" x2="15" y2="15"/></svg>'
    ),
    "nominal": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
        '<polyline points="22 4 12 14.01 9 11.01"/></svg>'
    ),
}


def _require_streamlit() -> Any:
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed in this environment. Install requirements.txt locally to run the dashboard UI."
        ) from exc
    return st


def load_stylesheet_text(css_path: Path = STYLES_CSS_PATH) -> str:
    """Return CSS text if present, else empty string (graceful fallback)."""
    if css_path.is_file():
        return css_path.read_text(encoding="utf-8")
    return ""


def build_notice_html(message: str, variant: str = "warning") -> str:
    """Build safely escaped HTML for informational, warning, critical, or nominal notices."""
    variant_key = variant if variant in _NOTICE_ICONS else "warning"
    cls_map = {
        "warning": "scwi-banner",
        "info": "scwi-banner scwi-banner-info",
        "critical": "scwi-banner scwi-banner-critical",
        "nominal": "scwi-banner scwi-banner-nominal",
    }
    icon_html = _NOTICE_ICONS[variant_key]
    return (
        f'<div class="{cls_map[variant_key]}" role="note">'
        f'<span class="am-banner-icon">{icon_html}</span>'
        f'<div class="am-banner-body">{html.escape(message)}</div>'
        "</div>"
    )


def build_capabilities_strip_html() -> str:
    """Return a clean unboxed hairline grid introducing AquaMetric's six core modules."""
    capabilities = (
        ("Demand Forecasting", "Protocol A & B benchmarks with conformal bands"),
        ("Anomaly Detection", "Binary statistical flagging vs injected truth"),
        ("Consumption Analytics", "Isolated baseline and 5-zone synthetic trends"),
        ("Tank Management", "Daily water balance, reserve floor & overflow"),
        ("Pump-Energy Analysis", "TOU tariff scheduling, kWh, INR & CO₂"),
        ("Resource Optimization", "Dual Pareto fronts & robustness evaluation"),
    )
    cells = "".join(
        (
            '<div class="am-capability-item">'
            f'<div class="am-capability-title">{html.escape(title)}</div>'
            f'<div class="am-capability-desc">{html.escape(desc)}</div>'
            "</div>"
        )
        for title, desc in capabilities
    )
    return f'<div class="am-capabilities-grid">{cells}</div>'


def build_brand_header_html(
    title: str = PROJECT_TITLE,
    subtitle: str = PROJECT_SUBTITLE,
    *,
    show_meta: bool = True,
) -> str:
    """Build the AquaMetric top brand header HTML with minimal geometric logo mark."""
    meta_html = ""
    if show_meta:
        meta_html = (
            '<div class="am-header-meta">'
            '<span><strong>Read-Only</strong> SQLite + Validated JSON</span>'
            '<span class="am-header-meta-sep" aria-hidden="true">·</span>'
            f"<span>{html.escape(RELEASE_READINESS_STATUS.title())}</span>"
            "</div>"
        )
    return (
        '<div class="scwi-header am-header">'
        '<div class="am-header-brand">'
        f'<div class="am-header-logo">{_AQUAMETRIC_LOGO_SVG_HEADER}</div>'
        "<div>"
        f'<h1 class="scwi-title am-brand-wordmark">{html.escape(title)}</h1>'
        f'<p class="scwi-subtitle am-brand-tagline">{html.escape(subtitle)}</p>'
        "</div>"
        "</div>"
        f"{meta_html}"
        "</div>"
    )


def inject_styles(css_path: Path = STYLES_CSS_PATH) -> None:
    """Inject AquaMetric CSS into the active Streamlit page."""
    st = _require_streamlit()
    css_text = load_stylesheet_text(css_path)
    if css_text:
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_app_header(
    title: str = PROJECT_TITLE,
    subtitle: str = PROJECT_SUBTITLE,
    show_disclaimer: bool = True,
) -> None:
    """Render consistent AquaMetric top header and prominent synthetic-data disclaimer."""
    st = _require_streamlit()
    st.markdown(build_brand_header_html(title=title, subtitle=subtitle), unsafe_allow_html=True)
    if show_disclaimer:
        st.markdown(build_notice_html(DATA_DISCLAIMER, variant="warning"), unsafe_allow_html=True)


def render_section_header(
    title: str,
    caption: str | None = None,
    *,
    eyebrow: str | None = None,
) -> None:
    """Render a structured enterprise section divider header with optional eyebrow label."""
    st = _require_streamlit()
    eyebrow_html = (
        f'<div class="am-section-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    )
    st.markdown(
        (
            '<div class="am-section-wrap">'
            f"{eyebrow_html}"
            f'<h2 class="scwi-section-header">{html.escape(title)}</h2>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)


def render_notice(message: str, variant: str = "warning") -> None:
    """Render a safely escaped notice banner."""
    st = _require_streamlit()
    st.markdown(build_notice_html(message, variant=variant), unsafe_allow_html=True)


def render_empty_state(title: str, message: str) -> None:
    """Render a refined empty-state container."""
    st = _require_streamlit()
    st.markdown(
        (
            '<div class="am-empty-state">'
            f"<strong>{html.escape(title)}</strong>"
            f"{html.escape(message)}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_sidebar_navigation(pages: Sequence[PageSpec] = PLANNED_PAGES) -> PageSpec:
    """Render grouped AquaMetric sidebar navigation and return the selected PageSpec."""
    st = _require_streamlit()
    page_by_id = {p.page_id: p for p in pages}
    default_id = pages[0].page_id if pages else "executive_overview"

    if "scwi_nav_selection" not in st.session_state or st.session_state["scwi_nav_selection"] not in page_by_id:
        # Handle legacy label-based session value gracefully if present
        legacy_match = next(
            (p.page_id for p in pages if p.label == st.session_state.get("scwi_nav_selection")),
            default_id,
        )
        st.session_state["scwi_nav_selection"] = legacy_match

    active_id = str(st.session_state["scwi_nav_selection"])

    with st.sidebar:
        st.markdown(
            (
                '<div class="am-sidebar-brand">'
                f'<div class="am-sidebar-logo">{_AQUAMETRIC_LOGO_SVG_LIGHT}</div>'
                '<div class="am-sidebar-brand-text">'
                f'<span class="am-sidebar-wordmark">{html.escape(BRAND_NAME)}</span>'
                f'<span class="am-sidebar-tagline">{html.escape(BRAND_TAGLINE)}</span>'
                "</div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        st.divider()

        rendered_ids: set[str] = set()
        for group_label, group_page_ids in NAV_GROUPS:
            group_pages = [page_by_id[pid] for pid in group_page_ids if pid in page_by_id]
            if not group_pages:
                continue
            st.markdown(
                f'<div class="am-nav-group-label">{html.escape(group_label)}</div>',
                unsafe_allow_html=True,
            )
            for page in group_pages:
                rendered_ids.add(page.page_id)
                icon = _PAGE_ICONS.get(page.page_id, "·")
                is_active = page.page_id == active_id
                btn_label = f"{icon}  {page.label}"
                if st.button(
                    btn_label,
                    key=f"am_nav_btn_{page.page_id}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["scwi_nav_selection"] = page.page_id
                    active_id = page.page_id
                    st.rerun()

        # Render any ungrouped custom pages passed by callers
        extra_pages = [p for p in pages if p.page_id not in rendered_ids]
        if extra_pages:
            st.markdown('<div class="am-nav-group-label">OTHER</div>', unsafe_allow_html=True)
            for page in extra_pages:
                is_active = page.page_id == active_id
                if st.button(
                    page.label,
                    key=f"am_nav_btn_{page.page_id}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["scwi_nav_selection"] = page.page_id
                    active_id = page.page_id
                    st.rerun()

        st.markdown(
            (
                '<div class="am-sidebar-footer">'
                f"<strong>{html.escape(BRAND_NAME)}</strong> · {html.escape(BRAND_VERSION)}<br/>"
                "Campus Water Analytics · Stage 2 Validated Artifacts"
                '<div class="am-sidebar-meta">SQLite: mode=ro · Synthetic + Baseline Isolated</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )

    return page_by_id.get(active_id, pages[0])


__all__ = [
    "build_brand_header_html",
    "build_capabilities_strip_html",
    "build_notice_html",
    "inject_styles",
    "load_stylesheet_text",
    "render_app_header",
    "render_empty_state",
    "render_notice",
    "render_section_header",
    "render_sidebar_navigation",
]

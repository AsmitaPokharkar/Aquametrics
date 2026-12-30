"""Unit tests for the AquaMetric visual redesign layer (pure Python stdlib).

Verifies brand palette tokens, grouped sidebar navigation coverage, geometric
brand header/capabilities HTML escaping, KPI provenance/status/unavailable
handling, Plotly base layout aesthetics, and safe imports without requiring
Streamlit, Pandas, or Plotly.
"""

from __future__ import annotations

import unittest

from dashboard.components.charts import build_base_layout
from dashboard.components.kpi import build_kpi_card_html, build_kpi_spec
from dashboard.components.layout import (
    build_brand_header_html,
    build_capabilities_strip_html,
    build_notice_html,
    load_stylesheet_text,
)
from dashboard.config import (
    BRAND_NAME,
    BRAND_TAGLINE,
    NAV_GROUPS,
    PALETTE,
    PLANNED_PAGES,
    STYLES_CSS_PATH,
)
from dashboard.utils.formatting import UNAVAILABLE_LABEL


class TestAquaMetricVisualIdentity(unittest.TestCase):
    def test_brand_constants_and_exact_palette_tokens(self) -> None:
        self.assertEqual(BRAND_NAME, "AquaMetrics")
        self.assertEqual(BRAND_TAGLINE, "AI-Based Water Demand Forecasting")
        self.assertEqual(PALETTE["navy"].upper(), "#0B1F33")
        self.assertEqual(PALETTE["ocean"].upper(), "#176B87")
        self.assertEqual(PALETTE["teal"].upper(), "#13B8A6")
        self.assertEqual(PALETTE["ice"].upper(), "#EAF4F7")
        self.assertEqual(PALETTE["bg"].upper(), "#F5F8FA")
        self.assertEqual(PALETTE["text_primary"].upper(), "#172B3A")
        self.assertEqual(PALETTE["text_muted"].upper(), "#718096")
        self.assertEqual(PALETTE["amber"].upper(), "#E5A000")
        self.assertEqual(PALETTE["crimson"].upper(), "#C83E4D")

    def test_css_defines_brand_tokens_and_responsive_rules(self) -> None:
        css = load_stylesheet_text(STYLES_CSS_PATH)
        for token in (
            "--am-navy: #0b1f33",
            "--am-ocean: #176b87",
            "--am-teal: #13b8a6",
            "--am-ice: #eaf4f7",
            "--am-bg: #f5f8fa",
            "--am-text: #172b3a",
            "--am-muted: #718096",
            "--am-amber: #e5a000",
            "--am-crimson: #c83e4d",
            "--scwi-navy:",
            "tabular-nums",
            "@media (max-width: 1280px)",
            "@media (max-width: 900px)",
            "prefers-reduced-motion",
        ):
            self.assertIn(token, css)

    def test_grouped_sidebar_navigation_covers_all_eight_pages_once(self) -> None:
        self.assertEqual(
            [name for name, _ in NAV_GROUPS],
            ["OVERVIEW", "ANALYTICS", "OPERATIONS", "GOVERNANCE"],
        )
        grouped_ids = [pid for _, ids in NAV_GROUPS for pid in ids]
        planned_ids = [p.page_id for p in PLANNED_PAGES]
        self.assertEqual(len(grouped_ids), 8)
        self.assertEqual(set(grouped_ids), set(planned_ids))
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))

    def test_header_capabilities_and_notice_html_escape_safely(self) -> None:
        header_html = build_brand_header_html(title="<Aqua>", subtitle="Tag & Line")
        self.assertIn("<svg", header_html)
        self.assertIn("&lt;Aqua&gt;", header_html)
        self.assertIn("Tag &amp; Line", header_html)

        strip_html = build_capabilities_strip_html()
        for module in (
            "Demand Forecasting",
            "Anomaly Detection",
            "Consumption Analytics",
            "Tank Management",
            "Pump-Energy Analysis",
            "Resource Optimization",
        ):
            self.assertIn(module, strip_html)

        for variant in ("warning", "info", "critical", "nominal"):
            rendered = build_notice_html("<b>Check</b>", variant=variant)
            self.assertIn("&lt;b&gt;Check&lt;/b&gt;", rendered)
            self.assertNotIn("<b>Check</b>", rendered)
            self.assertIn("<svg", rendered)

    def test_kpi_cards_support_provenance_status_and_preserve_unavailable(self) -> None:
        spec = build_kpi_spec(
            "Avg Demand",
            "1,60,999",
            unit="L/day",
            context="5 zones synthetic",
            provenance="synthetic_2y_5zones",
            status_label="Synthetic",
            status_tone="info",
            accent="teal",
        )
        card = build_kpi_card_html(spec)
        self.assertIn("accent-teal", card)
        self.assertIn("synthetic_2y_5zones", card)
        self.assertIn("Synthetic", card)
        self.assertIn("L/day", card)

        missing = build_kpi_spec("95% Half-Width", None, unit="L", provenance="Protocol B")
        missing_html = build_kpi_card_html(missing)
        self.assertTrue(missing.is_unavailable)
        self.assertIn(UNAVAILABLE_LABEL, missing_html)
        self.assertIn("unavailable", missing_html)
        self.assertNotIn(">0<", missing_html)

    def test_plotly_base_layout_uses_aquametric_palette_and_clean_axes(self) -> None:
        layout = build_base_layout("Demand Trend", "Date", "Demand (L/day)", y_zero_base=True, height=400)
        self.assertEqual(layout["plot_bgcolor"], "#FFFFFF")
        self.assertEqual(layout["paper_bgcolor"], "#FFFFFF")
        self.assertEqual(layout["font"]["color"], "#172B3A")
        self.assertEqual(layout["title"]["font"]["color"], "#0B1F33")
        self.assertEqual(layout["yaxis"]["gridcolor"], "#E6EEF2")
        self.assertEqual(layout["yaxis"]["rangemode"], "tozero")
        self.assertFalse(layout["xaxis"]["showgrid"])
        self.assertEqual(layout["hoverlabel"]["bgcolor"], "#0B1F33")
        self.assertEqual(layout["height"], 400)


if __name__ == "__main__":
    unittest.main()

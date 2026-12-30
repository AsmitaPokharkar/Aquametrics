"""Reusable table presentation helpers with explicit column labels, null handling, and empty states."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from dashboard.components.layout import render_empty_state
from dashboard.utils.formatting import UNAVAILABLE_LABEL, is_valid_number


def prepare_table_rows(
    records: Sequence[dict[str, Any]],
    column_labels: dict[str, str] | None = None,
    *,
    sort_by: str | None = None,
    descending: bool = False,
    missing_label: str = UNAVAILABLE_LABEL,
) -> list[dict[str, Any]]:
    """Normalize dict rows for display without coercing missing values to ``0``."""
    if not records:
        return []

    rows = list(records)
    if sort_by:
        def _sort_key(item: dict[str, Any]) -> tuple[int, Any]:
            val = item.get(sort_by)
            if val is None or (isinstance(val, float) and not is_valid_number(val)):
                # Push missing values to the end regardless of sort direction
                return (1, "")
            return (0, val)

        present = [r for r in rows if _sort_key(r)[0] == 0]
        missing = [r for r in rows if _sort_key(r)[0] == 1]
        present.sort(key=lambda r: r.get(sort_by), reverse=descending)
        rows = present + missing

    label_map = column_labels or {}
    keys = list(label_map.keys()) if label_map else list(rows[0].keys())
    display_rows: list[dict[str, Any]] = []
    for row in rows:
        out: dict[str, Any] = {}
        for key in keys:
            col_name = label_map.get(key, key)
            val = row.get(key)
            if val is None:
                out[col_name] = missing_label
            elif isinstance(val, float) and not is_valid_number(val):
                out[col_name] = missing_label
            elif isinstance(val, str) and not val.strip():
                out[col_name] = missing_label
            else:
                out[col_name] = val
        display_rows.append(out)
    return display_rows


def _build_safe_column_config(st: Any, rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Build conservative Streamlit column alignment config when supported."""
    if not hasattr(st, "column_config") or not rows:
        return None
    col_cfg: dict[str, Any] = {}
    sample_cols = list(rows[0].keys())
    for col in sample_cols:
        col_cfg[col] = st.column_config.Column(label=col, width="auto")
    return col_cfg


def render_table(
    records: Sequence[dict[str, Any]],
    column_labels: dict[str, str] | None = None,
    *,
    sort_by: str | None = None,
    descending: bool = False,
    empty_message: str = "No records available for the current selection.",
    caption: str | None = None,
    height: int | None = None,
) -> None:
    """Render prepared records in Streamlit with refined empty states and clean sizing."""
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed in this environment. Install requirements.txt locally to render tables."
        ) from exc

    prepared = prepare_table_rows(
        records,
        column_labels=column_labels,
        sort_by=sort_by,
        descending=descending,
    )
    if not prepared:
        render_empty_state("No Records Available", empty_message)
        return

    kwargs: dict[str, Any] = {"use_container_width": True, "hide_index": True}
    if height is not None:
        kwargs["height"] = height
    col_cfg = _build_safe_column_config(st, prepared)
    if col_cfg:
        kwargs["column_config"] = col_cfg

    try:
        import pandas as pd  # type: ignore[import-not-found]

        st.dataframe(pd.DataFrame(prepared), **kwargs)
    except ImportError:
        st.dataframe(prepared, **kwargs)
    except TypeError:
        # Compatibility fallback for older Streamlit versions lacking column_config/width="auto"
        kwargs.pop("column_config", None)
        try:
            import pandas as pd  # type: ignore[import-not-found]

            st.dataframe(pd.DataFrame(prepared), **kwargs)
        except ImportError:
            st.dataframe(prepared, **kwargs)

    if caption:
        st.caption(caption)


__all__ = [
    "prepare_table_rows",
    "render_table",
]

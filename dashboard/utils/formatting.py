"""Consistent pure-Python formatting utilities for water-energy analytics.

Key guarantees:
- Indian number grouping (e.g., ``1,17,529,407`` -> ``11,75,29,407``).
- ``None``, ``NaN``, and infinite values ALWAYS render as an explicit
  unavailable label (never coerced to ``0``).
- Actual zero values render cleanly with their units (e.g., ``0 L``, ``₹0.00``).
"""

from __future__ import annotations

from datetime import date, datetime
import math
from typing import Any

from dashboard.config import CURRENCY_SYMBOL, DISPLAY_DEFAULTS

UNAVAILABLE_LABEL: str = str(DISPLAY_DEFAULTS["unavailable_label"])


def is_valid_number(value: Any) -> bool:
    """Return True when ``value`` is a finite real number (excluding booleans)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def format_indian_grouping(integer_digits: str) -> str:
    """Apply Indian digit grouping (last 3 digits, then pairs to the left)."""
    digits = integer_digits.lstrip("0") or "0"
    if len(digits) <= 3:
        return digits
    head = digits[:-3]
    tail = digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.append(head[-2:])
        head = head[:-2]
    if head:
        groups.append(head)
    groups.reverse()
    return ",".join(groups) + "," + tail


def format_number(
    value: Any,
    decimals: int = 0,
    unavailable: str = UNAVAILABLE_LABEL,
    indian_grouping: bool = True,
) -> str:
    """Format a finite numeric value with consistent precision and grouping."""
    if not is_valid_number(value):
        return unavailable
    num = float(value)
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")

    # Normalize negative zero (e.g., -0.001 rounded to 2 decimals -> 0.00)
    rounded = round(num, decimals)
    if rounded == 0:
        rounded = 0.0

    sign = "-" if rounded < 0 else ""
    abs_val = abs(rounded)
    fixed = f"{abs_val:.{decimals}f}"
    if "." in fixed:
        int_part, frac_part = fixed.split(".", 1)
        grouped = format_indian_grouping(int_part) if indian_grouping else f"{int(int_part):,}"
        return f"{sign}{grouped}.{frac_part}"
    grouped = format_indian_grouping(fixed) if indian_grouping else f"{int(fixed):,}"
    return f"{sign}{grouped}"


def format_liters(
    value: Any,
    decimals: int = 0,
    include_unit: bool = True,
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format volume in liters (L) using Indian grouping."""
    text = format_number(value, decimals=decimals, unavailable=unavailable, indian_grouping=True)
    if text == unavailable or not include_unit:
        return text
    return f"{text} L"


def format_kiloliters(
    value_liters: Any,
    decimals: int = 2,
    include_unit: bool = True,
    from_liters: bool = True,
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format volume in kiloliters (kL); converts from liters when ``from_liters=True``."""
    if not is_valid_number(value_liters):
        return unavailable
    kl_val = float(value_liters) / 1000.0 if from_liters else float(value_liters)
    text = format_number(kl_val, decimals=decimals, unavailable=unavailable, indian_grouping=True)
    if text == unavailable or not include_unit:
        return text
    return f"{text} kL"


def format_energy_kwh(
    value: Any,
    decimals: int = 2,
    include_unit: bool = True,
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format electrical energy in kilowatt-hours (kWh)."""
    text = format_number(value, decimals=decimals, unavailable=unavailable, indian_grouping=True)
    if text == unavailable or not include_unit:
        return text
    return f"{text} kWh"


def format_currency_inr(
    value: Any,
    decimals: int = 2,
    include_symbol: bool = True,
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format monetary cost in Indian Rupees (INR) with Indian grouping."""
    if not is_valid_number(value):
        return unavailable
    rounded = round(float(value), decimals)
    if rounded == 0:
        rounded = 0.0
    sign = "-" if rounded < 0 else ""
    body = format_number(abs(rounded), decimals=decimals, unavailable=unavailable, indian_grouping=True)
    if include_symbol:
        return f"{sign}{CURRENCY_SYMBOL}{body}"
    return f"{sign}{body}"


def format_co2_kg(
    value: Any,
    decimals: int = 2,
    include_unit: bool = True,
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format operational emissions in kilograms of CO2."""
    text = format_number(value, decimals=decimals, unavailable=unavailable, indian_grouping=True)
    if text == unavailable or not include_unit:
        return text
    return f"{text} kg CO₂"


def format_percent(
    value: Any,
    decimals: int = 2,
    is_fraction: bool = False,
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format a percentage; set ``is_fraction=True`` when input is in ``[0, 1]``."""
    if not is_valid_number(value):
        return unavailable
    pct = float(value) * 100.0 if is_fraction else float(value)
    text = format_number(pct, decimals=decimals, unavailable=unavailable, indian_grouping=False)
    return f"{text}%"


def format_date(
    value: Any,
    fmt: str = "%Y-%m-%d",
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format an ISO date string, ``date``, or ``datetime`` consistently."""
    if value is None:
        return unavailable
    if isinstance(value, datetime):
        return value.date().strftime(fmt)
    if isinstance(value, date):
        return value.strftime(fmt)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return unavailable
        try:
            parsed = date.fromisoformat(stripped[:10])
        except ValueError:
            return unavailable
        return parsed.strftime(fmt)
    return unavailable


def format_date_range(
    start: Any,
    end: Any,
    fmt: str = "%Y-%m-%d",
    unavailable: str = UNAVAILABLE_LABEL,
) -> str:
    """Format a closed date interval ``start to end`` without hiding missing endpoints."""
    s_txt = format_date(start, fmt=fmt, unavailable="")
    e_txt = format_date(end, fmt=fmt, unavailable="")
    if not s_txt or not e_txt:
        return unavailable
    if s_txt == e_txt:
        return s_txt
    return f"{s_txt} to {e_txt}"


def format_unavailable(value: Any, unavailable: str = UNAVAILABLE_LABEL) -> str:
    """Return string representation for non-empty values, else ``unavailable``."""
    if value is None:
        return unavailable
    if isinstance(value, str) and not value.strip():
        return unavailable
    if isinstance(value, float) and not math.isfinite(value):
        return unavailable
    return str(value)


__all__ = [
    "UNAVAILABLE_LABEL",
    "format_co2_kg",
    "format_currency_inr",
    "format_date",
    "format_date_range",
    "format_energy_kwh",
    "format_indian_grouping",
    "format_kiloliters",
    "format_liters",
    "format_number",
    "format_percent",
    "format_unavailable",
    "is_valid_number",
]

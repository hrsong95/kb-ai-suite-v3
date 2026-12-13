"""Formatting and Korean text-parsing helpers."""
from __future__ import annotations

import re


def fmt_krw(x: float | int | None) -> str:
    if x is None:
        return "-"
    return f"{int(round(x)):,}원"


def fmt_krw_short(x: float | int | None) -> str:
    """12,345,678 -> '1,234만 원', 150,000,000 -> '1억 5,000만 원'."""
    if x is None:
        return "-"
    x = int(round(x))
    if abs(x) >= 100_000_000:
        eok, rest = divmod(x, 100_000_000)
        man = rest // 10_000
        return f"{eok}억 {man:,}만 원" if man else f"{eok}억 원"
    if abs(x) >= 10_000:
        return f"{x // 10_000:,}만 원"
    return f"{x:,}원"


def mask_name(name: str) -> str:
    if not name:
        return ""
    if len(name) <= 2:
        return name[0] + "*"
    return name[0] + "*" * (len(name) - 2) + name[-1]


def safe_md(text: str) -> str:
    """Escape characters Streamlit markdown would interpret (strikethrough '~', LaTeX '$')."""
    return (text or "").replace("~", "∼").replace("$", "\\$")


_NUM = r"(\d+(?:[.,]\d+)*)"


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def parse_krw_amount(text: str) -> int | None:
    """Parse Korean money expressions: '1억 5천만원', '3,000만 원', '500만원', '2000000원', '1.5억'."""
    t = text.replace(" ", "")
    total = 0.0
    found = False
    m = re.search(_NUM + r"억", t)
    if m:
        total += _to_float(m.group(1)) * 100_000_000
        found = True
        t = t[m.end():]
    m = re.search(_NUM + r"천만", t)
    if m:
        total += _to_float(m.group(1)) * 10_000_000
        found = True
        t = t[m.end():]
    m = re.search(_NUM + r"백만", t)
    if m:
        total += _to_float(m.group(1)) * 1_000_000
        found = True
        t = t[m.end():]
    m = re.search(_NUM + r"만", t)
    if m:
        total += _to_float(m.group(1)) * 10_000
        found = True
    if not found:
        m = re.search(r"(\d{1,3}(?:,\d{3})+|\d{5,})원", text.replace(" ", ""))
        if m:
            return int(_to_float(m.group(1)))
        return None
    return int(total)


def parse_term_months(text: str) -> int | None:
    m = re.search(r"(\d+)\s*개월", text)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s*년", text)
    if m and not re.search(r"\d{4}\s*년", text):
        return int(m.group(1)) * 12
    if "반년" in text:
        return 6
    return None


def parse_rate(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|퍼센트|프로)", text)
    return float(m.group(1)) if m else None

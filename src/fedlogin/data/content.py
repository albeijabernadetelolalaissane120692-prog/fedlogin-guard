"""Turn page content into a compact token string for the content branch.

Two sources:
  * html_to_content_text: parse raw HTML you already hold (never fetches, never runs scripts).
  * row_to_content_text: serialise the page-derived columns of the PhiUSIIL table.
"""
from __future__ import annotations

import math
import re

from bs4 import BeautifulSoup

from .urls import host_of

MAX_HTML_CHARS = 300_000
PROVIDERS = ("google", "microsoft", "facebook", "apple", "github", "linkedin", "twitter",
             "amazon", "okta", "yahoo")
CUE_RE = re.compile(r"(sign in|log in|login|continue|sign up)\s+(with|using|via)\s+(\w+)")

# Page-derived PhiUSIIL columns (URL-derived ones are left to the URL branch).
PHIUSIIL_PAGE_COLS = (
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore", "URLTitleMatchScore",
    "HasFavicon", "Robots", "IsResponsive", "NoOfURLRedirect", "NoOfSelfRedirect",
    "HasDescription", "NoOfPopup", "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet",
    "HasSubmitButton", "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef", "NoOfEmptyRef",
    "NoOfExternalRef",
)


def _bucket(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "na"
    if f != f:
        return "na"
    if f in (0.0, 1.0):
        return str(int(f))
    if 0.0 < abs(f) < 1.0:  # scores in (0,1): one decimal
        return f"p{int(abs(f) * 10)}"
    return f"b{int(math.log2(abs(f) + 1))}"


def row_to_content_text(row, cols=PHIUSIIL_PAGE_COLS, title_col: str = "Title") -> str:
    toks = []
    for c in cols:
        if c in row and row[c] is not None:
            toks.append(f"{c.lower()}_{_bucket(row[c])}")
    title = row.get(title_col, "") if hasattr(row, "get") else ""
    if isinstance(title, str) and title:
        toks.append("[title]")
        toks.extend(re.findall(r"[a-z0-9]+", title.lower())[:20])
    return " ".join(toks)


def html_to_content_text(html: str, page_url: str | None = None, max_text_chars: int = 1500) -> str:
    """Structure + visible-text summary of an HTML string. Pure parsing, no network, no JS."""
    raw = (html or "")[:MAX_HTML_CHARS]
    low = raw.lower()
    page_host = host_of(page_url) if page_url else ""
    soup = BeautifulSoup(raw, "lxml")
    toks: list[str] = []

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    toks.append("[title]")
    toks.extend(re.findall(r"[a-z0-9]+", title.lower())[:20])

    forms = soup.find_all("form")
    toks.append(f"[n_forms_{min(len(forms), 5)}]")
    for f in forms:
        toks.append("[form]")
        action = (f.get("action") or "").strip()
        if action.startswith(("http://", "https://", "//")):
            ah = host_of(action if "://" in action else "http:" + action)
            toks.append("[form_external]" if page_host and ah != page_host else "[form_absolute]")

    for inp in soup.find_all("input"):
        typ = (inp.get("type") or "text").lower()
        toks.append(f"[input_{re.sub(r'[^a-z]', '', typ) or 'text'}]")
    toks.append(f"[n_iframes_{min(len(soup.find_all('iframe')), 3)}]")
    if re.search(r"window\.open|showmodaldialog", low):
        toks.append("[popup_script]")

    text = soup.get_text(" ", strip=True).lower()
    for m in CUE_RE.finditer(text):
        if m.group(3) in PROVIDERS:
            toks.append(f"[sso_cue_{m.group(3)}]")
    for p in PROVIDERS:
        if p in text:
            toks.append(f"[mentions_{p}]")
    toks.extend(re.findall(r"[a-z0-9]+", text[:max_text_chars]))
    return " ".join(toks)

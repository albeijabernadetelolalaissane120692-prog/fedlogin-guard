"""URL utilities: parsing, lexical features and URL-level robustness augmentation.

Everything here works on strings only. Nothing is fetched or resolved.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from urllib.parse import urlsplit, urlunsplit
import tldextract

import numpy as np

SECOND_LEVEL = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}
LOGIN_KEYWORDS = ("login", "signin", "sign-in", "logon", "verify", "account", "secure",
                  "oauth", "sso", "auth", "password", "update", "confirm")
# Federated identity providers whose names phishing URLs commonly imitate.
FEDERATED_BRANDS = ("google", "microsoft", "facebook", "apple", "github", "linkedin",
                    "amazon", "twitter", "okta", "yahoo", "dropbox", "paypal")

_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_URL_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)?([^/?#]*)(.*)$", re.S)
_PORT_RE = re.compile(r"^(.*?)(:\d+)?$")

# ASCII-only look-alike swaps (keeps the character tokenizer's vocabulary closed).
CONFUSABLES = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5", "m": "rn", "w": "vv"}
TRICK_SUBDOMAINS = ("login", "secure", "accounts", "signin", "sso", "auth")
TRICK_PREFIXES = ("accounts.google.com", "login.microsoftonline.com", "github.com", "appleid.apple.com")


def normalize_url(url: str, max_len: int = 200) -> str:
    value = str(url).strip()

    try:
        parts = urlsplit(value)

        if parts.scheme and parts.netloc and parts.hostname:
            authority = parts.netloc
            userinfo, separator, hostport = authority.rpartition("@")

            if hostport.startswith("["):
                end = hostport.find("]")
                if end != -1:
                    hostport = (
                        "[" + hostport[1:end].lower() + "]" + hostport[end + 1:]
                    )
            else:
                host, colon, port = hostport.partition(":")
                hostport = host.lower() + colon + port

            authority = userinfo + separator + hostport

            # Treat an empty root path and "/" as the same URL.
            normalized_path = "" if parts.path == "/" else parts.path

            value = urlunsplit((
                parts.scheme.lower(),
                authority,
                normalized_path,
                parts.query,
                parts.fragment,
            ))
    except ValueError:
        pass

    return value[:max_len]


def host_of(url: str) -> str:
    u = str(url).strip()
    if "://" not in u:
        u = "http://" + u
    try:
        return (urlsplit(u).hostname or "").lower()
    except ValueError:
        return ""


def is_ip(host: str) -> bool:
    return bool(_IP_RE.match(host))


# Use the bundled Public Suffix List; do not download it at runtime.
_TLD_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True,
)


def registered_domain(host: str) -> str:
    """Return the registrable domain using public and private suffix rules."""
    host = str(host).lower().strip(".")

    if not host or is_ip(host):
        return host

    result = _TLD_EXTRACT(host)

    return result.top_domain_under_public_suffix or host

def detect_brand(url: str, brands: tuple[str, ...] = FEDERATED_BRANDS) -> str:
    """Brand keyword found in the URL, or '' (used for unseen-brand splits)."""
    low = str(url).lower()
    for b in brands:
        if b in low:
            return b
    return ""


# ---------------------------------------------------------------- augmentation
def _split_url(url: str) -> tuple[str, str, str, str]:
    m = _URL_RE.match(url)
    scheme, netloc, rest = m.group(1) or "", m.group(2), m.group(3)
    pm = _PORT_RE.match(netloc)
    return scheme, pm.group(1), pm.group(2) or "", rest


def _rebuild(scheme: str, host: str, port: str, rest: str) -> str:
    return f"{scheme}{host}{port}{rest}"


def _with_label(host: str, new_label: str) -> str:
    reg = registered_domain(host)
    label = reg.split(".")[0]
    if not reg or host.endswith(reg) is False or is_ip(host):
        return host
    return host[: len(host) - len(reg)] + new_label + reg[len(label):]


def apply_confusables(url: str, rng: random.Random, prob: float = 0.15) -> str:
    scheme, host, port, rest = _split_url(url)
    reg = registered_domain(host)
    if not reg or is_ip(host):
        return url
    label = reg.split(".")[0]
    new = "".join(CONFUSABLES[c] if c in CONFUSABLES and rng.random() < prob else c for c in label)
    return _rebuild(scheme, _with_label(host, new), port, rest)


def add_subdomain_trick(url: str, rng: random.Random) -> str:
    scheme, host, port, rest = _split_url(url)
    if not host or is_ip(host):
        return url
    if rng.random() < 0.5:
        host = f"{rng.choice(TRICK_SUBDOMAINS)}.{host}"
    else:
        host = f"{rng.choice(TRICK_PREFIXES)}.{host}"
    return _rebuild(scheme, host, port, rest)


def insert_hyphen(url: str, rng: random.Random) -> str:
    scheme, host, port, rest = _split_url(url)
    reg = registered_domain(host)
    if not reg or is_ip(host):
        return url
    label = reg.split(".")[0]
    if len(label) >= 4 and rng.random() < 0.5:
        pos = rng.randint(2, len(label) - 2)
        new = label[:pos] + "-" + label[pos:]
    else:
        new = label + "-" + rng.choice(("login", "secure", "verify", "support"))
    return _rebuild(scheme, _with_label(host, new), port, rest)


def augment_url(url: str, rng: random.Random, homoglyph_prob: float = 0.15,
                subdomain_prob: float = 0.15, hyphen_prob: float = 0.15) -> str:
    out = url
    if rng.random() < 0.5:
        out = apply_confusables(out, rng, homoglyph_prob * 2)
    if rng.random() < subdomain_prob * 2:
        out = add_subdomain_trick(out, rng)
    if rng.random() < hyphen_prob * 2:
        out = insert_hyphen(out, rng)
    return out


# ------------------------------------------------------------ lexical features
def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


LEXICAL_FEATURE_NAMES = (
    "url_len", "host_len", "path_len", "n_dots", "n_hyphens", "n_digits", "n_at", "n_slash",
    "n_query_params", "n_subdomains", "has_ip", "is_https", "digit_ratio", "entropy",
    "host_entropy", "n_login_keywords", "has_brand_in_host", "brand_not_registered",
    "has_port", "has_punycode",
)


def lexical_features(url: str) -> list[float]:
    u = str(url)
    host = host_of(u)
    reg = registered_domain(host)
    parts = urlsplit(u if "://" in u else "http://" + u) if host else None
    path = parts.path if parts else ""
    query = parts.query if parts else ""
    low = u.lower()
    brand = detect_brand(host)
    n_sub = max(len(host.split(".")) - len(reg.split(".")), 0) if host and not is_ip(host) else 0
    return [
        len(u), len(host), len(path), u.count("."), u.count("-"),
        sum(ch.isdigit() for ch in u), u.count("@"), u.count("/"),
        len([q for q in query.split("&") if q]), n_sub, float(is_ip(host)),
        float(low.startswith("https")), sum(ch.isdigit() for ch in u) / max(len(u), 1),
        _entropy(u), _entropy(host),
        sum(k in low for k in LOGIN_KEYWORDS),
        float(bool(brand)), float(bool(brand) and brand not in reg),
        float(bool(re.search(r":\d+(/|$)", u.split("//")[-1].split("/")[0]))),
        float("xn--" in low),
    ]


def lexical_matrix(urls) -> np.ndarray:
    return np.asarray([lexical_features(u) for u in urls], dtype=np.float64)

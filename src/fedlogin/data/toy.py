"""Tiny synthetic table for smoke tests ONLY. Results on it mean nothing.

It contains URL strings and page-feature tokens (e.g. 'haspasswordfield_1'). It does NOT
generate pages or HTML, and nothing here imitates a real sign-in page.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .urls import FEDERATED_BRANDS, registered_domain, host_of

_WORDS = ["river", "stone", "maple", "cloud", "orbit", "pixel", "harbor", "linen", "cedar",
          "amber", "delta", "forest", "quartz", "violet", "summit", "meadow", "falcon", "ripple"]
_TLDS_LEGIT = ["com", "org", "net", "edu", "io"]
_TLDS_PHISH = ["xyz", "top", "info", "click", "site", "com"]
_KW = ["login", "signin", "verify", "secure", "account", "update"]


def make_toy_dataset(n: int = 1200, seed: int = 0, noise: float = 0.08) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        phish = int(rng.random() < 0.45)
        w1, w2 = rng.choice(_WORDS, 2)
        if phish:
            brand = str(rng.choice(FEDERATED_BRANDS))
            tld = str(rng.choice(_TLDS_PHISH))
            host = f"{brand}-{rng.choice(_KW)}-{w1}{rng.integers(10, 999)}.{tld}"
            if rng.random() < 0.4:
                host = f"{rng.choice(_KW)}.{brand}.com.{w2}{i}.{tld}"
            url = f"http://{host}/{rng.choice(_KW)}.php?id={rng.integers(1000, 99999)}"
            content = ("haspasswordfield_1 hassubmitbutton_1 hashiddenfields_1 "
                       "hasexternalformsubmit_%d noofexternalref_b%d hasfavicon_0 [title] %s %s"
                       % (rng.random() < 0.7, rng.integers(3, 7), rng.choice(_KW), brand))
        else:
            brand = ""
            tld = str(rng.choice(_TLDS_LEGIT))
            host = f"www.{w1}{w2}{i}.{tld}"
            url = f"https://{host}/{rng.choice(_WORDS)}/{rng.choice(_WORDS)}"
            content = ("haspasswordfield_%d hassubmitbutton_%d hashiddenfields_0 "
                       "hasexternalformsubmit_0 noofexternalref_b%d hasfavicon_1 hascopyrightinfo_1 "
                       "[title] %s %s" % (rng.random() < 0.25, rng.random() < 0.4,
                                          rng.integers(0, 4), w1, w2))
        label = phish
        if rng.random() < noise:  # label-independent noise so it is not trivially separable
            content = content.replace("haspasswordfield_1", "haspasswordfield_0")
            url = url.replace("login", "info")
        rows.append({"url": url, "content": content, "label": label,
                     "domain": registered_domain(host_of(url)), "brand": brand,
                     "timestamp": i})
    return pd.DataFrame(rows)

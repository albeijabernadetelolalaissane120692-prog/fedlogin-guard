"""Load a labelled table and prepare leakage-aware train/val/test splits.

Internal convention everywhere in this repo: label 1 = phishing (positive class), 0 = legitimate.

PhiUSIIL (UCI, CC BY 4.0) stores 1 = legitimate, 0 = phishing; the loader flips it. Check this
against the dataset page when you download it - the column names used below come from the
published description and were NOT verified against the file in this environment.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from . import split as splitmod
from .content import PHIUSIIL_PAGE_COLS, row_to_content_text
from .toy import make_toy_dataset
from .urls import augment_url, detect_brand, host_of, normalize_url, registered_domain


def load_phiusiil(path: str | Path, limit: int | None = None, flip_label: bool = True, url_only: bool = False) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download PhiUSIIL_Phishing_URL_Dataset.csv from the UCI repository "
            "(search 'PhiUSIIL Phishing URL Dataset') and put it in data/raw/.")
    columns = ["URL", "label"] if url_only else None
    raw = pd.read_csv(path, nrows=limit, usecols=columns)
    missing = [c for c in ("URL", "label") if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Columns found: {list(raw.columns)}")
    if not url_only:
        page_cols = [c for c in PHIUSIIL_PAGE_COLS if c in raw.columns]
        if not page_cols:
            raise ValueError("None of the expected page-derived columns were found; "
                             f"columns found: {list(raw.columns)}")
    df = pd.DataFrame({"url": raw["URL"].astype(str)})
    lab = raw["label"].astype(int)
    df["label"] = (1 - lab) if flip_label else lab
    if not url_only:
        df["content"] = [row_to_content_text(r) for r in raw.to_dict("records")]
    return _finish(df)


def load_generic(path: str | Path, limit: int | None = None) -> pd.DataFrame:
    """CSV with columns url,label(1=phish) and optionally content, domain, timestamp, brand."""
    raw = pd.read_csv(path, nrows=limit)
    for c in ("url", "label"):
        if c not in raw.columns:
            raise ValueError(f"Missing column {c!r}. Columns found: {list(raw.columns)}")
    if "content" not in raw.columns:
        raw["content"] = ""
    return _finish(raw)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["url"] = df["url"].astype(str).map(normalize_url)
    if "content" not in df.columns:
        df["content"] = ""
    df["content"] = df["content"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    # Exclude normalized URLs that have conflicting labels.
    conflicting = df.groupby("url")["label"].transform("nunique") > 1
    df = df.loc[~conflicting].copy()

    if "domain" not in df.columns:
        df["domain"] = df["url"].map(lambda u: registered_domain(host_of(u)))
    if "brand" not in df.columns:
        df["brand"] = df["url"].map(detect_brand)
    return df.drop_duplicates(subset=["url"]).reset_index(drop=True)


def load_dataset(cfg, toy: bool = False) -> pd.DataFrame:
    if toy:
        return make_toy_dataset(seed=cfg.seed)
    d = cfg.data
    if d.format == "phiusiil":
        return load_phiusiil(d.csv_path, d.limit, url_only=(cfg.model.mode == "url_only"))
    if d.format == "generic":
        return load_generic(d.csv_path, d.limit)
    raise ValueError(f"unknown data.format {d.format!r}")


def make_splits(df: pd.DataFrame, cfg):
    s = cfg.data.split
    fr = tuple(s.fractions)
    if s.method == "group":
        idx = splitmod.group_split(df[s.group_col], fr, cfg.seed)
    elif s.method == "time":
        if not s.time_col or s.time_col not in df.columns:
            raise ValueError("split.method=time needs data.split.time_col naming a column")
        idx = splitmod.time_split(df[s.time_col], fr)
    elif s.method == "brand":
        idx = splitmod.brand_split(df["brand"], df[s.group_col], s.heldout_brands, fr, cfg.seed)
    else:
        raise ValueError(f"unknown split.method {s.method!r}")
    splitmod.assert_disjoint(*idx)
    return tuple(df.iloc[i].reset_index(drop=True) for i in idx)


def augment_train(train: pd.DataFrame, cfg) -> pd.DataFrame:
    """Add URL-variant copies of some training phishing rows (strings only; content unchanged)."""
    a = cfg.data.augment
    rng = random.Random(cfg.seed)
    pos = train[train["label"] == 1]
    sample = pos.sample(frac=min(max(a.copy_fraction, 0.0), 1.0), random_state=cfg.seed)
    new = sample.copy()
    new["url"] = [augment_url(u, rng, a.homoglyph_prob, a.subdomain_prob, a.hyphen_prob)
                  for u in sample["url"]]
    new = new[new["url"].values != sample["url"].values]
    return pd.concat([train, new], ignore_index=True)


def prepare_splits(cfg, toy: bool = False, augment: bool = True):
    df = load_dataset(cfg, toy=toy)
    train, val, test = make_splits(df, cfg)
    if augment:
        train = augment_train(train, cfg)
    return train, val, test

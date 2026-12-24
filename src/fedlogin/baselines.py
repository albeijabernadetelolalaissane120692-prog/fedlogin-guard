"""Non-Transformer baselines. Each exposes fit(df) and score(df) -> P(phishing)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data.urls import host_of, lexical_matrix, registered_domain


class Blocklist:
    """Exact registered-domain lookup of training phishing domains (what a static list does)."""
    name = "blocklist"

    def fit(self, df):
        self.bad = set(df.loc[df["label"] == 1, "url"].map(lambda u: registered_domain(host_of(u))))
        return self

    def score(self, df):
        return np.asarray([float(registered_domain(host_of(u)) in self.bad) for u in df["url"]])


class LexicalRF:
    name = "lexical_random_forest"

    def __init__(self, seed=42, n_estimators=200):
        self.m = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=seed,
                                        class_weight="balanced_subsample")

    def fit(self, df):
        self.m.fit(lexical_matrix(df["url"]), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(lexical_matrix(df["url"]))[:, 1]


class CharNgramLR:
    name = "url_char_ngram_logreg"

    def __init__(self, seed=42):
        self.v = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=200_000,
                                 sublinear_tf=True, lowercase=True)
        self.m = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)

    def fit(self, df):
        self.m.fit(self.v.fit_transform(df["url"]), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(self.v.transform(df["url"]))[:, 1]


class ContentLR:
    name = "content_tfidf_logreg"

    def __init__(self, seed=42):
        self.v = TfidfVectorizer(token_pattern=r"\[[a-z0-9_]+\]|[a-z0-9_]+", max_features=100_000,
                                 sublinear_tf=True)
        self.m = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)

    def fit(self, df):
        self.m.fit(self.v.fit_transform(df["content"]), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(self.v.transform(df["content"]))[:, 1]


class FusedLR:
    """URL char n-grams + content tokens in one linear model (the non-neural fusion baseline)."""
    name = "fused_tfidf_logreg"

    def __init__(self, seed=42):
        self.vu = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=150_000,
                                  sublinear_tf=True)
        self.vc = TfidfVectorizer(token_pattern=r"\[[a-z0-9_]+\]|[a-z0-9_]+", max_features=50_000,
                                  sublinear_tf=True)
        self.m = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)

    def _x(self, df, fit=False):
        if fit:
            return hstack([self.vu.fit_transform(df["url"]), self.vc.fit_transform(df["content"])]).tocsr()
        return hstack([self.vu.transform(df["url"]), self.vc.transform(df["content"])]).tocsr()

    def fit(self, df):
        self.m.fit(self._x(df, fit=True), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(self._x(df))[:, 1]


def all_baselines(seed=42):
    return [Blocklist(), LexicalRF(seed), CharNgramLR(seed), ContentLR(seed), FusedLR(seed)]

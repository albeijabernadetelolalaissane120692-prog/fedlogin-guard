import random

import numpy as np
import pytest

from fedlogin.data import split as sp
from fedlogin.data.content import html_to_content_text, row_to_content_text
from fedlogin.data.toy import make_toy_dataset
from fedlogin.data.tokenizers import CLS, PAD, CharTokenizer, HashTokenizer
from fedlogin.data.urls import (add_subdomain_trick, apply_confusables, host_of, insert_hyphen,
                                lexical_features, LEXICAL_FEATURE_NAMES, normalize_url, registered_domain)


def test_registered_domain():
    assert registered_domain("a.b.example.com") == "example.com"
    assert registered_domain("login.example.co.uk") == "example.co.uk"
    assert registered_domain("192.168.1.1") == "192.168.1.1"
    assert host_of("HTTP://User@Evil.Example.com:8080/x") == "evil.example.com"
    assert host_of("http://[bad") == ""

def test_normalize_url_preserves_security_features():
    url = "https://example.com/Login/?next=https://other.com"
    result = normalize_url(url)
    assert result == "https://example.com/Login/?next=https://other.com"
    assert "/Login/" in result
    assert "?next=" in result

def test_normalize_url_truncates_to_max_length():
    url = "https://example.com/" + "a" * 300
    assert len(normalize_url(url, max_len=200)) == 200

def test_normalize_url_removes_root_trailing_slash():
    assert normalize_url("https://www.google.com") == "https://www.google.com"
    assert normalize_url("https://www.google.com/") == "https://www.google.com"
    assert normalize_url("https://www.google.com/login/") == "https://www.google.com/login/"

def test_augmentation_changes_host_only():
    rng = random.Random(1)
    url = "https://github-login.example.com:8443/a/b?x=1"
    for fn in (lambda u: apply_confusables(u, rng, 1.0), lambda u: add_subdomain_trick(u, rng),
               lambda u: insert_hyphen(u, rng)):
        out = fn(url)
        assert out.endswith(":8443/a/b?x=1")
        assert out.startswith("https://")
    assert apply_confusables("https://example.com/p", rng, 1.0) != "https://example.com/p"
    ip = "http://10.0.0.1/login"
    assert apply_confusables(ip, rng, 1.0) == ip and insert_hyphen(ip, rng) == ip


def test_lexical_features_shape_zand_ip():
    f = lexical_features("http://192.168.0.1/login.php")
    assert len(f) == len(LEXICAL_FEATURE_NAMES)
    assert f[LEXICAL_FEATURE_NAMES.index("has_ip")] == 1.0
    assert len(lexical_features("")) == len(LEXICAL_FEATURE_NAMES)


def test_group_split_no_group_leak_and_sizes():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 300, 5000)
    tr, va, te = sp.group_split(groups, seed=1)
    sp.assert_disjoint(tr, va, te)
    assert len(tr) + len(va) + len(te) == 5000
    assert not (set(groups[tr]) & set(groups[te]))
    assert not (set(groups[tr]) & set(groups[va]))
    assert 0.6 < len(tr) / 5000 < 0.8


def test_time_and_brand_split():
    ts = np.arange(100)[::-1]
    tr, va, te = sp.time_split(ts)
    assert ts[tr].max() < ts[te].min()
    brands = np.array(["a", "b", ""] * 40)
    groups = np.arange(120)
    tr, va, te = sp.brand_split(brands, groups, ["a"])
    assert set(brands[te]) == {"a"} and "a" not in set(brands[tr]) | set(brands[va])
    with pytest.raises(ValueError):
        sp.brand_split(brands, groups, ["zzz"])


def test_tokenizers():
    ct = CharTokenizer(max_len=10)
    ids, mask = ct.encode_batch(["http://a.b", "x", "é" * 30])
    assert ids.shape == (3, 10) and mask.shape == (3, 10)
    assert ids[0, 0] == CLS and (ids[1, 2:] == PAD).all() and mask[1].sum() == 2
    assert ids.max() < ct.vocab_size
    ht = HashTokenizer(1000, 8)
    a, _ = ht.encode("haspasswordfield_1 [form_external] login")
    b, _ = ht.encode("haspasswordfield_1 [form_external] login")
    assert a == b and max(a) < 1000 and a[0] == CLS


def test_content_html_is_parsed_not_executed():
    html = ("<html><title>Sign in</title><body><form action='http://other.example/post'>"
            "<input type=password><input type=hidden></form>"
            "<p>Continue with Google</p><script>window.open('x')</script></body></html>")
    t = html_to_content_text(html, page_url="http://site.example/login")
    for tok in ("[form_external]", "[input_password]", "[input_hidden]", "[sso_cue_google]", "[popup_script]"):
        assert tok in t
    assert isinstance(html_to_content_text(""), str)


def test_row_to_content_text():
    t = row_to_content_text({"HasPasswordField": 1, "NoOfJS": 37, "Title": "Log In Now"})
    assert "haspasswordfield_1" in t and "noofjs_b5" in t and "log" in t


def test_toy_dataset_and_pipeline_end_to_end():
    from fedlogin.baselines import all_baselines
    from fedlogin.config import load_config
    from fedlogin.data.loaders import prepare_splits
    from fedlogin.evaluate import full_report
    import pathlib
    cfg = load_config(pathlib.Path(__file__).parents[1] / "configs" / "default.yaml")
    train, val, test = prepare_splits(cfg, toy=True)
    assert set(train.domain).isdisjoint(set(test.domain))
    assert set(val.domain).isdisjoint(set(test.domain))
    assert train.label.nunique() == 2
    for m in all_baselines(0):
        m.fit(train)
        rep = full_report(m.score(val), val.label, m.score(test), test.label)
        assert 0.0 <= rep["test_roc_auc"] <= 1.0
    df = make_toy_dataset(200, seed=3)
    assert df.label.isin([0, 1]).all()

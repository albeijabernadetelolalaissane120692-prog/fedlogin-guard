import pathlib

import pytest

torch = pytest.importorskip("torch")

from fedlogin.config import load_config  # noqa: E402
from fedlogin.data.loaders import prepare_splits  # noqa: E402
from fedlogin.models.builder import build_model  # noqa: E402
from fedlogin.models.train import encode_frame, evaluate_model, predict, train_model  # noqa: E402

CFG = pathlib.Path(__file__).parents[1] / "configs" / "default.yaml"


def _cfg(mode):
    return load_config(CFG, {"model": {"mode": mode, "url": {"d_model": 32, "n_layers": 1},
                                       "content": {"d_model": 32, "n_layers": 1}, "fusion_hidden": 32},
                             "train": {"epochs": 3, "batch_size": 64}})


@pytest.mark.parametrize("mode", ["url_only", "content_only", "fused"])
def test_forward_shapes_and_padding_invariance(mode):
    cfg = _cfg(mode)
    model, ut, ct = build_model(cfg)
    model.eval()
    ids_u, m_u = ut.encode_batch(["http://a.com/x", "https://b.org"])
    ids_c, m_c = ct.encode_batch(["haspasswordfield_1", "x y z"])
    t = lambda a: torch.from_numpy(a)
    out = model(t(ids_u), t(m_u), t(ids_c), t(m_c))
    assert out.shape == (2,)
    # padding positions must not change the result
    ids_u2 = ids_u.copy(); ids_u2[~m_u] = 7
    out2 = model(t(ids_u2), t(m_u), t(ids_c), t(m_c))
    assert torch.allclose(out, out2, atol=1e-5)


def test_ablation_builds_only_needed_branches():
    m_u, _, _ = build_model(_cfg("url_only"))
    m_c, _, _ = build_model(_cfg("content_only"))
    assert m_u.content_enc is None and m_c.url_enc is None


def test_learns_toy_data():
    cfg = _cfg("fused")
    train, val, test = prepare_splits(cfg, toy=True)
    model, ut, ct = build_model(cfg)
    d = [encode_frame(x, ut, ct) for x in (train, val, test)]
    hist = train_model(model, d[0], d[1], cfg, "cpu", log=lambda *_: None)
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    rep = evaluate_model(model, d[1], d[2], cfg)
    assert rep["test_roc_auc"] > 0.9
    p = predict(model, d[2], "cpu")
    assert ((p >= 0) & (p <= 1)).all()

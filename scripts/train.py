#!/usr/bin/env python
"""Train and evaluate the Transformer model (needs torch).

  python scripts/train.py --toy -o train.epochs=2 -o model.mode=fused
  python scripts/train.py -o model.mode=url_only            # ablation
  python scripts/train.py -o model.mode=content_only        # ablation
  python scripts/train.py -o data.split.method=brand        # unseen-brand test
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from fedlogin.config import load_config, parse_overrides  # noqa: E402
from fedlogin.data.loaders import prepare_splits  # noqa: E402
from fedlogin.evaluate import measure_latency  # noqa: E402
from fedlogin.models.builder import build_model  # noqa: E402
from fedlogin.models.train import (encode_frame, evaluate_model, predict, save_run,  # noqa: E402
                                   train_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("-o", "--override", action="append", default=[])
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config, parse_overrides(a.override))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, test = prepare_splits(cfg, toy=a.toy)
    model, url_tok, c_tok = build_model(cfg)
    print(f"device={device} mode={cfg.model.mode} params={sum(p.numel() for p in model.parameters()):,} "
          f"train={len(train)} val={len(val)} test={len(test)}")
    d_train, d_val, d_test = (encode_frame(d, url_tok, c_tok, mode=cfg.model.mode)
                              for d in (train, val, test))

    history = train_model(model, d_train, d_val, cfg, device)
    report = evaluate_model(model, d_val, d_test, cfg, device)

    one = {k: v[:1] for k, v in d_test.items()}   # one page, tokenised: model latency only
    report["latency_model_only"] = measure_latency(
        lambda: predict(model, one, device), cfg.eval.latency_runs)
    f = report["at_best_val_f1"]
    print(f"TEST roc_auc={report['test_roc_auc']:.4f} F1={f['f1']:.4f} "
          f"P={f['precision']:.4f} R={f['recall']:.4f} FPR={f['fpr']:.4f} "
          f"latency p95={report['latency_model_only']['p95_ms']:.1f} ms")
    out = a.out or str(ROOT / "results" / f"run_{cfg.model.mode}_{cfg.data.split.method}")
    save_run(out, cfg, model, history, report)
    print("saved to", out)
    if a.toy:
        print("TOY DATA: smoke test only, not results.")


if __name__ == "__main__":
    main()

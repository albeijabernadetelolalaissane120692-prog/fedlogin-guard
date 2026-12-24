#!/usr/bin/env python
"""Run all non-neural baselines and write results/baselines.json + a markdown table.

  python scripts/run_baselines.py --toy                      # smoke test (numbers are meaningless)
  python scripts/run_baselines.py -o data.limit=20000        # real data, quick
  python scripts/run_baselines.py -o data.split.method=brand # unseen-brand test
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fedlogin.baselines import all_baselines  # noqa: E402
from fedlogin.config import load_config, ns_to_dict, parse_overrides  # noqa: E402
from fedlogin.data.loaders import prepare_splits  # noqa: E402
from fedlogin.evaluate import full_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("-o", "--override", action="append", default=[])
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()

    cfg = load_config(a.config, parse_overrides(a.override))
    train, val, test = prepare_splits(cfg, toy=a.toy)
    print(f"train={len(train)} val={len(val)} test={len(test)} "
          f"(phishing rate train={train.label.mean():.3f} test={test.label.mean():.3f})")

    results = {"config": ns_to_dict(cfg), "toy": a.toy, "models": {}}
    for m in all_baselines(cfg.seed):
        m.fit(train)
        rep = full_report(m.score(val), val["label"], m.score(test), test["label"],
                          cfg.eval.target_recalls, cfg.eval.target_fprs)
        results["models"][m.name] = rep
        f = rep["at_best_val_f1"]
        print(f"{m.name:28s} AUC={rep['test_roc_auc']:.4f} F1={f['f1']:.4f} FPR={f['fpr']:.4f}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(results, indent=2))
    lines = ["| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR |", "|---|---|---|---|---|---|---|"]
    for name, r in results["models"].items():
        f = r["at_best_val_f1"]
        lines.append(f"| {name} | {r['test_roc_auc']:.4f} | {r['test_pr_auc']:.4f} | {f['f1']:.4f} | "
                     f"{f['precision']:.4f} | {f['recall']:.4f} | {f['fpr']:.4f} |")
    (out / "baselines.md").write_text("\n".join(lines) + "\n")
    if a.toy:
        print("\nTOY DATA: these numbers are a smoke test, not results.")


if __name__ == "__main__":
    main()

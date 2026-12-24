"""Training + scoring loop. Requires torch."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ..evaluate import full_report


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_frame(df, url_tok, c_tok, mode='fused'):
    """Tokenise data; keep URL-only runs free of unused content features."""
    u_ids, u_mask = url_tok.encode_batch(df["url"].tolist())
    if mode == 'url_only':
        c_ids = np.zeros((len(df), 1), dtype=np.int32)
        c_mask = np.zeros((len(df), 1), dtype=bool)
    else:
        c_ids, c_mask = c_tok.encode_batch(df["content"].tolist())
    return {"u": torch.from_numpy(u_ids), "um": torch.from_numpy(u_mask),
            "c": torch.from_numpy(c_ids), "cm": torch.from_numpy(c_mask),
            "y": torch.tensor(df["label"].to_numpy(), dtype=torch.float32)}


def _batches(data, bs, shuffle, gen=None):
    n = len(data["y"])
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        yield {k: v[j] for k, v in data.items()}


@torch.no_grad()
def predict(model, data, device, bs=256) -> np.ndarray:
    model.eval()
    out = []
    for b in _batches(data, bs, False):
        logit = model(b["u"].to(device=device, dtype=torch.long), b["um"].to(device=device, dtype=torch.bool),
                      b["c"].to(device=device, dtype=torch.long), b["cm"].to(device=device, dtype=torch.bool))
        out.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(out)


def train_model(model, train_data, val_data, cfg, device="cpu", log=print):
    t = cfg.train
    set_seed(cfg.seed)
    model.to(device)
    y = train_data["y"]
    pos_weight = torch.tensor(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    steps_per_epoch = (len(y) + t.batch_size - 1) // t.batch_size
    total = steps_per_epoch * t.epochs
    warm = max(int(t.warmup_ratio * total), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(total - warm, 1)))
    gen = torch.Generator().manual_seed(cfg.seed)

    best_auc, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(t.epochs):
        model.train()
        run = 0.0
        for b in _batches(train_data, t.batch_size, True, gen):
            opt.zero_grad()
            logit = model(b["u"].to(device=device, dtype=torch.long), b["um"].to(device=device, dtype=torch.bool),
                          b["c"].to(device=device, dtype=torch.long), b["cm"].to(device=device, dtype=torch.bool))
            loss = loss_fn(logit, b["y"].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.detach().item() * len(b["y"])
        scores = predict(model, val_data, device)
        yv = val_data["y"].numpy().astype(int)
        auc = float(roc_auc_score(yv, scores)) if yv.min() != yv.max() else float("nan")
        history.append({"epoch": epoch + 1, "train_loss": run / len(y), "val_auc": auc})
        log(f"epoch {epoch + 1}/{t.epochs} loss={run / len(y):.4f} val_auc={auc:.4f}")
        if auc > best_auc:
            best_auc, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= t.patience:
                log("early stopping")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def evaluate_model(model, val_data, test_data, cfg, device="cpu") -> dict:
    sv, st = predict(model, val_data, device), predict(model, test_data, device)
    return full_report(sv, val_data["y"].numpy(), st, test_data["y"].numpy(),
                       cfg.eval.target_recalls, cfg.eval.target_fprs)


def save_run(out_dir, cfg, model, history, report):
    from ..config import ns_to_dict
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "report.json").write_text(json.dumps(
        {"config": ns_to_dict(cfg), "history": history, "report": report}, indent=2))

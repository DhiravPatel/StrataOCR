"""T-052 diagnostic: can the layout trainer learn a tiny rare class? Overfit pages that contain it; trace learning.

Every --trace-every steps (and at step 1) it records, on the un-jittered epoch-0 samples: the class's mean
probability on its own target pixels, the fraction of those pixels where it wins the argmax, the mean logit gap to
the best other class, and which class wins there instead. JSON lines to --out.
Diagnostic only: nothing it trains is exported.

  .venv/bin/python scripts/layout_overfit_trace.py --mode full --steps 800 --out trace.jsonl
Modes:
- full: the trainer's loss;
- ce_only: weighted CE without Dice;
- class_mean: CE averaged per present class plus Dice (candidate fix);
- weighted: the class weight given by --weight;
- --init: start from an artifact (fine-tune).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from strataocr.layout.model import LayoutConfig, StrataLayoutNet
from strataocr.training.layout import LayoutPageDataset, LayoutTrainer, load_layout_config


def class_mean_loss(logits, target, background_weight: float):
    ce_px = F.cross_entropy(logits, target, reduction="none")
    present = [c for c in range(logits.shape[1]) if bool((target == c).any())]
    terms = [ce_px[target == c].mean() * (background_weight if c == 0 else 1.0) for c in present]
    probs = torch.softmax(logits, 1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    inter, denom = (probs * onehot)[:, 1:].sum((0, 2, 3)), (probs + onehot)[:, 1:].sum((0, 2, 3))
    pres = onehot[:, 1:].sum((0, 2, 3)) > 0
    dice = 1 - (2 * inter + 1) / (denom + 1)
    return torch.stack(terms).mean() + (dice[pres].mean() if pres.any() else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "ce_only", "class_mean", "weighted"], default="full")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="configs/layout/smoke.yaml")
    ap.add_argument("--manifest", default="datasets/synthetic/strata-synth-layout-r2/manifest.yaml")
    ap.add_argument("--cls", default="page_number")
    ap.add_argument("--pages", type=int, default=16)
    ap.add_argument("--weight", type=float, default=10.0)
    ap.add_argument("--input-long-side", type=int)
    ap.add_argument("--init", help="artifact dir to start from (fine-tune diagnostic)")
    ap.add_argument("--trace-every", type=int, default=100)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()

    cfg = load_layout_config(a.config)
    if a.input_long_side:
        cfg.model.input_long_side = a.input_long_side
    torch.manual_seed(0)
    ds = LayoutPageDataset(Path(a.manifest), "train", cfg, 42)
    ds.records = [r for r in ds.records if any(g.level == "block" and g.category == a.cls for g in r.regions)][
        : a.pages
    ]
    mc = cfg.model
    classes = ["background", *mc.classes]
    k = classes.index(a.cls)
    model = StrataLayoutNet(
        LayoutConfig(
            classes=list(mc.classes),
            channels=list(mc.channels),
            fpn_channels=mc.fpn_channels,
            input_long_side=mc.input_long_side,
        )
    ).to(a.device)
    if a.init:
        from strataocr.registry.checkpoint import load_artifact

        state, _, _ = load_artifact(a.init)
        model.load_state_dict(state, strict=True)
    tr = object.__new__(LayoutTrainer)
    tr.cfg = cfg
    tr.class_weights = None
    if a.mode == "weighted":
        tr.class_weights = [1.0] * len(classes)
        tr.class_weights[k] = a.weight
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    fixed = [ds[(i, 0)] for i in range(len(ds))]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for step in range(1, a.steps + 1):
            model.train()
            idx = np.random.default_rng(step).choice(len(ds), min(4, len(ds)), replace=False)
            xs, ys = zip(*[(ds[(int(i), step)][0], ds[(int(i), step)][1]) for i in idx], strict=True)
            logits, target = model(torch.stack(xs).to(a.device)), torch.stack(ys).to(a.device)
            if a.mode == "class_mean":
                loss = class_mean_loss(logits, target, cfg.data.background_weight)
            elif a.mode == "ce_only":
                w = torch.ones(logits.shape[1], device=logits.device)
                w[0] = cfg.data.background_weight
                loss = F.cross_entropy(logits, target, weight=w)
            else:
                loss = tr._loss(logits, target, None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % a.trace_every and step != 1:
                continue
            model.eval()
            with torch.no_grad():
                p, win, tot, gaps, winners = [], 0, 0, [], np.zeros(len(classes))
                for x, t, _ in fixed:
                    lg = model(x[None].to(a.device))[0].float().cpu().numpy()
                    m = t.numpy() == k
                    if not m.any():
                        continue
                    e = np.exp(lg - lg.max(0))
                    pr = e / e.sum(0)
                    tot += int(m.sum())
                    p.append(float(pr[k][m].mean()))
                    am = pr.argmax(0)[m]
                    win += int((am == k).sum())
                    winners += np.bincount(am, minlength=len(classes))
                    gaps.append(float((lg[k][m] - np.delete(lg, k, axis=0).max(0)[m]).mean()))
            fh.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(float(loss), 4),
                        "p_on_target": round(float(np.mean(p)), 4),
                        "argmax_frac": round(win / max(tot, 1), 4),
                        "logit_gap": round(float(np.mean(gaps)), 3),
                        "winner": classes[int(winners.argmax())],
                    }
                )
                + "\n"
            )
            fh.flush()


if __name__ == "__main__":
    main()

"""Training one network on one fold, and the fold wrapper the rung runners call.

This is the rest of section 9 of notebooks/model1_v4_kaggle.ipynb. fit and train_fold come from
cell 17, together with the helpers they call: make_scaler and gradcam, which nothing else calls,
predict, which section 13b also uses, and seed_everything from section 2. The notebook read DEV,
CUDA, WORKERS, IMS and SEX from globals; here they are arguments, and the cuda flag is derived
from the device the caller passes, as the notebook derived it from DEV.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dental_age.datasets import HalvesDS, WholeDS
from dental_age.model import EMA, AgeNet, LDLLoss, age_weighter, cosine_warmup


def seed_everything(s: int) -> None:
    """Seed Python, numpy and torch. Folds and augmentation both come off these generators."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_scaler(cuda: bool):
    """The AMP gradient scaler, built through whichever of the two torch APIs this version has."""
    try:
        return torch.amp.GradScaler("cuda", enabled=cuda)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=cuda)


@torch.no_grad()
def predict(net, loader, bins_t, tta: bool, device: torch.device):
    """Predicted age and the age distribution for every image in `loader`, as (ages, P).

    The age is the mean of the predicted distribution over the bins. With tta the distribution is
    averaged with the one from the horizontally flipped image.
    """
    cuda = device.type == "cuda"
    net.eval()
    Ps = []
    for x, s, _, _ in loader:
        x, s = x.to(device), s.to(device)
        with torch.autocast(device_type=device.type, enabled=cuda):
            p = F.softmax(net(x, s).float(), -1)
            if tta:
                p = (p + F.softmax(net(torch.flip(x, dims=[-1]), s).float(), -1)) / 2
        Ps.append(p.float().cpu())
    P = torch.cat(Ps)
    return (P * bins_t.cpu()).sum(-1).numpy(), P.numpy()


def gradcam(net, ds, device: torch.device) -> list[np.ndarray]:
    """Grad-CAM on the last ConvNeXt stage, for the logit of the predicted age bin.
    Called on validation images only, so every map comes from a model that never saw that image."""
    net.eval()
    cams = []
    for i in range(len(ds)):
        x, s, _, _ = ds[i]
        x = x[None].to(device).requires_grad_(True)
        with torch.enable_grad():
            logits, fmap = net(x, s[None].to(device), keep_map=True)
            fmap.retain_grad()
            logits[0, logits[0].argmax()].backward()
        w = fmap.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * fmap).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cams.append(cam.detach().cpu().numpy().astype(np.float16))
    return cams


def fit(R: dict, tr_ims: Sequence, tr_sex, tr_y, va_ims: Sequence, va_sex, va_y, seed: int,
        device: torch.device, workers: int, init_state=None, want_cam: bool = False,
        keep_state: bool = False):
    """Train one network from the rung settings R and predict the validation images.
    Returns the predictions, the predicted age distributions, the per-epoch history, Grad-CAM maps
    (if asked) and the final EMA weights (if asked).

    `device` and `workers` were the DEV and WORKERS globals. The per-epoch val_mae in the history
    is recorded only; nothing selects on it.
    """
    cuda = device.type == "cuda"
    bins = R["bins"]
    tr_y, va_y = np.asarray(tr_y, float), np.asarray(va_y, float)
    bins_t = torch.tensor(bins, device=device)
    DS = HalvesDS if R["halves"] else WholeDS
    tr_ds = DS(tr_ims, tr_sex, tr_y, bins, R["sigma"], R["size"], True, R["aug"])
    va_ds = DS(va_ims, va_sex, va_y, bins, R["sigma"], R["size"], False, R["aug"])
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    drop = R["drop_last"] and len(tr_ds) > R["batch"]
    tr_ld = DataLoader(tr_ds, batch_size=R["batch"], shuffle=True, drop_last=drop, generator=gen,
                       num_workers=workers, pin_memory=cuda)
    va_ld = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=workers, pin_memory=cuda)

    model = AgeNet(R["backbone"], len(bins), R["pretrained"], halves=R["halves"]).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    ema = EMA(model)
    crit = LDLLoss(bins_t, R["lam"]).to(device)
    wfun = age_weighter(tr_y) if R.get("age_weight") else None
    head_lr = R["lr"] * R["head_mult"]
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": R["lr"]},
        {"params": list(model.head.parameters()) + list(model.cov.parameters()), "lr": head_lr},
    ], weight_decay=R["wd"])
    spe = max(1, len(tr_ld))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: cosine_warmup(st, spe * R["epochs"], spe * R["warmup"]))
    scaler = make_scaler(cuda)

    hist = []
    for ep in range(R["epochs"]):
        frozen = ep < R["freeze"]
        for p in model.backbone.parameters():
            p.requires_grad_(not frozen)
        model.train()
        if frozen:
            model.backbone.eval()
        total = 0.0
        for x, s, d, a in tr_ld:
            x, s, d, a = x.to(device), s.to(device), d.to(device), a.to(device)
            if R["mixup"] > 0 and not frozen and random.random() < 0.5:
                lam = float(np.random.beta(R["mixup"], R["mixup"]))
                j = torch.randperm(x.size(0), device=device)
                x, s = lam * x + (1 - lam) * x[j], lam * s + (1 - lam) * s[j]
                d, a = lam * d + (1 - lam) * d[j], lam * a + (1 - lam) * a[j]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cuda):
                w = None if wfun is None else torch.from_numpy(wfun(a.detach().cpu().numpy())).to(device)
                loss = crit(model(x, s), d, a, w)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            total += loss.item() * x.size(0)
        pv, _ = predict(ema.module, va_ld, bins_t, R["tta"], device)
        hist.append(dict(epoch=ep + 1, loss=total / len(tr_ds), val_mae=float(np.abs(pv - va_y).mean()),
                         steps=spe))
    pred, P = predict(ema.module, va_ld, bins_t, R["tta"], device)  # EMA at the last epoch, chosen in advance
    cams = gradcam(ema.module, va_ds, device) if (want_cam and not R["halves"]) else None
    state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()} if keep_state else None
    del model, ema, opt
    if cuda:
        torch.cuda.empty_cache()
    return pred, P, pd.DataFrame(hist), cams, state


def train_fold(R: dict, tr, va, seed: int, fold: int, labels, images: Mapping[str, Sequence],
               sex: np.ndarray, device: torch.device, workers: int, init_state=None,
               want_cam: bool = False):
    """One fold of one rung: train on `tr`, predict `va`, with the fold folded into the seed.

    `images` is the dict of image variants the notebook held in IMS, keyed by R["input"], and
    `sex` is the SEX array; `tr` and `va` index both of them.
    """
    data = images[R["input"]]
    pred, P, hist, cams, _ = fit(R, [data[i] for i in tr], sex[tr], labels[tr], [data[i] for i in va], sex[va],
                                 labels[va], seed * 100 + fold, device, workers, init_state=init_state,
                                 want_cam=want_cam)
    return pred, P, hist, cams

"""CPU training with a fixed, room-disjoint validation set."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .dataset import read_split
from .metrics import Scores
from .model import RoomNet, features, load_model, predict


def write(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assess(net, split):
    x, y, z, k = split
    scores = Scores()
    for i in range(0, len(x), 16):
        sl = slice(i, i + 16)
        prob, depth = predict(net, features(x[sl], k[sl]))
        scores.labels(y[sl], prob.argmax(1))
        scores.distances(z[sl], depth)
    return scores.report()


def loss(logits, logz, labels, depth):
    weight = logits.new_tensor([0.70, 1.0, 1.0, 1.65, 1.3, 1.23])
    ce = F.cross_entropy(logits, labels, weight=weight, ignore_index=255)
    valid = depth > 0
    residual = logz - depth.clamp_min(0.01).log()
    mae = residual[valid].abs().mean()
    edge = 0.0
    for axis in (1, 2):
        pairs = ~valid.diff(dim=axis)
        pairs = pairs & valid.narrow(axis, 1, valid.shape[axis] - 1)
        diff = residual.diff(dim=axis)
        edge += (pairs * diff.abs()).sum() / pairs.sum().clamp_min(1)
    return ce + 2.6 * mae + 0.42 * edge


def augment(x, y, z, robust):
    x = x.clone()
    gain = 0.86 + torch.rand(len(x), 1, 1, 1) * 0.28
    x[:, :3] = ((x[:, :3] + 1.28) * gain - 1.28) + (torch.rand(len(x), 3, 1, 1) - 0.5) * 0.11
    if robust and torch.rand(()) < 0.78:
        # Random exposure, tint, sensor noise and an optical low-pass filter.
        gain = 0.45 + torch.rand(len(x), 1, 1, 1) * 0.86
        tint = 0.7 + torch.rand(len(x), 3, 1, 1) * 0.51
        signal = (x[:, :3] + 1.28) * gain * tint
        if torch.rand(()) < 0.42:
            signal = 0.4 * signal + 0.6 * F.avg_pool2d(
                signal, 3, stride=1, padding=1, count_include_pad=False
            )
        signal += torch.randn_like(signal) * torch.rand(len(x), 1, 1, 1) * 0.052
        x[:, :3] = signal.clamp(0, 2.55) - 1.28
    if torch.rand(()) > 0.5:
        x = x.flip(-1)
        x[:, 3].neg_()
        y = y.flip(-1)
        z = z.flip(-1)
    return x, y, z


def train(root, out, epochs=18, seed=36, batch=16, robust=True):
    if epochs < 1 or batch < 1:
        raise ValueError("Positive epochs and batch size required")
    root, out = Path(root), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    rgb, mask, z, k = read_split(root, "train")
    val = read_split(root, "val")
    x = features(rgb, k)
    y = torch.from_numpy(mask.astype("int64"))
    depth = torch.from_numpy(z.astype("float32"))
    net = RoomNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00012)
    best = -float("inf")
    trace = []
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for idx in torch.randperm(len(x)).split(batch):
            inputs, labels, meters = augment(x[idx], y[idx], depth[idx], robust)
            opt.zero_grad(set_to_none=True)
            value = loss(*net(inputs.contiguous(memory_format=torch.channels_last)), labels, meters)
            if not torch.isfinite(value):
                raise FloatingPointError("Non-finite training loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            losses.append(value.item())
        schedule.step()
        quality = assess(net.eval(), val)
        objective = quality["miou"] - quality["abs_rel"]
        trace.append(
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                miou=quality["miou"],
                abs_rel=quality["abs_rel"],
                rmse_m=quality["rmse_m"],
            )
        )
        if objective > best:
            best = objective
            state = {key: value.detach().contiguous() for key, value in net.state_dict().items()}
            save_file(state, str(out / "model.safetensors"), metadata={"layout": "RGB-RAYS-v1"})
            chosen = epoch
        print(trace[-1], flush=True)
        write(
            out / "history.json",
            dict(
                robust=robust,
                seed=seed,
                batch=batch,
                epochs=epochs,
                train_frames=len(x),
                val_frames=len(val[0]),
                parameters=sum(p.numel() for p in net.parameters()),
                selection="val.mIoU - val.AbsRel",
                best_epoch=chosen,
                history=trace,
            ),
        )
    return out / "model.safetensors"


def evaluate(root, path, splits=("test", "shift")):
    net = load_model(path)
    report = dict(weights_sha256=digest(path), splits={})
    for name in splits:
        data = read_split(root, name)
        scores = assess(net, data)
        report["splits"][name] = {"frames": len(data[0]), **scores}
    return report

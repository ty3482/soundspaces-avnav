"""Pretrain a spatial audio encoder on broad binaural data (not the task data).

Data: labhamlet/Nat-HEAR-Binaural-localization, ESC-50 part (2000 x 5 s clips of 50 sound
classes binauralised in SoundSpaces 2.0 Matterport scenes, 32 kHz stereo; label = 3D unit
vector to the source in the listener frame). Folds 0-3 train, fold 4 validation.
Every step takes a random 1 s crop per clip and regresses the direction (loss 1 - cosine).
Models (same classes as study/repr_train.py so the result can be fine-tuned there):
  tfcnn    TfCnn on the interaural-difference input (--input diff) or the full input;
           audio resampled to 44.1 kHz and transformed by study.features.TfInput;
  wavjepa  WavJEPA-Nat (pretrained) with its last --unfreeze blocks trainable, 16 kHz input.
Output: <out>/encoder.pth with {"encoder", "stats", "input", "model"} and result.json.
"""

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def load_split(root, folds):
    labels = {}
    for fold in folds:
        labels.update(json.loads((root / f"fold{fold:02d}.json").read_text()))
    import scipy.io.wavfile as wavfile
    waves, targets = [], []
    for fold in folds:
        for shard in sorted((root / "32000" / f"fold{fold:02d}").glob("shard-*.tar.gz")):
            with tarfile.open(shard, "r:gz") as tar:
                for member in tar:
                    if not member.name.endswith(".wav") or member.name not in labels:
                        continue
                    rate, x = wavfile.read(io.BytesIO(tar.extractfile(member).read()))
                    assert rate == 32000 and x.ndim == 2 and x.shape[1] == 2, (member.name, rate, x.shape)
                    waves.append(torch.from_numpy(x.T.astype(np.float16).copy()))
                    targets.append(labels[member.name])
    return waves, torch.tensor(targets, dtype=torch.float32)


def crops(waves, idx, length, generator):
    out = []
    for i in idx:
        w = waves[i]
        start = int(torch.randint(0, w.shape[1] - length + 1, (1,), generator=generator))
        out.append(w[:, start:start + length])
    return torch.stack(out).float()


class Encoder(nn.Module):
    def __init__(self, model, device, view, unfreeze):
        super().__init__()
        from torchaudio.transforms import Resample
        from study.repr_train import TfCnn, WavJepa
        self.model, self.view = model, view
        if model == "tfcnn":
            from study.features import TfInput
            self.resample = Resample(32000, 44100).to(device)
            self.tf = TfInput(device)
            self.net = TfCnn(in_channels=3 if view == "diff" else 4)
            self.register_buffer("mean", torch.zeros(1, 3 if view == "diff" else 4, 1, 1))
            self.register_buffer("std", torch.ones(1, 3 if view == "diff" else 4, 1, 1))
        else:
            self.resample = Resample(32000, 16000).to(device)
            self.net = WavJepa(device, unfreeze=unfreeze)

    def features(self, wave32k):
        from study.repr_train import tf_view
        x = self.resample(wave32k)
        if self.model == "tfcnn":
            with torch.no_grad():
                x = tf_view(self.tf(x), self.view)
            return (x - self.mean) / self.std
        return x

    def forward(self, wave32k):
        return self.net(self.features(wave32k))


def angular_error_deg(pred, target):
    cos = F.cosine_similarity(pred, target, dim=1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cos))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="…/esc50-v2.0.0-full_tar")
    p.add_argument("--model", choices=("tfcnn", "wavjepa"), required=True)
    p.add_argument("--input", choices=("all", "diff"), default="diff")
    p.add_argument("--unfreeze", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda:0")
    train_w, train_y = load_split(args.data, [0, 1, 2, 3])
    val_w, val_y = load_split(args.data, [4])
    enc = Encoder(args.model, device, args.input, args.unfreeze).to(device)
    if args.model == "tfcnn":  # input standardisation from 512 random training crops
        with torch.no_grad():
            from study.repr_train import tf_view
            x = crops(train_w, torch.randint(0, len(train_w), (512,), generator=gen), 32000, gen).to(device)
            f = tf_view(enc.tf(enc.resample(x)), args.input)
            enc.mean.copy_(f.mean(dim=(0, 2, 3), keepdim=True))
            enc.std.copy_(f.std(dim=(0, 2, 3), keepdim=True) + 1e-6)
    head = nn.Linear(128, 3).to(device)
    params = [q for q in list(enc.parameters()) + list(head.parameters()) if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    log, recent = [], []

    def validate():
        enc.eval()
        vgen = torch.Generator().manual_seed(1234)
        errs = []
        with torch.no_grad():
            for i in range(0, len(val_w), 128):
                idx = torch.arange(i, min(i + 128, len(val_w)))
                x = crops(val_w, idx, 32000, vgen).to(device)
                errs.append(angular_error_deg(head(enc(x)), val_y[idx].to(device)).cpu())
        enc.train()
        e = torch.cat(errs)
        return {"val_mean_angle_deg": float(e.mean()), "val_median_angle_deg": float(e.median())}

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(train_w), (args.batch,), generator=gen)
        x = crops(train_w, idx, 32000, gen).to(device)
        pred = head(enc(x))
        loss = (1 - F.cosine_similarity(pred, train_y[idx].to(device), dim=1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        recent.append(float(loss))
        if step % 500 == 0 or step == args.steps:
            row = {"step": step, "train_loss_mean": float(np.mean(recent)), **validate()}
            recent = []
            log.append(row)
            print(json.dumps(row), flush=True)
    stats = [enc.mean.cpu(), enc.std.cpu()] if args.model == "tfcnn" else None
    torch.save({"encoder": enc.net.state_dict(), "stats": stats, "input": args.input, "model": args.model,
                "direction_head": head.state_dict()}, args.out / "encoder.pth")
    (args.out / "result.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "log": log, "final": log[-1]}, indent=2) + "\n")


if __name__ == "__main__":
    main()

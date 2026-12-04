"""Learn a sound-invariant spatial audio encoder offline (no RL), then probe it.

Models:
  tfcnn    small CNN from scratch on probe_audio.tf_features (log power of both ears and
           cos/sin interaural phase per band and frame);
  wavjepa  pretrained WavJEPA-Nat on the 16 kHz binaural waveform, last --unfreeze
           encoder blocks fine-tuned (bfloat16 autocast), mean-pooled per ear.
Losses (training scenes and training sounds only, data from study/repr_data.py):
  InfoNCE between the two walks of the same episode/step (same pose, different sound),
  plus geometry heads (bearing quadrant CE, within-one-node BCE, log-distance MSE).
Evaluation on the paired test data (heard vs unheard, identical walks): the trained
heads directly, and linear probes fit on 70% of the heard episodes (as probe_audio).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def tf_view(x, mode):
    """'all': [log|L|^2, log|R|^2, cos IPD, sin IPD]; 'diff': interaural-difference input
    [log|L|^2 - log|R|^2, cos IPD, sin IPD], which cancels the source spectrum by construction
    (works on numpy arrays and torch tensors with the channel axis at 1)."""
    if mode == "all":
        return x
    if mode != "diff":
        raise ValueError(mode)
    parts = (x[:, 0] - x[:, 1], x[:, 2], x[:, 3])
    return torch.stack(parts, 1) if torch.is_tensor(x) else np.stack(parts, 1)


class TfCnn(nn.Module):
    def __init__(self, dim=128, in_channels=4):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, dim))

    def forward(self, x):
        return self.body(x)


class WavJepa(nn.Module):
    """WavJEPA-Nat as in study.features.FrozenFeatures._encode_audio, from 16 kHz input."""

    def __init__(self, device, unfreeze=2, dim=128):
        super().__init__()
        from study.features import FrozenFeatures
        self.model = FrozenFeatures(device, audio=True).audio
        for p in self.model.parameters():
            p.requires_grad = False
        blocks = [m for m in self.model.encoder.modules() if isinstance(m, nn.ModuleList)]
        layers = blocks[0] if blocks else []
        for block in list(layers)[-unfreeze:] if unfreeze > 0 else []:
            for p in block.parameters():
                p.requires_grad = True
        self.head = nn.Linear(2 * self.model.encoder_embedding_dim, dim)

    def forward(self, audio):  # (B, 2, samples) at 16 kHz, float32
        model = self.model
        rms = audio.square().mean((-1, -2), keepdim=True).sqrt()
        audio = audio * torch.where(rms > 0, 10 ** (-14 / 20) / rms, torch.ones_like(rms))
        pad = model.target_length - audio.shape[-1]
        padded = F.pad(audio, (0, pad))
        padded = (padded - padded.mean((-1, -2), keepdim=True)) / (padded.std((-1, -2), keepdim=True) + 1e-5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            local = model.feature_norms(model.extract_audio(padded))
            batch, steps = local.shape[0], model.output_steps
            seconds = model.target_length // model.sample_rate
            kept = steps - int(pad / model.sample_rate * int(steps / seconds))
            local = local.reshape(batch, 2, steps, -1)[:, :, :kept]
            position = model.pos_encoding_encoder.reshape(1, 2, steps, -1)[:, :, :kept]
            if model.post_extraction_mapper is not None:
                local = model.post_extraction_mapper(local)
            tokens = model.encoder((local + position).flatten(1, 2)).reshape(batch, 2, kept, -1)
        return self.head(tokens.float().mean(2).flatten(1))


class GradReverse(torch.autograd.Function):
    """Identity forward; multiplies the gradient by -weight backward (domain-adversarial training)."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


class Heads(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.quadrant, self.near, self.dist = nn.Linear(dim, 4), nn.Linear(dim, 1), nn.Linear(dim, 1)

    def forward(self, z):
        return self.quadrant(z), self.near(z).squeeze(1), self.dist(z).squeeze(1)


def load(path, key):
    d = np.load(path)
    return {**{k: d[k] for k in ("quadrant", "nodes", "episode", "step", "sound")}, "x": d[key]}


def to_input(x, model_name, stats, device):
    x = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    if model_name == "tfcnn":
        x = (x - stats[0]) / stats[1]
    return x


def embed(encoder, x, model_name, stats, device, batch=256):
    encoder.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            outs.append(encoder(to_input(x[i:i + batch], model_name, stats, device)).float().cpu())
    return torch.cat(outs)


def evaluate(encoder, heads, heard, unheard, model_name, stats, device):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    zh, zu = embed(encoder, heard["x"], model_name, stats, device), embed(encoder, unheard["x"], model_name, stats, device)
    n_eps = heard["episode"].max() + 1
    train, test = heard["episode"] < int(0.7 * n_eps), heard["episode"] >= int(0.7 * n_eps)
    res = {}
    with torch.no_grad():
        for tag, z, d in (("heard", zh, heard), ("unheard", zu, unheard)):
            q, near, dist = (t.numpy() for t in heads(z.to(device)) for t in [t.cpu()])
            m = test & (d["quadrant"] >= 0)
            res[f"head_quadrant_bacc_{tag}"] = balanced_accuracy_score(d["quadrant"][m], q[m].argmax(1))
            y_near = (d["nodes"][test] <= 1).astype(int)
            res[f"head_near_auc_{tag}"] = (roc_auc_score(y_near, near[test]) if len(set(y_near)) > 1
                                           else float("nan"))
            res[f"head_logdist_r2_{tag}"] = r2_score(np.log1p(d["nodes"][test]), dist[test])
    zh, zu = zh.numpy(), zu.numpy()
    m_tr = train & (heard["quadrant"] >= 0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(zh[m_tr], heard["quadrant"][m_tr])
    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(zh[train], np.log1p(heard["nodes"][train]))
    for tag, z, d in (("heard", zh, heard), ("unheard", zu, unheard)):
        m = test & (d["quadrant"] >= 0)
        res[f"linear_quadrant_bacc_{tag}"] = balanced_accuracy_score(d["quadrant"][m], clf.predict(z[m]))
        res[f"linear_logdist_r2_{tag}"] = r2_score(np.log1p(d["nodes"][test]), reg.predict(z[test]))
    return {k: round(float(v), 4) for k, v in res.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=("tfcnn", "wavjepa"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--contrastive", type=float, default=1.0, help="InfoNCE weight (0 disables)")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--unfreeze", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input", choices=("all", "diff"), default="all", help="tfcnn input view")
    parser.add_argument("--init", type=Path, help="encoder.pth from study.repr_pretrain (broad binaural data)")
    parser.add_argument("--freeze-encoder", action="store_true", help="train only the heads (transfer probe)")
    parser.add_argument("--invariance", type=float, default=0.0,
                        help="weight of a direct invariance loss: same pose, different sound -> same embedding "
                             "(squared difference per dimension, normalised by that dimension's batch variance)")
    parser.add_argument("--adv-sound", type=float, default=0.0,
                        help="weight of adversarial sound-identity removal (gradient reversal into a sound classifier)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0")
    key = "tf" if args.model == "tfcnn" else "wave16k"
    v0, v1 = load(args.data / "train-view0.npz", key), load(args.data / "train-view1.npz", key)
    assert len(v0["nodes"]) == len(v1["nodes"]) and (v0["nodes"] == v1["nodes"]).all()
    heard, unheard = load(args.data / "test-heard.npz", key), load(args.data / "test-unheard.npz", key)
    stats = None
    if args.model == "tfcnn":
        for d in (v0, v1, heard, unheard):
            d["x"] = tf_view(d["x"].astype(np.float32), args.input)
        x = v0["x"]
        stats = (torch.tensor(x.mean(axis=(0, 2, 3), keepdims=True), device=device),
                 torch.tensor(x.std(axis=(0, 2, 3), keepdims=True) + 1e-6, device=device))
        encoder = TfCnn(in_channels=v0["x"].shape[1]).to(device)
    else:
        encoder = WavJepa(device, unfreeze=args.unfreeze).to(device)
    if args.init:
        payload = torch.load(args.init, map_location="cpu")
        assert payload["model"] == args.model, payload["model"]
        assert args.model != "tfcnn" or payload["input"] == args.input, (payload["input"], args.input)
        missing, unexpected = encoder.load_state_dict(payload["encoder"], strict=True)
        print(json.dumps({"init": str(args.init), "missing": missing, "unexpected": unexpected}), flush=True)
    if args.freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad = False
        args.contrastive = 0.0  # an InfoNCE term only trains the encoder
    heads = Heads().to(device)
    sounds = np.unique(np.concatenate([v0["sound"], v1["sound"]]))
    sound_id = {name: i for i, name in enumerate(sounds)}
    adversary = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, len(sounds))).to(device)
    params = [p for p in list(encoder.parameters()) + list(heads.parameters()) if p.requires_grad]
    if args.adv_sound > 0:
        params += list(adversary.parameters())
    print(json.dumps({"trainable_params": sum(p.numel() for p in params),
                      "total_encoder_params": sum(p.numel() for p in encoder.parameters())}), flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    ce, bce = nn.CrossEntropyLoss(ignore_index=-1), nn.BCEWithLogitsLoss()
    labels = lambda idx: (torch.from_numpy(v0["quadrant"][idx]).long().to(device),
                          torch.from_numpy((v0["nodes"][idx] <= 1).astype(np.float32)).to(device),
                          torch.from_numpy(np.log1p(v0["nodes"][idx]).astype(np.float32)).to(device))
    log = []
    for epoch in range(args.epochs):
        encoder.train(not args.freeze_encoder)
        total = []
        for idx in np.array_split(rng.permutation(len(v0["nodes"])), max(1, len(v0["nodes"]) // args.batch)):
            a = encoder(to_input(v0["x"][idx], args.model, stats, device))
            b = encoder(to_input(v1["x"][idx], args.model, stats, device))
            q, near, dist = labels(idx)
            loss = 0.0
            for z in (a, b):
                oq, on, od = heads(z)
                loss = loss + 0.5 * (ce(oq, q) + bce(on, near) + F.mse_loss(od, dist))
            if args.invariance > 0:
                var = 0.5 * (a.var(0) + b.var(0)) + 1e-4
                loss = loss + args.invariance * ((a - b).square().mean(0) / var).mean()
            if args.adv_sound > 0:
                for z, view in ((a, v0), (b, v1)):
                    target = torch.tensor([sound_id[n] for n in view["sound"][idx]], device=device)
                    loss = loss + 0.5 * F.cross_entropy(adversary(GradReverse.apply(z, args.adv_sound)), target)
            if args.contrastive > 0:
                za, zb = F.normalize(a, dim=1), F.normalize(b, dim=1)
                logits = za @ zb.t() / args.temperature
                target = torch.arange(len(idx), device=device)
                loss = loss + args.contrastive * 0.5 * (F.cross_entropy(logits, target) +
                                                        F.cross_entropy(logits.t(), target))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total.append(float(loss))
        log.append({"epoch": epoch, "loss": float(np.mean(total))})
        print(json.dumps(log[-1]), flush=True)
    result = {"args": {k: str(v) for k, v in vars(args).items()}, "train_log": log,
              "eval": evaluate(encoder, heads, heard, unheard, args.model, stats, device)}
    torch.save({"encoder": encoder.state_dict(), "heads": heads.state_dict(), "input": args.input,
                "stats": [s.cpu() for s in stats] if stats else None}, args.out / "encoder.pth")
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["eval"]), flush=True)


if __name__ == "__main__":
    main()

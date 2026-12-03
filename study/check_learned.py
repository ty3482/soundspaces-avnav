"""Check that the GPU TfInput reproduces probe_audio.tf_features (the encoder's training
input) and that the frozen learned encoder gives the same embedding from either."""
import numpy as np
import torch

from study.features import LearnedAudio, TfInput
from study.probe_audio import tf_features


def main():
    rng = np.random.default_rng(0)
    t = np.arange(44100) / 44100
    noise = rng.standard_normal(44100 + 7) * 0.01
    left = noise[7:] + 0.02 * np.sin(2 * np.pi * 440 * t)
    right = 0.6 * noise[:-7] + 0.01 * np.sin(2 * np.pi * 440 * t + 0.4)
    wave = np.stack([left, right])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ref = tf_features(wave).astype(np.float32)
    gpu = TfInput(device)(torch.from_numpy(wave[None]).to(device))[0].cpu().numpy()
    assert gpu.shape == ref.shape, (gpu.shape, ref.shape)
    err = np.abs(gpu - ref).max(axis=(1, 2))
    print("max |gpu - scipy| per channel (logL, logR, cos, sin):", np.round(err, 5).tolist())
    assert (err[:2] < 2e-2).all() and (err[2:] < 2e-2).all(), err  # ref is float16-rounded
    for asset in ("repr-tfcnn-nocontrast-f4600dd", "repr-tfcnn-contrast-f4600dd"):
        learned = LearnedAudio(device, asset)
        z_gpu = learned(torch.from_numpy(wave[None]).to(device))
        with torch.no_grad():
            x = torch.from_numpy(ref[None]).to(device)
            z_ref = learned.encoder((x - learned.mean) / learned.std)
        rel = float((z_gpu - z_ref).norm() / z_ref.norm())
        print(f"{asset}: relative embedding difference {rel:.2e}")
        assert rel < 2e-2, rel
    print("learned audio input OK")


if __name__ == "__main__":
    main()

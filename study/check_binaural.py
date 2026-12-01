"""Check the GPU interaural cues against the probe's scipy version on a synthetic source.

Left ear: white noise. Right ear: the same noise, 6 dB lower and delayed by 10 samples.
Expected: ILD/10 ~ +0.6 in every band, coherence close to 1, and band-wise agreement with
study.probe_audio.binaural_features (which uses scipy's padded STFT, so only close).
"""
import numpy as np
import torch

from study.features import BinauralCues
from study.probe_audio import binaural_features


def main():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(44100 + 10)
    wave = np.stack([noise[10:], 0.5 * noise[:-10]])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu = BinauralCues(device)(torch.from_numpy(wave[None]).float().to(device))[0].cpu().numpy()
    ref = binaural_features(wave)
    ild, ic = gpu[:24] * 10, gpu[48:72]
    assert np.allclose(ild, 20 * np.log10(2), atol=0.3), ild
    # A pure delay keeps coherence near 1 only where the band's phase spread is small: the
    # 10-sample (0.23 ms) delay rotates the cross-spectrum across wide high bands, which
    # lowers band-averaged coherence there (physically expected, same in the scipy version).
    low = np.geomspace(100.0, 16000.0, 25)[1:] <= 2000.0
    assert (ic[low] > 0.95).all(), ic
    pairs = {"ild": (gpu[:24] * 10, ref["ild"]), "ic": (ic, ref["ic"]),
             "ipd_cos": (gpu[72:96], ref["ipd_cos"]), "ipd_sin": (gpu[96:], ref["ipd_sin"])}
    for name, (a, b) in pairs.items():
        err = float(np.max(np.abs(a - b)))
        assert err < 0.1, (name, err)
        print(f"{name}: max |gpu - scipy| = {err:.4f}")
    print("binaural cues OK; ILD (dB) per band:", np.round(ild, 2).tolist())


if __name__ == "__main__":
    main()

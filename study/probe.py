"""Run small GPU parity and feature probes before opening formal runs."""

import time

import torch
import torch.nn.functional as F

from study.evaluate import configure_runtime
from study.features import FrozenFeatures
from study.policy import CausalWindow


def check_window(device):
    memory = CausalWindow(16, 12, width=16, length=8).to(device).eval()
    features = torch.randn(15, 2, 16, device=device)
    masks = torch.ones(15, 2, 1, device=device)
    masks[0] = 0
    masks[4, 1] = 0
    masks[11, 0] = 0
    zero = torch.zeros(7, 2, 17, device=device)
    with torch.no_grad():
        full, end = memory(features.flatten(0, 1), zero, masks.flatten(0, 1))
        state = zero
        outputs = []
        for frame, mask in zip(features, masks):
            result, state = memory(frame, state, mask)
            outputs.append(result)
        torch.testing.assert_close(full, torch.cat(outputs), atol=4e-6, rtol=1e-5)
        torch.testing.assert_close(end, state, atol=4e-6, rtol=1e-5)
        edited = features.clone()
        edited[:4, 1] += 100
        recomputed, _ = memory(edited.flatten(0, 1), zero, masks.flatten(0, 1))
        torch.testing.assert_close(full.reshape(15, 2, -1)[4:, 1], recomputed.reshape(15, 2, -1)[4:, 1])
    memory.train()
    result, _ = memory(features.flatten(0, 1), zero, masks.flatten(0, 1))
    result.mean().backward()
    assert all(parameter.grad.isfinite().all() for parameter in memory.parameters())


def check_backbones(device):
    frozen = FrozenFeatures(device, vision=True, audio=True)
    waveform = torch.randn(2, 2, 44100, device=device) * 0.1
    stereo = frozen._encode_audio(waveform)
    swapped = frozen._encode_audio(waveform.flip(1))
    assert stereo.shape == (2, 1536)
    assert stereo.isfinite().all()
    assert not torch.allclose(stereo, swapped)

    model = frozen.audio
    resampled = frozen.resample(waveform)
    rms = resampled.square().mean((-1, -2), keepdim=True).sqrt()
    resampled = resampled * (10 ** (-14 / 20) / rms)
    pad = model.target_length - resampled.shape[-1]
    batch = F.pad(resampled, (0, pad))
    batch = (batch - batch.mean((-1, -2), keepdim=True)) / (batch.std((-1, -2), keepdim=True) + 1e-5)
    steps = model.output_steps
    seconds = model.target_length // model.sample_rate
    kept = steps - int(pad / model.sample_rate * int(steps / seconds))
    reference_mask = torch.arange(steps, device=device).ge(kept).repeat(2).expand(2, -1)
    reference = model._get_segment_representation(batch, reference_mask)
    reference = reference.reshape(2, 2, steps, -1)[:, :, :kept].mean(2).flatten(1)
    torch.testing.assert_close(reference, stereo, atol=3e-5, rtol=1e-4)
    layout = torch.zeros(2, 3, 126, 126, device=device)
    assert frozen.vision(layout).last_hidden_state[:, 0].shape == (2, 384)
    print(f"Frozen stereo parity: max absolute delta {(reference - stereo).abs().max().item():.3g}")


def main():
    configure_runtime(101)
    device = torch.device("cuda:0")
    print(torch.cuda.get_device_name(device), flush=True)
    start = time.monotonic()
    check_window(device)
    with torch.no_grad():
        check_backbones(device)
    torch.cuda.synchronize()
    print(f"Window and backbone checks passed in {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()

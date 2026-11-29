"""Read pinned frozen backbones, with one feature extraction per rollout observation."""

import importlib
import importlib.machinery
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from gym import spaces

from ss_baselines.common.utils import batch_obs

WEIGHTS = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/data/encoder_weights")
VISION_ASSET = "dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056"
AUDIO_ASSET = "wavjepa-nat-base-15d95ff67fa98117b17e83a1653bbca97877ff6f-py38-v1"


def load_backbone(path, model_class=None):
    from transformers import AutoModel

    if not (path / ".READY").is_file():
        raise FileNotFoundError(path)
    model_class = AutoModel if model_class is None else model_class
    model, diagnostics = model_class.from_pretrained(
        str(path), local_files_only=True, output_loading_info=True
    )
    problems = {key: items for key, items in diagnostics.items() if items}
    if problems:
        raise RuntimeError(f"Checkpoint keys do not match {path}: {problems}")
    return model.eval().requires_grad_(False)


def audio_model_class(path):
    # Packaged WavJEPA has nested relative imports. Load the audited, local
    # package directly so older Transformers does not copy a partial module tree.
    package = "_replica_wavjepa_nat"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(path)]
        module.__spec__ = importlib.machinery.ModuleSpec(package, loader=None, is_package=True)
        sys.modules[package] = module
    return importlib.import_module(f"{package}.modeling_wavjepa_nat").WavJEPANatModel


class FrozenFeatures:
    def __init__(self, device, vision=False, audio=False, encoder_precision="float32", loudness=False):
        if encoder_precision not in ("float32", "bfloat16"):
            raise ValueError(encoder_precision)
        if loudness and not audio:
            raise ValueError("loudness features need the audio encoder")
        self.loudness = loudness
        self.device = device
        self.encoder_precision = encoder_precision
        self.vision = self.audio = None
        if vision:
            self.vision = load_backbone(WEIGHTS / VISION_ASSET).to(device)
            self.rgb_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
            self.rgb_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        if audio:
            from torchaudio.transforms import Resample

            path = WEIGHTS / AUDIO_ASSET
            self.audio = load_backbone(path, audio_model_class(path)).model.to(device)
            self.resample = Resample(44100, self.audio.sample_rate).to(device)

    def observation_space(self, raw):
        result = {key: sensor for key, sensor in raw.spaces.items()
                  if key in {"rgb", "depth", "spectrogram", "audiogoal"}}
        if self.vision is not None:
            del result["rgb"]
            result["vision_features"] = spaces.Box(
                -float("inf"), float("inf"), (self.vision.config.hidden_size,)
            )
        if self.audio is not None:
            del result["audiogoal"]
            result["audio_features"] = spaces.Box(
                -float("inf"), float("inf"),
                (2 * self.audio.encoder_embedding_dim + (2 if self.loudness else 0),)
            )
        return spaces.Dict(result)

    def _encoder_context(self):
        """Frozen-encoder numerics. float32 keeps the global settings of the formal runs
        (math SDPA, no TF32). bfloat16 autocasts only the frozen encoders and lets their
        attention use the flash / memory-efficient kernels; the trained policy is untouched."""
        import contextlib
        if self.encoder_precision == "float32":
            return contextlib.nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel
        stack = contextlib.ExitStack()
        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        stack.enter_context(sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                                         SDPBackend.MATH]))
        return stack

    @torch.no_grad()
    def __call__(self, raw):
        allowed = {"rgb", "depth", "spectrogram", "audiogoal"}
        obs = batch_obs([{key: value for key, value in frame.items() if key in allowed}
                         for frame in raw], device=self.device)
        if self.vision is not None:
            rgb = obs.pop("rgb").permute(0, 3, 1, 2) / 255.0
            rgb = F.interpolate(rgb, size=(126, 126), mode="bicubic",
                                align_corners=False, antialias=True)
            normalized = (rgb - self.rgb_mean) / self.rgb_std
            with self._encoder_context():
                obs["vision_features"] = self.vision(normalized).last_hidden_state[:, 0].float()
        if self.audio is not None:
            with self._encoder_context():
                obs["audio_features"] = self._encode_audio(obs.pop("audiogoal"))
        return obs

    def _encode_audio(self, audio):
        if audio.ndim != 3 or audio.shape[1:] != (2, 44100):
            raise ValueError(f"Expected 1s stereo at 44.1 kHz, got {tuple(audio.shape)}")
        # Per-ear log10 RMS of the raw 44.1 kHz waveform: the absolute level that the
        # normalisation below removes (a direct distance cue). Appended when enabled.
        level = torch.log10(audio.float().square().mean(-1).sqrt() + 1e-6)
        audio = self.resample(audio)
        rms = audio.square().mean((-1, -2), keepdim=True).sqrt()
        # Shared gain preserves the relative level between ears.
        audio = audio * torch.where(rms > 0, 10 ** (-14 / 20) / rms, torch.ones_like(rms))
        model = self.audio
        pad = model.target_length - audio.shape[-1]
        padded = F.pad(audio, (0, pad))
        padded = (padded - padded.mean((-1, -2), keepdim=True)) / (
            padded.std((-1, -2), keepdim=True) + 1e-5
        )
        local = model.feature_norms(model.extract_audio(padded))
        batch = local.shape[0]
        # Omit the masked right-padding tokens from attention. Retain their
        # waveform samples for the convolution and shared normalization above.
        steps = model.output_steps
        seconds = model.target_length // model.sample_rate
        kept = steps - int(pad / model.sample_rate * int(steps / seconds))
        local = local.reshape(batch, 2, steps, -1)[:, :, :kept]
        position = model.pos_encoding_encoder.reshape(1, 2, steps, -1)[:, :, :kept]
        if model.post_extraction_mapper is not None:
            local = model.post_extraction_mapper(local)
        encoded = model.encoder((local + position).flatten(1, 2))
        pooled = encoded.reshape(batch, 2, kept, -1).mean(2).flatten(1).float()
        return torch.cat((pooled, level), dim=1) if self.loudness else pooled


def features_for(variant, device, encoder_precision="float32"):
    """Frozen feature extractor for a variant name (formal or extended)."""
    from study.configuration import SCHEMES, extras
    vision, audio, _, _ = SCHEMES[variant]
    return FrozenFeatures(device, vision=vision, audio=audio, encoder_precision=encoder_precision,
                          loudness=extras(variant).get("loudness", False))

"""Read pinned frozen backbones, with one feature extraction per rollout observation."""

import hashlib
import importlib
import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gym import spaces

from ss_baselines.common.utils import batch_obs

WEIGHTS = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/data/encoder_weights")
VISION_ASSET = "dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056"
AUDIO_ASSET = "wavjepa-nat-base-15d95ff67fa98117b17e83a1653bbca97877ff6f-py38-v1"
GRAM_ASSET = "gramt-binaural-time-a24b1444d1ad1a06bf1f18a97ea69d88e598b052-py38-v1"
CLIP_ASSET = "clip-vit-base-patch16-57c216476eefef5ab752ec549e440a49ae4ae5f3"


def load_clip_vision(path):
    """CLIP vision tower only. The checkpoint also holds the text tower; those keys may be
    unused, but every vision-tower weight must load."""
    from transformers import CLIPVisionModel

    if not (path / ".READY").is_file():
        raise FileNotFoundError(path)
    model, info = CLIPVisionModel.from_pretrained(str(path), local_files_only=True, output_loading_info=True)
    unexpected = [k for k in info["unexpected_keys"]
                  if not k.startswith(("text_model.", "text_projection", "visual_projection", "logit_scale"))]
    if info["missing_keys"] or unexpected or info["mismatched_keys"] or info["error_msgs"]:
        raise RuntimeError(f"CLIP vision keys do not match: {info}")
    return model.eval().requires_grad_(False)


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


def audio_model_class(path, package="_replica_wavjepa_nat", module="modeling_wavjepa_nat",
                      name="WavJEPANatModel"):
    # Packaged remote-code models have nested relative imports. Load the audited,
    # local package directly so older Transformers does not copy a partial module tree.
    if package not in sys.modules:
        stub = types.ModuleType(package)
        stub.__path__ = [str(path)]
        stub.__spec__ = importlib.machinery.ModuleSpec(package, loader=None, is_package=True)
        sys.modules[package] = stub
    return getattr(importlib.import_module(f"{package}.{module}"), name)


BINAURAL_BANDS = 24
BINAURAL_GROUPS = ("ild", "ild_std", "ic", "ipd")  # ipd contributes cos and sin
BINAURAL_DIM = 5 * BINAURAL_BANDS


def binaural_dim(groups=BINAURAL_GROUPS, level=False):
    return BINAURAL_BANDS * sum(2 if g == "ipd" else 1 for g in groups) + (2 if level else 0)


class BinauralCues:
    """Source-invariant interaural cues per band, on the GPU (study/probe_audio.py's
    binaural_features in batched torch form): ILD/10 dB, std over frames of the frame ILD/10,
    interaural coherence, and cos/sin of the cross-spectrum phase, for 24 log-spaced bands
    between 100 Hz and 16 kHz. Ratios between the ears cancel the source level and spectrum
    of a single static source; coherence falls with the reverberant (distance) share."""

    def __init__(self, device, rate=44100, n_fft=1024, hop=512, groups=BINAURAL_GROUPS, level=False):
        # groups: subset of BINAURAL_GROUPS kept (ablations); level appends the per-ear
        # broadband log10 RMS (absolute loudness: sound-specific on its own, but its change
        # between steps is source-invariant; pair it with gain augmentation in training).
        unknown = set(groups) - set(BINAURAL_GROUPS)
        if unknown or not groups:
            raise ValueError(f"binaural groups {groups}")
        self.groups, self.level = tuple(g for g in BINAURAL_GROUPS if g in groups), level
        self.dim = binaural_dim(self.groups, level)
        self.n_fft, self.hop = n_fft, hop
        self.window = torch.hann_window(n_fft, device=device)
        freqs = np.linspace(0, rate / 2, n_fft // 2 + 1)
        # 100 Hz - 16 kHz at 44.1 kHz (Replica); capped at 0.95 x Nyquist for lower rates
        # (MP3D RIRs are 16 kHz: 100 Hz - 7.6 kHz), so no band is empty.
        edges = np.geomspace(100.0, min(16000.0, 0.95 * rate / 2), BINAURAL_BANDS + 1)
        masks = np.zeros((BINAURAL_BANDS, len(freqs)), dtype=np.float32)
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            band = (freqs >= lo) & (freqs < hi)
            if not band.any():  # narrow low bands can fall between bins
                band[np.argmin(np.abs(freqs - np.sqrt(lo * hi)))] = True
            masks[k] = band / band.sum()
        self.masks = torch.from_numpy(masks).to(device)  # (bands, freq), rows average

    def __call__(self, wave):
        if wave.ndim != 3 or wave.shape[1] != 2:
            raise ValueError(f"Expected (batch, 2, samples), got {tuple(wave.shape)}")
        batch = wave.shape[0]
        with torch.autocast("cuda", enabled=False):
            spec = torch.stft(wave.float().reshape(batch * 2, -1), self.n_fft, self.hop,
                              window=self.window, center=False, return_complex=True)
            spec = spec.reshape(batch, 2, *spec.shape[-2:])  # (B, ears, freq, frames)
            eps = 1e-10
            power = spec.real.square() + spec.imag.square()
            band_power = torch.einsum("bcft,kf->bckt", power, self.masks)  # (B, ears, bands, frames)
            left, right = band_power[:, 0].mean(-1), band_power[:, 1].mean(-1)
            ild = 10 * torch.log10((left + eps) / (right + eps))
            frame_ild = 10 * torch.log10((band_power[:, 0] + eps) / (band_power[:, 1] + eps))
            cross = spec[:, 0] * spec[:, 1].conj()
            cross_re = torch.einsum("bft,kf->bk", cross.real, self.masks) / spec.shape[-1]
            cross_im = torch.einsum("bft,kf->bk", cross.imag, self.masks) / spec.shape[-1]
            magnitude = torch.sqrt(cross_re.square() + cross_im.square())
            coherence = magnitude / torch.sqrt(left * right + eps)
            phase = torch.atan2(cross_im, cross_re)
            parts = {"ild": [ild / 10], "ild_std": [frame_ild.std(-1) / 10], "ic": [coherence],
                     "ipd": [phase.cos(), phase.sin()]}
            chosen = [p for g in self.groups for p in parts[g]]
            if self.level:
                chosen.append(torch.log10(wave.float().square().mean(-1).sqrt() + 1e-6))
            cues = torch.cat(chosen, 1)
        if not torch.isfinite(cues).all():
            raise ValueError("non-finite binaural cues")
        return cues


class TfInput:
    """GPU twin of study.probe_audio.tf_features (scipy.signal.stft defaults: periodic Hann,
    nperseg 1024, hop 512, zero boundary of 512 on both sides, end padding to whole frames,
    'spectrum' scaling 1/sum(window)). Output (B, 4, 64, frames//4): log10 band power of each
    ear and cos/sin of the band-averaged cross-spectrum phase, pooled over 4 frames."""

    def __init__(self, device, rate=44100, n_fft=1024, hop=512, bands=64, pool=4):
        self.n_fft, self.hop, self.pool = n_fft, hop, pool
        self.window = torch.hann_window(n_fft, periodic=True, device=device, dtype=torch.float64)
        freqs = np.linspace(0, rate / 2, n_fft // 2 + 1)
        edges = np.geomspace(100.0, 16000.0, bands + 1)
        masks = np.zeros((bands, len(freqs)))
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            band = (freqs >= lo) & (freqs < hi)
            if not band.any():
                band[np.argmin(np.abs(freqs - np.sqrt(lo * hi)))] = True
            masks[k] = band / band.sum()
        self.masks = torch.from_numpy(masks).to(device)  # (bands, freq) float64, rows average

    def __call__(self, wave):
        batch, ears, samples = wave.shape
        with torch.autocast("cuda", enabled=False):
            x = wave.double().reshape(batch * ears, samples)
            half = self.n_fft // 2
            padded_len = samples + 2 * half
            frames = -(-(padded_len - self.n_fft) // self.hop) + 1
            extra = (frames - 1) * self.hop + self.n_fft - padded_len
            x = F.pad(x, (half, half + extra))
            spec = torch.stft(x, self.n_fft, self.hop, window=self.window, center=False,
                              return_complex=True) / self.window.sum()
            spec = spec.reshape(batch, ears, *spec.shape[-2:])
            keep = spec.shape[-1] // self.pool * self.pool
            spec = spec[..., :keep]
            pool = lambda z: z.reshape(*z.shape[:-1], keep // self.pool, self.pool).mean(-1)
            power = spec.real.square() + spec.imag.square()
            band_power = pool(torch.einsum("bcft,kf->bckt", power, self.masks))
            cross = spec[:, 0] * spec[:, 1].conj()
            re = pool(torch.einsum("bft,kf->bkt", cross.real, self.masks))
            im = pool(torch.einsum("bft,kf->bkt", cross.imag, self.masks))
            phase = torch.atan2(im, re)
            out = torch.stack((torch.log10(band_power[:, 0] + 1e-12), torch.log10(band_power[:, 1] + 1e-12),
                               phase.cos(), phase.sin()), 1)
        return out.float()


class LearnedAudio:
    """Frozen audio encoder learned offline (study/repr_train.py, tfcnn) on TfInput."""

    def __init__(self, device, asset):
        from study.repr_train import TfCnn
        payload = torch.load(WEIGHTS / asset / "encoder.pth", map_location="cpu", weights_only=True)
        self.view = payload.get("input", "all")  # assets before the 'diff' option used 'all'
        self.encoder = TfCnn(in_channels=3 if self.view == "diff" else 4)
        self.encoder.load_state_dict(payload["encoder"], strict=True)
        self.encoder = self.encoder.to(device).eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.mean, self.std = (t.to(device) for t in payload["stats"])
        self.tf = TfInput(device)
        self.dim = self.encoder.body[-1].out_features

    def __call__(self, wave):
        with torch.no_grad():
            from study.repr_train import tf_view
            return self.encoder((tf_view(self.tf(wave), self.view) - self.mean) / self.std)


class FrozenFeatures:
    def __init__(self, device, vision=False, audio=False, encoder_precision="float32", loudness=False,
                 vision_mode="cls", vision_res=126, audio_mode="mean", cache_vision=False,
                 audio_backbone="wavjepa", vision_backbone="dinov2", binaural=False,
                 binaural_groups=BINAURAL_GROUPS, binaural_level=False, audio_learned=None, spatial_map=False,
                 audio_rate=44100):
        self.learned = LearnedAudio(device, audio_learned) if audio_learned else None
        self.spatial_map = spatial_map
        self.binaural = (BinauralCues(device, rate=audio_rate, groups=binaural_groups, level=binaural_level)
                         if binaural else None)
        if encoder_precision not in ("float32", "bfloat16"):
            raise ValueError(encoder_precision)
        if loudness and not audio:
            raise ValueError("loudness features need the audio encoder")
        if vision_mode not in ("cls", "patch") or audio_mode not in ("mean", "tokens"):
            raise ValueError((vision_mode, audio_mode))
        self.loudness = loudness
        self.vision_mode, self.vision_res, self.audio_mode = vision_mode, vision_res, audio_mode
        # Frozen visual features depend only on the frame. With cache_vision each distinct
        # frame is encoded once, alone (batch of one), and looked up afterwards.
        self.cache_vision = cache_vision
        self._vision_cache = {}
        self.device = device
        self.encoder_precision = encoder_precision
        self.vision = self.audio = None
        if vision and vision_backbone == "clip":
            self.vision = load_clip_vision(WEIGHTS / CLIP_ASSET).to(device)
            self.rgb_mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=device).view(1, 3, 1, 1)
            self.rgb_std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=device).view(1, 3, 1, 1)
        elif vision:
            self.vision = load_backbone(WEIGHTS / VISION_ASSET).to(device)
            self.rgb_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
            self.rgb_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        self.audio_backbone = audio_backbone
        if audio and audio_backbone == "gram":
            from torchaudio.transforms import MelSpectrogram, Resample

            path = WEIGHTS / GRAM_ASSET
            cls = audio_model_class(path, "_replica_gramt_binaural_time", "modeling_gramt_binaural_time",
                                    "GRAMTBinauralTimeModel")
            self.audio = load_backbone(path, cls).model.to(device)
            # Same front end as the model's BinauralFeatureExtractor (32 kHz, 128 log-mel bins,
            # 1024-point window, 10 ms hop), computed on the GPU for the whole batch.
            self.resample = Resample(44100, 32000).to(device)
            self.mel = MelSpectrogram(sample_rate=32000, n_fft=1024, win_length=1024, hop_length=320,
                                      f_min=50, f_max=16000, n_mels=128, power=2.0).to(device)
        elif audio:
            from torchaudio.transforms import Resample

            path = WEIGHTS / AUDIO_ASSET
            self.audio = load_backbone(path, audio_model_class(path)).model.to(device)
            self.resample = Resample(44100, self.audio.sample_rate).to(device)

    def observation_space(self, raw):
        keep = {"rgb", "depth", "spectrogram", "audiogoal", "pointgoal_with_gps_compass", "waypoint_mask"}
        if self.spatial_map:
            if "spatial_map" not in raw.spaces:
                raise ValueError("spatial_map variant needs envs built with replica_config(spatial_map=True)")
            keep.add("spatial_map")
        result = {key: sensor for key, sensor in raw.spaces.items() if key in keep}
        if self.vision is not None:
            del result["rgb"]
            width = self.vision.config.hidden_size
            if self.vision_mode == "cls":
                shape = (width,)
            else:
                grid = self.vision_res // self.vision.config.patch_size
                shape = (width, grid, grid)
            result["vision_features"] = spaces.Box(-float("inf"), float("inf"), shape)
        if self.audio is not None:
            del result["audiogoal"]
            if self.audio_backbone == "gram":
                shape = (self.audio.encoder_embedding_dim + (2 if self.loudness else 0),)
            elif self.audio_mode == "mean":
                shape = (2 * self.audio.encoder_embedding_dim + (2 if self.loudness else 0),)
            else:
                shape = (2, self._audio_tokens(), self.audio.encoder_embedding_dim)
            result["audio_features"] = spaces.Box(-float("inf"), float("inf"), shape)
        if self.learned is not None:
            result.pop("audiogoal", None)
            result["learned_audio"] = spaces.Box(-float("inf"), float("inf"), (self.learned.dim,))
        if self.binaural is not None:
            result.pop("audiogoal", None)
            result["binaural_features"] = spaces.Box(-float("inf"), float("inf"), (self.binaural.dim,))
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
        allowed = {"rgb", "depth", "spectrogram", "audiogoal", "pointgoal_with_gps_compass", "waypoint_mask"}
        if self.spatial_map:
            allowed.add("spatial_map")
        obs = batch_obs([{key: value for key, value in frame.items() if key in allowed}
                         for frame in raw], device=self.device)
        if self.vision is not None:
            rgb = obs.pop("rgb")
            if self.cache_vision:
                keys = [hashlib.blake2b(np.ascontiguousarray(frame["rgb"]).tobytes(), digest_size=16).digest()
                        for frame in raw]
                for key, image in zip(keys, rgb):
                    if key not in self._vision_cache:
                        self._vision_cache[key] = self._encode_vision(image[None])[0]
                obs["vision_features"] = torch.stack([self._vision_cache[key] for key in keys])
            else:
                obs["vision_features"] = self._encode_vision(rgb)
        if self.learned is not None:
            obs["learned_audio"] = self.learned(obs["audiogoal"])
        if self.binaural is not None:
            obs["binaural_features"] = self.binaural(obs["audiogoal"])
        if (self.learned is not None or self.binaural is not None) and self.audio is None:
            obs.pop("audiogoal")
        if self.audio is not None:
            with self._encoder_context():
                obs["audio_features"] = self._encode_audio(obs.pop("audiogoal"))
        return obs

    def _encode_vision(self, rgb):
        rgb = rgb.permute(0, 3, 1, 2) / 255.0
        size = (self.vision_res, self.vision_res)
        rgb = F.interpolate(rgb, size=size, mode="bicubic", align_corners=False, antialias=True)
        normalized = (rgb - self.rgb_mean) / self.rgb_std
        with self._encoder_context():
            hidden = self.vision(normalized).last_hidden_state
        if self.vision_mode == "cls":
            return hidden[:, 0].float()
        grid = self.vision_res // self.vision.config.patch_size
        patches = hidden[:, 1:1 + grid * grid]
        return patches.transpose(1, 2).reshape(len(hidden), -1, grid, grid).float()

    def _audio_tokens(self):
        model = self.audio
        pad = model.target_length - model.sample_rate
        steps = model.output_steps
        seconds = model.target_length // model.sample_rate
        return steps - int(pad / model.sample_rate * int(steps / seconds))

    def _encode_gram(self, audio, level):
        audio = self.resample(audio)
        # The model's extractor normalises each clip (both ears together) to -14 dBFS.
        rms = audio.square().mean((-1, -2), keepdim=True).sqrt()
        audio = audio * torch.where(rms > 0, 10 ** (-14 / 20) / rms, torch.ones_like(rms))
        with torch.autocast("cuda", enabled=False):
            mel = self.mel(audio.float())  # (batch, ears, mel, frames)
        log_mel = (mel + torch.finfo(torch.float32).eps).log().transpose(2, 3)
        frames = self.audio.get_audio_representation(log_mel, strategy="raw")  # (batch, time, 768)
        pooled = frames.mean(1).float()
        return torch.cat((pooled, level), dim=1) if self.loudness else pooled

    def _encode_audio(self, audio):
        if audio.ndim != 3 or audio.shape[1:] != (2, 44100):
            raise ValueError(f"Expected 1s stereo at 44.1 kHz, got {tuple(audio.shape)}")
        # Per-ear log10 RMS of the raw 44.1 kHz waveform: the absolute level that the
        # normalisation below removes (a direct distance cue). Appended when enabled.
        level = torch.log10(audio.float().square().mean(-1).sqrt() + 1e-6)
        if self.audio_backbone == "gram":
            return self._encode_gram(audio, level)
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
        tokens = encoded.reshape(batch, 2, kept, -1)
        if self.audio_mode == "tokens":
            return tokens.float()
        pooled = tokens.mean(2).flatten(1).float()
        return torch.cat((pooled, level), dim=1) if self.loudness else pooled


def features_for(variant, device, encoder_precision="float32", cache_vision=False):
    """Frozen feature extractor for a variant name (formal or extended)."""
    from study.configuration import SCHEMES, extras
    vision, audio, _, _ = SCHEMES[variant]
    ex = extras(variant)
    return FrozenFeatures(device, vision=vision, audio=audio, encoder_precision=encoder_precision,
                          loudness=ex.get("loudness", False), vision_mode=ex.get("vision_mode", "cls"),
                          vision_res=ex.get("vision_res", 126), audio_mode=ex.get("audio_mode", "mean"),
                          cache_vision=cache_vision, audio_backbone=ex.get("audio_backbone", "wavjepa"),
                          vision_backbone=ex.get("vision_backbone", "dinov2"),
                          binaural=ex.get("audio_binaural", False),
                          binaural_groups=tuple(ex.get("binaural_groups", BINAURAL_GROUPS)),
                          binaural_level=ex.get("binaural_level", False),
                          audio_learned=ex.get("audio_learned"), spatial_map=ex.get("spatial_map", False),
                          audio_rate=16000 if ex.get("dataset") == "mp3d" else 44100)

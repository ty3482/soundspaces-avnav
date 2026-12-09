"""Controlled architecture swaps built on the upstream AudioNav policy."""

import torch
from gym import spaces
from torch import nn

from ss_baselines.av_nav.models.audio_cnn import AudioCNN
from ss_baselines.av_nav.models.rnn_state_encoder import RNNStateEncoder
from ss_baselines.av_nav.models.visual_cnn import VisualCNN
from ss_baselines.av_nav.ppo.policy import AudioNavBaselinePolicy, Policy
from ss_baselines.common.utils import CustomFixedCategorical


class GRUGate(nn.Module):
    """GTrXL gating (Parisotto et al., 2020): replaces the residual x + y by a GRU-style
    gate; the update-gate bias starts at 2 so each block starts close to the identity."""

    def __init__(self, width, bias=2.0):
        super().__init__()
        self.wr, self.ur = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.wz, self.uz = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.wg, self.ug = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.bias = nn.Parameter(torch.full((width,), bias))

    def forward(self, x, y):
        r = torch.sigmoid(self.wr(y) + self.ur(x))
        z = torch.sigmoid(self.wz(y) + self.uz(x) - self.bias)
        h = torch.tanh(self.wg(y) + self.ug(r * x))
        return (1 - z) * x + z * h


class GatedBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width))
        self.gate1, self.gate2 = GRUGate(width), GRUGate(width)

    def forward(self, x, mask):
        h = self.norm1(x)
        y = self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        x = self.gate1(x, torch.relu(y))
        return self.gate2(x, torch.relu(self.ff(self.norm2(x))))


class CausalWindow(nn.Module):
    """Recompute the same independent windows during rollout and PPO updates."""

    def __init__(self, input_size, output_size, width=256, length=32, heads=4, layers=2, gated=False):
        super().__init__()
        self.gated = gated
        self.length = length
        self.heads = heads
        self.state_width = width + 1
        self.num_recurrent_layers = length - 1
        self.input = nn.Linear(input_size, width)
        self.output = nn.Linear(width, output_size)
        self.positions = nn.Parameter(torch.empty(length, width))
        nn.init.normal_(self.positions, std=0.02)
        if gated:
            self.blocks = nn.ModuleList(GatedBlock(width, heads) for _ in range(layers))
        else:
            layer = nn.TransformerEncoderLayer(
                width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).tril())
        self.register_buffer("diagonal", torch.eye(length, dtype=torch.bool))

    def forward(self, features, state, masks):
        envs = state.shape[1]
        steps = features.shape[0] // envs
        width = self.state_width - 1
        new_tokens = self.input(features).reshape(steps, envs, width)
        tokens = torch.cat((state[..., :width], new_tokens), dim=0)
        episodes = (~masks.view(steps, envs).bool()).long().cumsum(dim=0)
        episode_timeline = torch.cat((
            episodes.new_zeros((self.length - 1, envs)),
            episodes,
        ))
        valid_timeline = torch.cat((
            state[..., width].bool(),
            torch.ones_like(episodes, dtype=torch.bool),
        ))
        window_episodes = episode_timeline.unfold(0, self.length, 1)
        valid = valid_timeline.unfold(0, self.length, 1) & window_episodes.eq(episodes[..., None])
        windows = tokens.unfold(0, self.length, 1).transpose(-1, -2)
        windows = windows.reshape(steps * envs, self.length, width) + self.positions
        valid_keys = valid.reshape(steps * envs, 1, self.length)
        # Every query has at least its diagonal, including padded queries.
        # Valid queries cannot attend to padding or an earlier episode.
        blocked = ~(self.causal & valid_keys | self.diagonal)
        blocked = blocked.repeat_interleave(self.heads, dim=0)
        if self.gated:
            encoded = windows
            for block in self.blocks:
                encoded = block(encoded, blocked)
        else:
            encoded = self.transformer(windows, mask=blocked)
        new_state = torch.cat((
            tokens[-(self.length - 1):],
            valid[-1, :, 1:].T.unsqueeze(-1).to(tokens.dtype),
        ), dim=-1)
        return self.output(encoded[:, -1]), new_state


class PatchHead(nn.Module):
    """Spatial head over a frozen patch grid: 1x1 conv to 64 channels, then a linear map."""

    def __init__(self, shape, out):
        super().__init__()
        channels, h, w = shape
        self.net = nn.Sequential(nn.Conv2d(channels, 64, 1), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(64 * h * w, out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class DepthAndVision(nn.Module):
    def __init__(self, observation_space, hidden_size):
        super().__init__()
        depth_space = spaces.Dict({"depth": observation_space["depth"]})
        self.depth = VisualCNN(depth_space, hidden_size // 2, False)
        shape = observation_space["vision_features"].shape
        self.vision = (nn.Linear(shape[0], hidden_size // 2) if len(shape) == 1
                       else PatchHead(shape, hidden_size // 2))

    def forward(self, observations):
        return torch.cat((self.depth(observations), self.vision(observations["vision_features"])), dim=1)


class AudioProjection(nn.Module):
    def __init__(self, observation_space, hidden_size):
        super().__init__()
        shape = observation_space["audio_features"].shape
        self.tokens = len(shape) == 3
        if self.tokens:  # (ears, time, width): learned attention pooling over time per ear
            self.score = nn.Linear(shape[2], 1)
            self.project = nn.Linear(shape[0] * shape[2], hidden_size)
        else:
            self.project = nn.Linear(shape[0], hidden_size)

    def forward(self, observations):
        x = observations["audio_features"]
        if self.tokens:
            weights = torch.softmax(self.score(x), dim=2)
            x = (weights * x).sum(2).flatten(1)
        return self.project(x)


class HybridAudio(nn.Module):
    """Upstream spectrogram CNN and the WavJEPA projection side by side."""

    def __init__(self, observation_space, hidden_size):
        super().__init__()
        self.cnn = AudioCNN(observation_space, hidden_size, "spectrogram")
        self.jepa = AudioProjection(observation_space, hidden_size)
        self.output_size = 2 * hidden_size

    def forward(self, observations):
        return torch.cat((self.cnn(observations), self.jepa(observations)), dim=1)


class BinauralMLP(nn.Module):
    """MLP over the per-band interaural cues (study.features.BinauralCues)."""

    def __init__(self, observation_space, hidden_size):
        super().__init__()
        width = observation_space.spaces["binaural_features"].shape[0]
        self.net = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, hidden_size), nn.ReLU())

    def forward(self, observations):
        return self.net(observations["binaural_features"])


class LearnedMLP(nn.Module):
    """MLP over the frozen offline-learned audio embedding (study.features.LearnedAudio)."""

    def __init__(self, observation_space, hidden_size):
        super().__init__()
        width = observation_space.spaces["learned_audio"].shape[0]
        self.net = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, hidden_size), nn.ReLU())

    def forward(self, observations):
        return self.net(observations["learned_audio"])


class CnnAndBinaural(nn.Module):
    """Upstream spectrogram CNN and the binaural-cue MLP side by side."""

    def __init__(self, observation_space, hidden_size):
        super().__init__()
        self.cnn = AudioCNN(observation_space, hidden_size, "spectrogram")
        self.binaural = BinauralMLP(observation_space, hidden_size)

    def forward(self, observations):
        return torch.cat((self.cnn(observations), self.binaural(observations)), dim=1)


class MapCNN(nn.Module):
    """Small CNN over the egocentric spatial memory (study.spatial_map), (3, 31, 31) -> hidden."""

    def __init__(self, observation_space, hidden_size):
        super().__init__()
        channels, size, _ = observation_space.spaces["spatial_map"].shape
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * ((size + 3) // 4) ** 2, hidden_size), nn.ReLU())

    def forward(self, observations):
        return self.net(observations["spatial_map"])


class SwappedNet(nn.Module):
    def __init__(self, observation_space, hidden_size, vision=False, audio=False, memory=False,
                 options=None):
        super().__init__()
        options = options or {}
        self.output_size = hidden_size
        self.visual_encoder = (
            DepthAndVision(observation_space, hidden_size)
            if vision else VisualCNN(observation_space, hidden_size, False)
        )
        wide = options.get("audio_hybrid") or options.get("binaural_with_cnn")
        if audio and options.get("audio_hybrid"):
            self.audio_encoder = HybridAudio(observation_space, hidden_size)
        elif audio:
            self.audio_encoder = AudioProjection(observation_space, hidden_size)
        elif options.get("binaural_with_cnn"):
            self.audio_encoder = CnnAndBinaural(observation_space, hidden_size)
        elif options.get("audio_learned"):
            self.audio_encoder = LearnedMLP(observation_space, hidden_size)
        elif options.get("audio_binaural"):
            self.audio_encoder = BinauralMLP(observation_space, hidden_size)
        else:
            self.audio_encoder = AudioCNN(observation_space, hidden_size, "spectrogram")
        self.map_encoder = MapCNN(observation_space, hidden_size) if options.get("spatial_map") else None
        fused = hidden_size * ((3 if wide else 2) + (1 if self.map_encoder is not None else 0))
        if memory:
            self.state_encoder = CausalWindow(
                fused, hidden_size, width=options.get("tf_width", 256),
                length=options.get("tf_window", 32), layers=options.get("tf_layers", 2),
                gated=options.get("tf_gated", False))
        else:
            self.state_encoder = RNNStateEncoder(fused, hidden_size,
                                                 num_layers=options.get("gru_layers", 1))

    @property
    def num_recurrent_layers(self):
        return self.state_encoder.num_recurrent_layers

    def forward(self, observations, state, prev_actions, masks):
        # selectable waypoints of this batch (study.waypoints), read by MaskedCategorical
        self.waypoint_mask = observations.get("waypoint_mask") if hasattr(observations, "get") else None
        parts = [self.audio_encoder(observations), self.visual_encoder(observations)]
        if self.map_encoder is not None:
            parts.append(self.map_encoder(observations))
        fused = torch.cat(parts, dim=1)
        return self.state_encoder(fused, state, masks)


class MaskedCategorical(nn.Module):
    """Action head that excludes non-selectable waypoints (AV-WaN-style action masking).

    The mask comes from the observations of the batch the net has just encoded (every caller
    runs policy.net immediately before policy.action_distribution: act, evaluate_actions and
    study.evaluate.choose_actions), so sampling, PPO log-probabilities, entropy and evaluation
    all use the same masked distribution."""

    def __init__(self, base, net):
        super().__init__()
        self.base = base
        object.__setattr__(self, "_net", net)  # reference only, not a submodule

    def forward(self, features):
        distribution = self.base(features)
        mask = getattr(self._net, "waypoint_mask", None)
        if mask is None:
            return distribution
        logits = distribution.logits.masked_fill(mask.reshape(distribution.logits.shape) < 0.5, -1e9)
        return CustomFixedCategorical(logits=logits)


ARCH_OPTIONS = ("tf_width", "tf_window", "tf_layers", "tf_gated", "gru_layers", "audio_hybrid",
                "audio_binaural", "binaural_with_cnn", "pointgoal", "audio_learned", "spatial_map",
                "waypoints")


def make_policy(observations, actions, hidden_size, vision=False, audio=False, memory=False,
                options=None):
    arch = {k: v for k, v in (options or {}).items() if k in ARCH_OPTIONS}
    if arch.get("pointgoal"):  # upstream PointGoal agent: RGB-D CNN + goal vector, no audio
        return AudioNavBaselinePolicy(observations, actions, "pointgoal_with_gps_compass", hidden_size)
    if not (vision or audio or memory or arch):
        return AudioNavBaselinePolicy(observations, actions, "spectrogram", hidden_size)
    net = SwappedNet(observations, hidden_size, vision=vision, audio=audio, memory=memory, options=arch)
    policy = Policy(net, actions.n)
    wp = arch.get("waypoints")
    if isinstance(wp, dict) and wp.get("mask"):
        policy.action_distribution = MaskedCategorical(policy.action_distribution, net)
    if (options or {}).get("aux_goal"):
        # Auxiliary goal prediction (study.train.AuxPPO): linear read-out of the recurrent
        # features -> (log(1 + distance), cos bearing, sin bearing) of the sound source. Trained
        # with privileged labels in training only; never used to act.
        policy.aux_goal_head = nn.Linear(hidden_size, 3)
    return policy


def recurrent_shape(policy):
    return (
        policy.net.num_recurrent_layers,
        getattr(policy.net.state_encoder, "state_width", policy.net.output_size),
    )

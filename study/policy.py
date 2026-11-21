"""Controlled architecture swaps built on the upstream AudioNav policy."""

import torch
from gym import spaces
from torch import nn

from ss_baselines.av_nav.models.audio_cnn import AudioCNN
from ss_baselines.av_nav.models.rnn_state_encoder import RNNStateEncoder
from ss_baselines.av_nav.models.visual_cnn import VisualCNN
from ss_baselines.av_nav.ppo.policy import AudioNavBaselinePolicy, Policy


class CausalWindow(nn.Module):
    """Recompute the same independent windows during rollout and PPO updates."""

    def __init__(self, input_size, output_size, width=256, length=32, heads=4):
        super().__init__()
        self.length = length
        self.heads = heads
        self.state_width = width + 1
        self.num_recurrent_layers = length - 1
        self.input = nn.Linear(input_size, width)
        self.output = nn.Linear(width, output_size)
        self.positions = nn.Parameter(torch.empty(length, width))
        nn.init.normal_(self.positions, std=0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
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
        encoded = self.transformer(windows, mask=blocked)
        new_state = torch.cat((
            tokens[-(self.length - 1):],
            valid[-1, :, 1:].T.unsqueeze(-1).to(tokens.dtype),
        ), dim=-1)
        return self.output(encoded[:, -1]), new_state


class DepthAndVision(nn.Module):
    def __init__(self, observation_space, hidden_size):
        super().__init__()
        depth_space = spaces.Dict({"depth": observation_space["depth"]})
        self.depth = VisualCNN(depth_space, hidden_size // 2, False)
        self.vision = nn.Linear(observation_space["vision_features"].shape[0], hidden_size // 2)

    def forward(self, observations):
        return torch.cat((self.depth(observations), self.vision(observations["vision_features"])), dim=1)


class AudioProjection(nn.Module):
    def __init__(self, observation_space, hidden_size):
        super().__init__()
        self.project = nn.Linear(observation_space["audio_features"].shape[0], hidden_size)

    def forward(self, observations):
        return self.project(observations["audio_features"])


class SwappedNet(nn.Module):
    def __init__(self, observation_space, hidden_size, vision=False, audio=False, memory=False):
        super().__init__()
        self.output_size = hidden_size
        self.visual_encoder = (
            DepthAndVision(observation_space, hidden_size)
            if vision else VisualCNN(observation_space, hidden_size, False)
        )
        self.audio_encoder = (
            AudioProjection(observation_space, hidden_size)
            if audio else AudioCNN(observation_space, hidden_size, "spectrogram")
        )
        self.state_encoder = (
            CausalWindow(hidden_size * 2, hidden_size)
            if memory else RNNStateEncoder(hidden_size * 2, hidden_size)
        )

    @property
    def num_recurrent_layers(self):
        return self.state_encoder.num_recurrent_layers

    def forward(self, observations, state, prev_actions, masks):
        fused = torch.cat((self.audio_encoder(observations), self.visual_encoder(observations)), dim=1)
        return self.state_encoder(fused, state, masks)


def make_policy(observations, actions, hidden_size, vision=False, audio=False, memory=False):
    if not (vision or audio or memory):
        return AudioNavBaselinePolicy(observations, actions, "spectrogram", hidden_size)
    net = SwappedNet(observations, hidden_size, vision=vision, audio=audio, memory=memory)
    return Policy(net, actions.n)


def recurrent_shape(policy):
    return (
        policy.net.num_recurrent_layers,
        getattr(policy.net.state_encoder, "state_width", policy.net.output_size),
    )

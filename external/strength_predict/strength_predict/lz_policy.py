"""Leela Zero (v1/v2 text weights, 19x19) policy + value inference in PyTorch.

Re-implements the forward pass of upstream leela-zero src/Network.cpp (GPL-3.0-or-later, see
third_party/README.md). Output: raw softmax over 362 moves (pass last), *not* masked for legality, and the
pre-move win probability of the player to move.
"""
import gzip

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBN(nn.Module):
    def __init__(self, arrays, inputs, outputs, kernel):
        super().__init__()
        w, bias, mean, var = arrays
        self.register_buffer('weight', torch.from_numpy(w.reshape(outputs, inputs, kernel, kernel).copy()))
        self.register_buffer('mean', torch.from_numpy((mean - bias).copy()))
        self.register_buffer('scale', torch.from_numpy((1.0 / np.sqrt(var + 1e-5)).copy()))
        self.padding = kernel // 2

    def forward(self, x, residual=None):
        x = F.conv2d(x, self.weight, padding=self.padding)
        x = (x - self.mean[None, :, None, None]) * self.scale[None, :, None, None]
        return F.relu(x if residual is None else x + residual)


class Policy(nn.Module):
    """Load a native Leela Zero .txt.gz network with policy and value heads."""

    def __init__(self, path, device='cpu'):
        super().__init__()
        with gzip.open(path, 'rt') as f:
            version = f.readline().strip()
            if version not in ('1', '2'):
                raise ValueError(f'{path}: unsupported Leela Zero network version {version!r}')
            lines = f.readlines()
        blocks, remainder = divmod(len(lines) - 18, 8)
        if remainder or blocks < 0:
            raise ValueError(f'{path}: invalid Leela Zero weights file')
        self.version = int(version)
        arrays = [np.array(line.split(), dtype=np.float32) for line in lines]
        channels = len(arrays[1])
        self.input = _ConvBN(arrays[:4], 18, channels, 3)
        self.layers = nn.ModuleList(_ConvBN(arrays[i:i + 4], channels, channels, 3)
                                    for i in range(4, 4 + blocks * 8, 4))
        head = 4 + blocks * 8
        self.policy_conv = _ConvBN(arrays[head:head + 4], channels, 2, 1)
        self.register_buffer('policy_weight', torch.from_numpy(arrays[head + 4].reshape(362, 722).copy()))
        self.register_buffer('policy_bias', torch.from_numpy(arrays[head + 5].copy()))
        v = head + 6
        self.value_conv = _ConvBN(arrays[v:v + 4], channels, 1, 1)
        self.register_buffer('value_weight1', torch.from_numpy(arrays[v + 4].reshape(256, 361).copy()))
        self.register_buffer('value_bias1', torch.from_numpy(arrays[v + 5].copy()))
        self.register_buffer('value_weight2', torch.from_numpy(arrays[v + 6].reshape(1, 256).copy()))
        self.register_buffer('value_bias2', torch.from_numpy(arrays[v + 7].copy()))
        self.to(device).eval()

    @torch.inference_mode()
    def policy_and_value(self, features):
        """features [N,18,19,19] (8 own + 8 opponent history planes, black / white to move) ->
        (policy [N,362], value [N]) with value = win probability of the player to move."""
        x = self.input(features)
        for i in range(0, len(self.layers), 2):
            x = self.layers[i + 1](self.layers[i](x), x)
        policy = F.softmax(F.linear(self.policy_conv(x).flatten(1), self.policy_weight, self.policy_bias), dim=1)
        value = self.value_conv(x).flatten(1)
        value = F.relu(F.linear(value, self.value_weight1, self.value_bias1))
        value = (1 + torch.tanh(F.linear(value, self.value_weight2, self.value_bias2).squeeze(1))) / 2
        if self.version == 2:
            value = torch.where(features[:, 17, 0, 0] > 0.5, 1 - value, value)
        return policy, value

    @torch.inference_mode()
    def policy_and_value_fp16(self, features):
        """CUDA FP16 autocast trunk, FP32 softmax / value activation (used for the 10 extra strong teachers)."""
        if features.device.type != 'cuda':
            raise RuntimeError('fp16-autocast inference requires a CUDA device; use --precision fp32 on CPU')
        with torch.autocast('cuda', dtype=torch.float16):
            x = self.input(features)
            for i in range(0, len(self.layers), 2):
                x = self.layers[i + 1](self.layers[i](x), x)
            logits = F.linear(self.policy_conv(x).flatten(1), self.policy_weight, self.policy_bias)
            value = self.value_conv(x).flatten(1)
            value = F.relu(F.linear(value, self.value_weight1, self.value_bias1))
            value = F.linear(value, self.value_weight2, self.value_bias2).squeeze(1)
        value = (1 + torch.tanh(value.float())) / 2
        if self.version == 2:  # same perspective flip as the FP32 path (extra10 'LZ ELF v0' is a v2 network)
            value = torch.where(features[:, 17, 0, 0] > 0.5, 1 - value, value)
        return F.softmax(logits.float(), dim=1), value

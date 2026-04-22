"""
Multi-Band SO(3)-Equivariant Rotary Position Embedding for Point Clouds
(MB-LieRoPE)

Combines:
  - Direction A: continuous coords + learnable anchor directions per band
  - Direction B: learnable block-diagonal Lie generators (so(c)) per band
"""

import math

import torch
import torch.nn as nn


def _skew(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix - matrix.transpose(-1, -2))


class MBLieRoPE(nn.Module):
    def __init__(
        self,
        head_dim: int,
        n_bands: int = 4,
        bases=(50.0, 100.0, 500.0, 2000.0),
        z_aniso: float = 0.3,
        learnable_directions: bool = True,
        learnable_generators: bool = True,
        learnable_gate: bool = True,
        phase_table_size: int = 2048,
        coord_scale: float = 1.0,
    ):
        super().__init__()
        assert head_dim % n_bands == 0, (
            f"head_dim {head_dim} must be divisible by n_bands {n_bands}"
        )
        assert len(bases) == n_bands, (
            f"bases must have length n_bands={n_bands}, got {len(bases)}"
        )

        self.head_dim = head_dim
        self.n_bands = n_bands
        self.block = head_dim // n_bands
        self.phase_table_size = phase_table_size
        self.coord_scale = coord_scale

        inv_freq = torch.tensor(
            [1.0 / float(base) for base in bases], dtype=torch.float32
        )
        self.register_buffer("inv_freq", inv_freq)

        directions = self._init_directions(n_bands, z_aniso)
        if learnable_directions:
            self.directions_raw = nn.Parameter(directions)
        else:
            self.register_buffer("directions_raw", directions)

        generators = self._init_generators(n_bands, self.block)
        if learnable_generators:
            self.G_raw = nn.Parameter(generators)
        else:
            self.register_buffer("G_raw", generators)

        if learnable_gate:
            self.band_logits = nn.Parameter(torch.zeros(n_bands))
        else:
            self.register_buffer("band_logits", torch.zeros(n_bands))

        self._phase_cache = {}
        self._phase_range = None

    @staticmethod
    def _init_directions(n_bands: int, z_aniso: float) -> torch.Tensor:
        golden = (1 + 5**0.5) / 2
        index = torch.arange(n_bands, dtype=torch.float32)
        phi = 2 * math.pi * index / golden
        cos_theta = 1 - 2 * (index + 0.5) / n_bands
        sin_theta = torch.sqrt(torch.clamp(1 - cos_theta**2, min=0.0))
        x = sin_theta * torch.cos(phi)
        y = sin_theta * torch.sin(phi)
        z = cos_theta * z_aniso
        directions = torch.stack([x, y, z], dim=-1)
        directions = directions / directions.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return directions

    @staticmethod
    def _init_generators(n_bands: int, block: int) -> torch.Tensor:
        assert block % 2 == 0, (
            "block size (head_dim / n_bands) must be even for MB-LieRoPE"
        )
        generators = torch.zeros(n_bands, block, block)
        base_rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
        for band in range(n_bands):
            for pair in range(block // 2):
                start = 2 * pair
                generators[band, start : start + 2, start : start + 2] = base_rotation
        return generators

    @property
    def directions(self) -> torch.Tensor:
        return self.directions_raw / self.directions_raw.norm(
            dim=-1, keepdim=True
        ).clamp(min=1e-6)

    @property
    def generators(self) -> torch.Tensor:
        return _skew(self.G_raw)

    def _build_phase_table(self, device, dtype):
        table_size = self.phase_table_size
        theta = torch.linspace(
            -math.pi,
            math.pi,
            table_size,
            device=device,
            dtype=torch.float32,
        )
        self._phase_range = (-math.pi, math.pi)

        generators = self.generators.to(device=device, dtype=torch.float32)
        theta_generators = theta.view(1, table_size, 1, 1) * generators.view(
            self.n_bands, 1, self.block, self.block
        )
        rotations = torch.matrix_exp(theta_generators)
        return rotations.to(dtype)

    def _get_phase_table(self, device, dtype):
        if self.training:
            return self._build_phase_table(device, dtype)

        key = (device, dtype)
        if key not in self._phase_cache:
            self._phase_cache[key] = self._build_phase_table(device, dtype)
        return self._phase_cache[key]

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor):
        assert tokens.shape[-1] == self.head_dim, (
            f"expected head_dim={self.head_dim}, got {tokens.shape[-1]}"
        )
        assert positions.ndim == 2 and positions.shape[-1] == 3, (
            f"positions must be [N, 3], got {tuple(positions.shape)}"
        )
        assert positions.shape[0] == tokens.shape[0], (
            "positions and tokens must have the same first dimension"
        )

        n_tokens, n_heads, head_dim = tokens.shape
        n_bands = self.n_bands
        block = self.block

        pos = positions.to(device=tokens.device, dtype=torch.float32) * self.coord_scale
        directions = self.directions.to(device=pos.device, dtype=pos.dtype)
        projection = pos @ directions.transpose(0, 1)

        phase = projection * self.inv_freq.to(device=pos.device, dtype=pos.dtype).view(
            1, n_bands
        )
        phase = torch.remainder(phase + math.pi, 2 * math.pi) - math.pi

        table = self._get_phase_table(tokens.device, tokens.dtype)
        table_size = table.shape[1]
        lower, upper = self._phase_range
        indices = ((phase - lower) / (upper - lower) * (table_size - 1)).round().long()
        indices = indices.clamp(0, table_size - 1)

        gather_index = indices.transpose(0, 1).view(n_bands, n_tokens, 1, 1).expand(
            n_bands, n_tokens, block, block
        )
        rotations = torch.gather(table, dim=1, index=gather_index)
        rotations = rotations.permute(1, 0, 2, 3)

        gate = torch.softmax(self.band_logits, dim=0).to(tokens.dtype)
        identity = torch.eye(
            block, device=tokens.device, dtype=tokens.dtype
        ).view(1, 1, block, block)
        rotations = (1 - gate.view(1, n_bands, 1, 1)) * identity + gate.view(
            1, n_bands, 1, 1
        ) * rotations

        tokens = tokens.view(n_tokens, n_heads, n_bands, block)
        tokens = torch.einsum("nbij,nhbj->nhbi", rotations, tokens)
        return tokens.reshape(n_tokens, n_heads, head_dim)

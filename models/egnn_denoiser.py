"""EGNN-based denoiser for spectral volume diffusion.

Replaces the 2D UNet denoiser with an E(3)-invariant graph neural network.
Each atom is a graph node with K*6 spectral features; edges are fully connected
with pairwise distances. Message passing respects molecular geometry.

Reuses EGNN from models/encoders/egnn_pytorch.py (lucidrains implementation).
"""

import math

import torch
import torch.nn as nn
from models.encoders.egnn_pytorch import EGNN


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal positional embeddings for timestep encoding."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class EGNNDenoiser(nn.Module):
    """EGNN-based spectral volume denoiser.

    Predicts noise on spectral coefficients using E(3)-invariant message passing
    between atoms. Positions are fixed conditioning (not diffusion targets).

    Args:
        in_channels: input channels = num_freq * 6
        out_channels: output channels = num_freq * 6
        feats_dim: internal EGNN feature dimension
        n_layers: number of EGNN message passing layers
        m_dim: message hidden dimension per EGNN layer
        time_dim: timestep embedding dimension
        context_dim: molecular context dimension (None = no context)
    """

    def __init__(self, in_channels, out_channels, feats_dim=256, n_layers=4,
                 m_dim=64, time_dim=None, context_dim=None):
        super().__init__()
        self.feats_dim = feats_dim
        if time_dim is None:
            time_dim = feats_dim * 4

        # Input projection: K*6 → feats_dim
        self.input_proj = nn.Linear(in_channels, feats_dim)

        # Timestep embedding (same sinusoidal pattern as UNet)
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(feats_dim),
            nn.Linear(feats_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.time_proj = nn.Linear(time_dim, feats_dim)

        # FiLM context conditioning
        if context_dim is not None:
            self.context_proj = nn.Linear(context_dim, feats_dim * 2)
        else:
            self.context_proj = None

        # EGNN message passing layers (reused from egnn_pytorch.py)
        # update_coors=False: positions are fixed conditioning
        # norm_feats=True: LayerNorm for training stability
        self.layers = nn.ModuleList([
            EGNN(
                dim=feats_dim,
                m_dim=m_dim,
                norm_feats=True,
                norm_coors=False,
                update_coors=False,
                update_feats=True,
                init_eps=1e-3,
            )
            for _ in range(n_layers)
        ])

        # Output projection: feats_dim → K*6
        self.output_proj = nn.Sequential(
            nn.Linear(feats_dim, feats_dim),
            nn.GELU(),
            nn.Linear(feats_dim, out_channels),
        )

    def forward(self, x, t, context=None, pos=None):
        """Forward pass.

        Args:
            x: [B, K*6, N, 1] noisy spectral volume (UNet format)
            t: [B,] diffusion timestep indices
            context: [B, context_dim] molecular context (optional)
            pos: [B, N, 3] atom positions for distance computation

        Returns:
            out: [B, K*6, N, 1] predicted noise (same format as input)
        """
        B, C, N, _ = x.shape

        # Reshape UNet format → per-atom features
        h = x.squeeze(-1).permute(0, 2, 1)  # [B, N, K*6]

        # Input projection
        h = self.input_proj(h)  # [B, N, feats_dim]

        # Timestep embedding: broadcast to all atoms
        t_emb = self.time_mlp(t)          # [B, time_dim]
        t_emb = self.time_proj(t_emb)     # [B, feats_dim]
        h = h + t_emb.unsqueeze(1)        # [B, N, feats_dim]

        # FiLM context conditioning: broadcast to all atoms
        if context is not None and self.context_proj is not None:
            film = self.context_proj(context)         # [B, feats_dim*2]
            scale, shift = film.chunk(2, dim=-1)     # each [B, feats_dim]
            scale = scale.clamp(-2.0, 2.0)
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        # EGNN message passing (positions are read-only)
        for layer in self.layers:
            h, _ = layer(h, pos)  # EGNN returns (feats, coors); coors unchanged

        # Output projection
        out = self.output_proj(h)  # [B, N, K*6]

        # Reshape back to UNet format
        out = out.permute(0, 2, 1).unsqueeze(-1)  # [B, K*6, N, 1]
        return out


class EGNNDenoiserWrapper(nn.Module):
    """Wraps EGNNDenoiser to match UNet's forward(x, t, context) interface.

    Allows GaussianDiffusion to use EGNN without changes to diffusion.py.
    Call set_geometry(pos) before each batch.

    Args:
        denoiser: EGNNDenoiser instance
    """

    def __init__(self, denoiser):
        super().__init__()
        self.denoiser = denoiser
        self._pos = None

    def set_geometry(self, pos):
        """Set molecular geometry for the current batch.

        Args:
            pos: [B, N, 3] atom positions
        """
        self._pos = pos

    def forward(self, x, t, context=None):
        """Forward pass matching UNet interface.

        Args:
            x: [B, K*6, N, 1] noisy spectral volume
            t: [B,] timestep indices
            context: [B, context_dim] molecular context

        Returns:
            out: [B, K*6, N, 1] predicted noise
        """
        return self.denoiser(x, t, context, self._pos)

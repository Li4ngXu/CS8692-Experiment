import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from models.diffusion import GaussianDiffusion, make_beta_schedule
from models.egnn_denoiser import SinusoidalPositionEmbeddings, EGNNDenoiser, EGNNDenoiserWrapper

# 3D U-Net for spectral generation (based on GID approach)
class UNet3DModel(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_dim=256, num_layers=3, context_dim=None):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # === TIME EMBEDDING ===
        time_dim = hidden_dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_dim),
            nn.Linear(hidden_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # === CONTEXT CONDITIONING (optional) ===
        # FiLM: projects context → scale + shift applied to time embedding
        # t_emb = t_emb * (1 + scale) + shift  (stronger than additive)
        self.context_proj = nn.Linear(context_dim, time_dim * 2) if context_dim is not None else None

        # Encoder
        self.encoders = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        self.encoder_time_projs = nn.ModuleList()  # Time projections for each level

        # First layer
        self.encoders.append(nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        ))
        self.encoder_time_projs.append(nn.Linear(time_dim, hidden_dim))

        # Downsampling layers
        for i in range(num_layers - 1):
            dim = hidden_dim * (2 ** i)
            dim_out = dim * 2
            self.downsamplers.append(nn.Conv2d(dim, dim_out, kernel_size=3, stride=2, padding=1))
            self.encoders.append(nn.Sequential(
                nn.Conv2d(dim_out, dim_out, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim_out),
                nn.GELU(),
                nn.Conv2d(dim_out, dim_out, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim_out),
                nn.GELU()
            ))
            self.encoder_time_projs.append(nn.Linear(time_dim, dim_out))

        # Bottleneck
        bottleneck_dim = hidden_dim * (2 ** (num_layers - 1))
        self.bottleneck = nn.Sequential(
            nn.Conv2d(bottleneck_dim, bottleneck_dim * 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, bottleneck_dim * 2),
            nn.GELU(),
            nn.Conv2d(bottleneck_dim * 2, bottleneck_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, bottleneck_dim),
            nn.GELU()
        )
        self.bottleneck_time_proj = nn.Linear(time_dim, bottleneck_dim)

        # Decoder
        self.decoders = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        self.decoder_time_projs = nn.ModuleList()

        for i in range(num_layers - 1, 0, -1):
            dim = hidden_dim * (2 ** i)
            dim_out = dim // 2
            self.upsamplers.append(
                nn.ConvTranspose2d(dim, dim_out, kernel_size=3, stride=2, padding=1, output_padding=1))
            self.decoders.append(nn.Sequential(
                nn.Conv2d(dim, dim_out, kernel_size=3, padding=1),  # dim because of skip connection
                nn.GroupNorm(8, dim_out),
                nn.GELU(),
                nn.Conv2d(dim_out, dim_out, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim_out),
                nn.GELU()
            ))
            self.decoder_time_projs.append(nn.Linear(time_dim, dim_out))

        # Final layer
        self.final_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=1)

    def forward(self, x, t, context=None):
        """
        x: (B, C, N, 1)
        t: (B,) timestep indices
        context: (B, context_dim) optional structural context from encoder
        """
        # === GET TIME EMBEDDING ===
        t_emb = self.time_mlp(t)  # (B, time_dim)

        # Fuse encoder context via FiLM: t_emb = t_emb * (1 + scale) + shift
        if context is not None and self.context_proj is not None:
            film = self.context_proj(context)                  # (B, time_dim*2)
            scale, shift = film.chunk(2, dim=-1)               # each (B, time_dim)
            scale = scale.clamp(-2.0, 2.0)                     # prevent FiLM explosion
            t_emb = t_emb * (1.0 + scale) + shift

        # Internal auto-padding
        B, C, N, W = x.shape
        pad_to = 2 ** (self.num_layers - 1)
        padding_needed = (pad_to - (N % pad_to)) % pad_to

        if padding_needed > 0:
            x = F.pad(x, (0, 0, 0, padding_needed))

        # Encoder path with time conditioning
        skips = []
        for i in range(self.num_layers - 1):
            x = self.encoders[i](x)
            # Add time embedding (broadcast across spatial dims)
            time_proj = self.encoder_time_projs[i](t_emb)  # (B, dim)
            x = x + time_proj[:, :, None, None]  # Broadcast to (B, dim, N, W)
            skips.append(x)
            x = self.downsamplers[i](x)

        # Deepest encoder layer + Bottleneck
        x = self.encoders[-1](x)
        time_proj = self.encoder_time_projs[-1](t_emb)
        x = x + time_proj[:, :, None, None]

        x = self.bottleneck(x)
        time_proj = self.bottleneck_time_proj(t_emb)
        x = x + time_proj[:, :, None, None]

        # Decoder path with time conditioning
        for i in range(self.num_layers - 1):
            x = self.upsamplers[i](x)
            skip = skips.pop()

            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

            x = torch.cat([x, skip], dim=1)
            x = self.decoders[i](x)
            time_proj = self.decoder_time_projs[i](t_emb)
            x = x + time_proj[:, :, None, None]

        out = self.final_conv(x)

        if padding_needed > 0:
            out = out[:, :, :N, :]

        return out

class PerAtomEncoder(nn.Module):
    """Per-atom self-attention encoder with mean pooling.

    Each atom contributes its type embedding + centroid-relative position.
    A 2-layer TransformerEncoder lets atoms exchange information before
    mean-pooling into a fixed-size context vector.  Different conformations
    produce different relative positions → different context vectors.
    """

    def __init__(self, atom_feature_dim, hidden_dim, n_heads=4, n_layers=2):
        super().__init__()
        self.atom_proj = nn.Sequential(
            nn.Linear(atom_feature_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, z_feats, pos):
        """
        Args:
            z_feats: [B, N, atom_feature_dim]  per-atom type embeddings
            pos:     [B, N, 3]                 atom coordinates
        Returns:
            context: [B, hidden_dim]
        """
        centroid = pos.mean(dim=1, keepdim=True)
        rel_pos = pos - centroid
        x = torch.cat([z_feats, rel_pos], dim=-1)
        x = self.atom_proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.out_norm(x)


class VibrationDiffusionModel(nn.Module):
    def __init__(self, num_atoms, num_freq, atom_feature_dim, pocket_feature_dim=None, hidden_dim=256, denoiser_type="unet", egnn_m_dim=64, egnn_layers=4):
        super().__init__()
        self.num_atoms = num_atoms
        self.num_freq = num_freq
        self.atom_feature_dim = atom_feature_dim
        self.hidden_dim = hidden_dim

        # Context encoder: atom type embeddings + 4 geometric scalars → hidden_dim
        # Geometric features: radius of gyration, mean/max/std pairwise distance
        geo_feat_dim = 4
        self.context_mlp = nn.Sequential(
            nn.Linear(atom_feature_dim + geo_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Per-atom attention encoder (replaces simple_encode for richer context)
        self.atom_attention_encoder = PerAtomEncoder(
            atom_feature_dim=atom_feature_dim,
            hidden_dim=hidden_dim,
            n_heads=4,
            n_layers=2,
        )

        # Denoiser: UNet (default) or EGNN
        self.denoiser_type = denoiser_type
        if denoiser_type == "egnn":
            self.unet = EGNNDenoiserWrapper(EGNNDenoiser(
                in_channels=num_freq * 6,
                out_channels=num_freq * 6,
                feats_dim=hidden_dim,
                n_layers=egnn_layers,
                m_dim=egnn_m_dim,
                context_dim=hidden_dim,
            ))
        else:
            self.unet = UNet3DModel(
                in_channels=num_freq * 6,  # 16 freq * 3 directions * 2 real/imag
                out_channels=num_freq * 6,
                hidden_dim=hidden_dim,
                num_layers=3,
                context_dim=hidden_dim,
            )
        
        # Diffusion model
        betas = make_beta_schedule(
            schedule="cosine",
            n_timestep=1000,
            linear_start=1e-5,
            linear_end=1e-2
        )
        
        self.diffusion = GaussianDiffusion(
            net=self.unet,
            betas=betas
        )
    
    def simple_encode(self, z_feats_mean, pos=None):
        """
        Stable context encoder: mean-pooled atom embeddings + optional geometric scalars.

        Args:
            z_feats_mean: [B, atom_feature_dim]  mean atom type embeddings per molecule
            pos:          [B, N, 3]              atom coordinates (optional)
        Returns:
            context: [B, hidden_dim]
        """
        if pos is not None:
            # Radius of gyration: mean squared distance from centroid, then sqrt
            centroid = pos.mean(dim=1, keepdim=True)               # [B, 1, 3]
            rg = ((pos - centroid) ** 2).sum(dim=-1).mean(dim=1, keepdim=True).sqrt()  # [B, 1]

            # Pairwise distances (upper triangle sufficient but symmetric is fine)
            diff  = pos.unsqueeze(2) - pos.unsqueeze(1)            # [B, N, N, 3]
            dists = diff.norm(dim=-1)                               # [B, N, N]
            mean_d = dists.mean(dim=(1, 2), keepdim=False).unsqueeze(1)   # [B, 1]
            max_d  = dists.amax(dim=(1, 2), keepdim=False).unsqueeze(1)   # [B, 1]
            std_d  = dists.std(dim=(1, 2), keepdim=False).unsqueeze(1)    # [B, 1]

            geo   = torch.cat([rg, mean_d, max_d, std_d], dim=-1)  # [B, 4]
            feats = torch.cat([z_feats_mean, geo], dim=-1)          # [B, feat+4]
        else:
            # Fall back: zero-fill geometric part so shapes match
            feats = torch.cat([
                z_feats_mean,
                torch.zeros(z_feats_mean.shape[0], 4, device=z_feats_mean.device),
            ], dim=-1)

        return self.context_mlp(feats)

    def encode_molecule(self, z_feats, pos):
        """
        Per-atom attention encoder.

        Args:
            z_feats: [B, N, atom_feature_dim]  per-atom type embeddings
            pos:     [B, N, 3]                 atom coordinates
        Returns:
            context: [B, hidden_dim]
        """
        return self.atom_attention_encoder(z_feats, pos)
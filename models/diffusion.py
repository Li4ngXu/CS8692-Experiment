import math

import torch
from torch import nn
from torch.nn import functional as F


def make_beta_schedule(
        schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3
):
    if schedule == "quad":
        betas = (
                torch.linspace(
                    linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=torch.float64
                )
                ** 2
        )

    elif schedule == "linear":
        betas = torch.linspace(
            linear_start, linear_end, n_timestep, dtype=torch.float64
        )

    elif schedule == "cosine":
        timesteps = (
                torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)

    return betas


def extract(input, t, shape):
    out = torch.gather(input, 0, t)
    reshape = [shape[0]] + [1] * (len(shape) - 1)
    out = out.reshape(*reshape)

    return out


def noise_like(shape, noise_fn, device, repeat=False):
    if repeat:
        resid = [1] * (len(shape) - 1)
        shape_one = (1, *shape[1:])

        return noise_fn(*shape_one, device=device).repeat(shape[0], *resid)

    else:
        return noise_fn(*shape, device=device)


class GaussianDiffusion(nn.Module):
    def __init__(self, net, betas):
        super().__init__()
        self.net = net
        betas = betas.type(torch.float64)
        timesteps = betas.shape[0]
        self.num_timesteps = int(timesteps)

        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, 0)
        alphas_cumprod_prev = torch.cat(
            (torch.tensor([1], dtype=torch.float64), alphas_cumprod[:-1]), 0
        )
        posterior_variance = betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)

        self.register("betas", betas)
        self.register("alphas_cumprod", alphas_cumprod)
        self.register("alphas_cumprod_prev", alphas_cumprod_prev)

        self.register("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - alphas_cumprod))
        self.register("log_one_minus_alphas_cumprod", torch.log(1 - alphas_cumprod))
        self.register("sqrt_recip_alphas_cumprod", torch.rsqrt(alphas_cumprod))  # 1/sqrt(alpha_bar)
        self.register("sqrt_recipm1_alphas_cumprod", torch.sqrt(1 / alphas_cumprod - 1))
        self.register("posterior_variance", posterior_variance)
        self.register(
            "posterior_log_variance_clipped",
            torch.log(posterior_variance.clamp(min=1e-20)),
        )
        self.register(
            "posterior_mean_coef1",
            (betas * torch.sqrt(alphas_cumprod_prev) / (1 - alphas_cumprod)),
        )
        self.register(
            "posterior_mean_coef2",
            ((1 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1 - alphas_cumprod)),
        )

    def register(self, name, tensor):
        self.register_buffer(name, tensor.type(torch.float32))

    def _entropy_freq_weights(self, num_freq, device, floor=0.01):
        """Entropy-derived frequency weights for loss.

        w_k ∝ S_HO(x_k) where x_k = hν_k/(kT), ν_k from FFT of MD17 trajectory.
        Low-freq bands dominate thermodynamic properties → higher loss weight.
        """
        cache_key = (num_freq * 6, floor)
        if hasattr(self, '_cached_freq_w') and hasattr(self, '_cached_freq_floor'):
            if self._cached_freq_floor == floor and self._cached_freq_w.shape[1] == num_freq * 6:
                return self._cached_freq_w.to(device)

        H, KB, T = 6.62607015e-34, 1.380649e-23, 300.0
        dt, ws = 0.5e-15, 128  # MD17 FFT params (window_size=128, dt=0.5fs)

        weights = []
        for k in range(num_freq):
            nu = k / (ws * dt)
            if nu <= 0:
                weights.append(0.0)
                continue
            x = H * nu / (KB * T)
            if x < 1e-8:
                s = 0.0
            elif x > 50:
                s = 0.0
            else:
                s = x / (math.exp(x) - 1) - math.log(1 - math.exp(-x))
            weights.append(s)

        w = torch.tensor(weights, dtype=torch.float32)
        w = w / w.max().clamp(min=1e-8)   # normalize to [0, 1]
        w = w.clamp(min=floor)
        # Channel layout from target_to_unet: 6 consecutive channels per band
        w = w.repeat_interleave(6).view(1, -1, 1, 1, 1)

        self._cached_freq_w = w.to(device)
        self._cached_freq_floor = floor
        return self._cached_freq_w

    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)

        return (
                extract(self.sqrt_alphas_cumprod, t, x_0.shape) * x_0
                + extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape) * noise
        )

    def p_loss(self, x_0, t, context=None, noise=None,
               use_entropy_weight=True, use_ps_loss=True, ps_loss_weight=0.1,
               entropy_weight_floor=0.01):
        """Training loss - predict noise from noisy input.

        Uses entropy-derived frequency weighting: low-frequency bands that
        dominate vibrational entropy get higher loss weight.
        Also adds auxiliary power spectrum distribution loss at low-noise
        timesteps where x_0_hat is reliable.
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        x_noise = self.q_sample(x_0, t, noise)
        x_recon = self.net(x_noise, t, context)

        # Primary: noise prediction MSE with frequency weighting
        try:
            num_freq = x_0.shape[1] // 6
            if num_freq > 1 and use_entropy_weight:
                freq_w = self._entropy_freq_weights(num_freq, x_0.device, floor=entropy_weight_floor)
                diff = (x_recon - noise) ** 2
                loss = (diff * freq_w).mean()
            else:
                loss = F.mse_loss(x_recon, noise)
        except Exception:
            loss = F.mse_loss(x_recon, noise)

        if torch.isnan(loss):
            return F.mse_loss(x_recon, noise)

        # Auxiliary: power spectrum distribution loss at low-noise timesteps
        if use_ps_loss:
            try:
                x_0_hat = self.predict_start_from_noise(x_noise, t, x_recon)
                ps_loss = self._power_spectrum_loss(x_0_hat, x_0.detach(), t, weight=ps_loss_weight)
                if not torch.isnan(ps_loss) and ps_loss > 0:
                    loss = loss + ps_loss
                if not hasattr(self, '_ps_log_count'):
                    self._ps_log_count = 0
                if self._ps_log_count < 3:
                    self._ps_log_count += 1
                    import sys
                    print(f"  [DEBUG p_loss] primary={loss.item():.4f} aux={ps_loss.item():.4f} total={(loss+ps_loss).item():.4f} x_recon shape={x_recon.shape}", file=sys.stderr)
            except Exception as e:
                import sys
                if not hasattr(self, '_ps_err_logged'):
                    print(f"  [DEBUG p_loss] auxiliary loss CRASHED: {e}", file=sys.stderr)
                    self._ps_err_logged = True

        return loss

    def _power_spectrum_loss(self, x_0_hat, x_0, t,
                              weight=0.1, t_ratio_threshold=0.5):
        """Auxiliary loss on predicted power spectrum distribution.

        At low-noise timesteps, x_0_hat is reliable. Computes normalized
        power distribution per band and penalizes distribution errors.
        This directly supervises the magnitude information that feeds
        into thermodynamic formulas (S_vib, F_vib, C_v).
        """
        # Only apply at low-noise timesteps
        t_ratio = t.float() / self.num_timesteps
        if t_ratio.max().item() < t_ratio_threshold:
            mask = torch.ones(t.shape[0], device=t.device)
        elif (t_ratio < t_ratio_threshold).any():
            mask = (t_ratio < t_ratio_threshold).float()
        else:
            return torch.tensor(0.0, device=x_0.device)

        if mask.sum() == 0:
            return torch.tensor(0.0, device=x_0.device)

        # Reshape: [B, K*6, ...] → [B, K, 6, ...]
        B = x_0_hat.shape[0]
        K = x_0_hat.shape[1] // 6
        spatial_dims = x_0_hat.shape[2:]  # e.g. (N, 1)

        pred_g = x_0_hat.view(B, K, 6, *spatial_dims)
        true_g = x_0.view(B, K, 6, *spatial_dims)

        # Power per band: sum(Re^2 + Im^2) over all spatial dims and xyz
        re_pred = pred_g[:, :, :3]
        im_pred = pred_g[:, :, 3:]
        re_true = true_g[:, :, :3]
        im_true = true_g[:, :, 3:]

        power_pred = (re_pred ** 2 + im_pred ** 2).flatten(2).sum(dim=2)  # [B, K]
        power_true = (re_true ** 2 + im_true ** 2).flatten(2).sum(dim=2)  # [B, K]

        # Normalize to probability distributions
        power_pred_n = power_pred / (power_pred.sum(dim=1, keepdim=True) + 1e-8)
        power_true_n = power_true / (power_true.sum(dim=1, keepdim=True) + 1e-8)

        # Distribution MSE, masked by low-noise timesteps
        dist_mse = ((power_pred_n - power_true_n) ** 2).mean(dim=1)  # [B]
        weighted = (dist_mse * mask).sum() / mask.sum().clamp(min=1)

        return weight * weighted

    def predict_start_from_noise(self, x_t, t, noise):
        return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
                - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(self, x_0, x_t, t):
        mean = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_0
                + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        var = extract(self.posterior_variance, t, x_t.shape)
        log_var_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)

        return mean, var, log_var_clipped

    def p_mean_variance(self, model, x, t, clip_denoised, context=None):
        # Pass timestep and optional context to model
        noise_pred = model(x, t, context)
        x_recon = self.predict_start_from_noise(x, t, noise=noise_pred)

        if clip_denoised:
            x_recon = x_recon.clamp(min=-1, max=1)

        mean, var, log_var = self.q_posterior(x_recon, x, t)

        return mean, var, log_var

    def p_sample(self, model, x, t, noise_fn, clip_denoised=True, repeat_noise=False, context=None):
        mean, _, log_var = self.p_mean_variance(model, x, t, clip_denoised, context=context)
        noise = noise_like(x.shape, noise_fn, x.device, repeat_noise)
        shape = [x.shape[0]] + [1] * (x.ndim - 1)
        nonzero_mask = (1 - (t == 0).type(torch.float32)).view(*shape)

        return mean + nonzero_mask * torch.exp(0.5 * log_var) * noise

    @torch.no_grad()
    def p_sample_loop(self, model, shape, device, noise_fn=torch.randn, context=None):
        img = noise_fn(shape, device=device)

        for i in reversed(range(self.num_timesteps)):
            img = self.p_sample(
                model,
                img,
                torch.full((shape[0],), i, dtype=torch.int64).to(device),
                noise_fn=noise_fn,
                context=context,
            )

        return img

    @torch.no_grad()
    def ddim_sample_loop(self, model, shape, device, ddim_steps=50, eta=0.0,
                         noise_fn=torch.randn, context=None):
        """DDIM sampling (Song et al. 2020).

        eta=0 : fully deterministic — fastest, no per-sample stochasticity.
        eta=1 : recovers DDPM-equivalent variance.
        ddim_steps << num_timesteps gives ~20x speedup at eta=0.
        """
        step = max(self.num_timesteps // ddim_steps, 1)
        seq  = list(range(0, self.num_timesteps, step))[:ddim_steps]

        img = noise_fn(shape, device=device)

        for i in reversed(range(len(seq))):
            t_val      = seq[i]
            t_prev_val = seq[i - 1] if i > 0 else -1

            t          = torch.full((shape[0],), t_val, dtype=torch.long, device=device)
            noise_pred = model(img, t, context)

            at      = self.alphas_cumprod[t_val].float()
            at_prev = (self.alphas_cumprod[t_prev_val].float()
                       if t_prev_val >= 0 else torch.ones(1, device=device))

            # Predicted x_0
            x0_pred = (img - (1 - at).sqrt() * noise_pred) / at.sqrt()
            x0_pred = x0_pred.clamp(-1, 1)

            # Stochastic term magnitude
            sigma_t = eta * ((1 - at_prev) / (1 - at) * (1 - at / at_prev)).clamp(min=0).sqrt()

            # Direction toward x_t
            dir_xt = (1 - at_prev - sigma_t ** 2).clamp(min=0).sqrt() * noise_pred

            rand_noise = noise_fn(shape, device=device) if eta > 0 else torch.zeros_like(img)
            img = at_prev.sqrt() * x0_pred + dir_xt + sigma_t * rand_noise

        return img

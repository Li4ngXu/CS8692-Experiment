import torch
import torch.nn as nn
import numpy as np
from models.vibration_diffusion import VibrationDiffusionModel
from utils.data_prepare import prepare_dataloader
import math

# Constants for Thermodynamics (SI units or specific kcal/mol conversions)
KB = 1.380649e-23  # Boltzmann constant J/K
H = 6.62607015e-34 # Planck constant J*s
NA = 6.02214076e23 # Avogadro constant
R = 8.314          # Gas constant J/(mol*K)

def calculate_vibrational_entropy(frequencies, power_spectrum=None, temperature=300.0,
                                   use_qrrho=True, cutoff_freq=3.0e12):
    """
    Calculates S_vib using qRRHO (quasi-rigid-rotor-harmonic-oscillator) approach.

    For frequencies above cutoff: standard harmonic oscillator entropy.
    For frequencies below cutoff: Grimme damping interpolates toward free-rotor
    entropy, preventing the divergence of S_HO as ν → 0.

    cutoff_freq: Hz, default 3e12 Hz ≈ 100 cm⁻¹ (Grimme's recommendation).
    Set use_qrrho=False to recover the original pure-harmonic behaviour.
    """
    entropy_sum = 0.0

    # If no power spectrum provided, use uniform weights
    if power_spectrum is None:
        power_spectrum = np.ones(len(frequencies))

    # Normalize power spectrum to get relative weights
    total_power = np.sum(power_spectrum)
    if total_power > 1e-10:
        weights = power_spectrum / total_power
    else:
        weights = np.ones(len(frequencies)) / len(frequencies)

    for nu, weight in zip(frequencies, weights):
        if nu <= 0 or weight <= 0:
            continue

        x = (H * nu) / (KB * temperature)

        # --- Harmonic oscillator entropy (dimensionless, multiply by R later) ---
        if x < 1e-5:
            s_ho = 1.0 - math.log(max(x, 1e-20))
        elif x > 100:
            s_ho = x * math.exp(-x)
        else:
            s_ho = (x / (math.exp(x) - 1)) - math.log(1 - math.exp(-x))

        if use_qrrho:
            # Free-rotor entropy for this mode (dimensionless)
            # μ' = h / (8π²ν)  — effective moment of inertia for frequency ν
            mu_prime = H / (8.0 * math.pi**2 * nu)
            s_fr_arg = 8.0 * math.pi**3 * mu_prime * KB * temperature / (H**2)
            if s_fr_arg > 1e-30:
                s_fr = 0.5 + 0.5 * math.log(s_fr_arg)
            else:
                s_fr = 0.0

            # Grimme damping: w → 1 for ν >> ν₀ (use HO), w → 0 for ν << ν₀ (use FR)
            w = 1.0 / (1.0 + (cutoff_freq / nu)**4)

            term = w * s_ho + (1.0 - w) * s_fr
        else:
            term = s_ho

        entropy_sum += weight * term

    return entropy_sum * R * len(frequencies)


def calculate_free_energy(frequencies, power_spectrum=None, temperature=300.0,
                           use_qrrho=True, cutoff_freq=3.0e12):
    """
    Calculates Helmholtz Free Energy F_vib using qRRHO approach.

    For frequencies above cutoff: standard harmonic oscillator free energy.
    For frequencies below cutoff: Grimme damping interpolates thermal term
    toward free-rotor free energy, preventing the divergence of F_HO as nu -> 0.
    Zero-point energy is always kept from the HO treatment (undamped).

    cutoff_freq: Hz, default 3e12 Hz ~ 100 cm^-1 (Grimme's recommendation).
    Set use_qrrho=False to recover the original pure-harmonic behaviour.
    Returns F_vib in kJ/mol.
    """
    energy_sum = 0.0

    if power_spectrum is None:
        power_spectrum = np.ones(len(frequencies))

    total_power = np.sum(power_spectrum)
    if total_power > 1e-10:
        weights = power_spectrum / total_power
    else:
        weights = np.ones(len(frequencies)) / len(frequencies)

    for nu, weight in zip(frequencies, weights):
        if nu <= 0 or weight <= 0:
            continue

        x = (H * nu) / (KB * temperature)
        zero_point = (H * nu) / 2.0  # always HO, undamped

        # HO thermal free energy: k_BT * ln(1 - exp(-x))
        if x > 100:
            thermal_ho = 0.0
        else:
            thermal_ho = KB * temperature * math.log(1 - math.exp(-x))

        if use_qrrho:
            # Free-rotor thermal free energy: -k_BT * ln(q_FR)
            # q_FR = sqrt(8*pi^3 * mu' * kB * T / h^2)
            # F_FR = -k_BT * ln(q_FR)
            mu_prime = H / (8.0 * math.pi**2 * nu)
            q_fr_sq = 8.0 * math.pi**3 * mu_prime * KB * temperature / (H**2)
            if q_fr_sq > 1e-30:
                thermal_fr = -KB * temperature * 0.5 * math.log(q_fr_sq)
            else:
                thermal_fr = 0.0

            # Grimme damping: w -> 1 for nu >> nu_0 (HO), w -> 0 for nu << nu_0 (FR)
            w = 1.0 / (1.0 + (cutoff_freq / nu)**4)

            thermal_term = w * thermal_ho + (1.0 - w) * thermal_fr
        else:
            thermal_term = thermal_ho

        e_osc = zero_point + thermal_term
        energy_sum += weight * e_osc

    # Multiply by number of modes, convert to J/mol, then to kJ/mol
    f_vib_j_mol = energy_sum * NA * len(frequencies)
    return f_vib_j_mol / 1000.0


def calculate_heat_capacity(frequencies, power_spectrum=None, temperature=300.0):
    """
    Calculates Isochoric Heat Capacity C_v using Harmonic Oscillator approximation.
    C_v = R * sum(weight_k * [x^2 * exp(x) / (exp(x) - 1)^2])
    where x = h*nu / (k_B * T)
    Returns C_v in J/(mol*K).
    """
    cv_sum = 0.0

    if power_spectrum is None:
        power_spectrum = np.ones(len(frequencies))

    total_power = np.sum(power_spectrum)
    if total_power > 1e-10:
        weights = power_spectrum / total_power
    else:
        weights = np.ones(len(frequencies)) / len(frequencies)

    for nu, weight in zip(frequencies, weights):
        if nu <= 0 or weight <= 0:
            continue

        x = (H * nu) / (KB * temperature)

        if x < 1e-5:
            term = 1.0 # Limit as x -> 0
        elif x > 100:
            term = x**2 * math.exp(-x) # Limit as x -> inf
        else:
            term = (x**2 * math.exp(x)) / ((math.exp(x) - 1)**2)

        cv_sum += weight * term

    return cv_sum * R * len(frequencies)

def calculate_entropy_per_band(frequencies, power_spectrum=None, temperature=300.0,
                                use_qrrho=True, cutoff_freq=3.0e12):
    """
    Returns per-band entropy contribution (dimensionless, before R*K scaling).
    Same logic as calculate_vibrational_entropy but returns the array instead of sum.

    Returns: np.ndarray of shape [K], each element is weight_k * term_k.
    """
    if power_spectrum is None:
        power_spectrum = np.ones(len(frequencies))

    total_power = np.sum(power_spectrum)
    if total_power > 1e-10:
        weights = power_spectrum / total_power
    else:
        weights = np.ones(len(frequencies)) / len(frequencies)

    contributions = np.zeros(len(frequencies))
    for i, (nu, weight) in enumerate(zip(frequencies, weights)):
        if nu <= 0 or weight <= 0:
            continue

        x = (H * nu) / (KB * temperature)

        if x < 1e-5:
            s_ho = 1.0 - math.log(max(x, 1e-20))
        elif x > 100:
            s_ho = x * math.exp(-x)
        else:
            s_ho = (x / (math.exp(x) - 1)) - math.log(1 - math.exp(-x))

        if use_qrrho:
            mu_prime = H / (8.0 * math.pi**2 * nu)
            s_fr_arg = 8.0 * math.pi**3 * mu_prime * KB * temperature / (H**2)
            if s_fr_arg > 1e-30:
                s_fr = 0.5 + 0.5 * math.log(s_fr_arg)
            else:
                s_fr = 0.0
            w = 1.0 / (1.0 + (cutoff_freq / nu)**4)
            term = w * s_ho + (1.0 - w) * s_fr
        else:
            term = s_ho

        contributions[i] = weight * term

    return contributions


def evaluate(checkpoint_path, molecule='aspirin', device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # 1. Load Data
    num_freq = 16
    window_size = 128
    batch_size = 1
    dataloader = prepare_dataloader(molecule=molecule, batch_size=batch_size, window_size=window_size, num_freqs=num_freq)

    # Get metadata
    sample_batch = next(iter(dataloader))
    num_atoms = sample_batch['input_pos'].shape[1]

    # 2. Initialize Model
    model = VibrationDiffusionModel(
        num_atoms=num_atoms,
        num_freq=num_freq,
        atom_feature_dim=16,
        pocket_feature_dim=16,
        hidden_dim=256
    ).to(device)

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 3. Evaluation Loop
    total_spectral_mse = 0
    total_entropy_error = 0
    num_samples = 0

    print("\nStarting Evaluation...")
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if i >= 20: break # Evaluate on 20 windows for the tiny subset test

            pos_g0 = data['input_pos'].to(device)       # [1, N, 3]
            target_s = data['spectral_target'].to(device) # [1, K, N, 6]
            z = data['z'].to(device)

            # --- Generate Prediction via Diffusion Sampling ---
            # For MD17 compatibility, we treat the molecule as its own context
            # We call the model's p_sample_loop (Inference mode)
            # Note: In your model, forward() calls p_sample_loop automatically
            predicted_s_reshaped = model(pos_g0, pos_g0, z) # [1, N, K, 2, 3]

            # --- 1. Spectral Metric: MSE ---
            # Reshape prediction back to [K, N, 6] to match target_s
            # Predicted is (1, N, K, 2, 3) -> Re/Im are at index 3
            pred_re = predicted_s_reshaped[0, :, :, 0, :] # [N, K, 3]
            pred_im = predicted_s_reshaped[0, :, :, 1, :] # [N, K, 3]
            pred_s = torch.cat([pred_re.permute(1, 0, 2), pred_im.permute(1, 0, 2)], dim=-1) # [K, N, 6]

            mse = torch.mean((pred_s - target_s[0])**2).item()
            total_spectral_mse += mse

            # --- 2. Physical Metric: Entropy ---
            # a) Convert Spectral Volume to Frequencies (Vibrational Density of States)
            # We take the magnitude of displacements at each frequency band
            # In MD17 rfft, frequency bin index 'k' corresponds to nu = k / (window_size * dt)
            dt = 0.5e-15 # rMD17 time step is 0.5 fs
            freq_axis = np.fft.rfftfreq(window_size, d=dt)[:num_freq]

            def get_thermo_from_volume(vol_tensor):
                # vol_tensor: [K, N, 6]
                mags = torch.sqrt(vol_tensor[..., :3] ** 2 + vol_tensor[..., 3:] ** 2)  # [K, N, 3]
                power_spectrum = mags.sum(dim=(1, 2)).cpu().numpy()  # [K]

                s_vib = calculate_vibrational_entropy(freq_axis, power_spectrum, temperature=300.0)
                f_vib = calculate_free_energy(freq_axis, power_spectrum, temperature=300.0)
                c_v   = calculate_heat_capacity(freq_axis, power_spectrum, temperature=300.0)
                return s_vib, f_vib, c_v

            s_pred, f_pred, cv_pred = get_thermo_from_volume(pred_s)
            s_gt, f_gt, cv_gt = get_thermo_from_volume(target_s[0])

            total_entropy_error += abs(s_pred - s_gt)
            num_samples += 1

            if i % 5 == 0:
                print(f"Sample {i} | MSE: {mse:.6f} | Pred S: {s_pred:.2f} | GT S: {s_gt:.2f}")

    print("\n--- Final Results ---")
    print(f"Average Spectral MSE: {total_spectral_mse/num_samples:.8f}")
    print(f"Average Entropy MAE:  {total_entropy_error/num_samples:.4f} J/(mol*K)")

if __name__ == "__main__":
    # Point this to your best checkpoint
    evaluate("checkpoint_epoch_100.pt")
import torch
import numpy as np
from torch_geometric.datasets import MD17
from torch.utils.data import Dataset, DataLoader

# Bypasses the dead MD17 download URL if we already have the processed data.pt files.
# IMPORTANT: Comment out the next line if you want to download the MD17 dataset automatically.
MD17.download = lambda self: print(f"Skipping download for {self.name}...")


class SpectralMD17Dataset(Dataset):
    """
    Spectral Volume Dataset for Molecular Dynamics.

    This class transforms standard MD trajectories (sequences of 3D coordinates)
    into a frequency-domain representation (Spectral Volumes).

    Input/Target Mapping:
    - Input: G_0 (The static 3D geometry of the first frame in a window).
    - Target: S (A tensor of complex Fourier coefficients representing the
      vibrational trajectory of the atoms over a period of time).
    """
    def __init__(self,
                 molecule='aspirin',
                 window_size=128,
                 num_freqs=16,
                 stride=50,
                 root='data/md17'):
        """
        Args:
            molecule: Name of the molecule in rMD17 (aspirin, benzene, etc.)
            window_size: Number of frames (T) to use for the FFT calculation.
            num_freqs: Number of low-frequency bands (K) to retain as targets.
            stride: Number of frames to skip when creating sliding windows.
            root: Directory to store/load the dataset.
        """
        print(f"Loading rMD17 dataset for: {molecule}...")
        self.dataset = MD17(root=root, name=molecule)
        self.window_size = window_size
        self.num_freqs = num_freqs
        self.stride = stride

        # Extract all frames into a single tensor: [Total_Frames, Num_Atoms, 3]
        self.all_pos = torch.stack([data.pos for data in self.dataset])
        self.num_total_frames = self.all_pos.shape[0]
        self.num_atoms = self.all_pos.shape[1]

        # Calculate start indices for the sliding windows to increase sample size
        self.indices = np.arange(0, self.num_total_frames - window_size, stride)

        # Frequency Adaptive Normalization statistics
        # We need these because high-frequency vibrations have much smaller amplitudes
        # than low-frequency domain movements. Normalization balances the gradient signal.
        self.norm_stats = None
        self._compute_normalization_stats()

    def _compute_normalization_stats(self):
        """
        Frequency Adaptive Normalization:
        Calculates the 95th percentile of the magnitude of Fourier coefficients
        independently for each frequency band K. This ensures the Diffusion Model
        gives equal weight to different vibrational energy levels.
        """
        print("Computing Frequency Adaptive Normalization stats...")
        # Use the first 100 windows to estimate the distribution of magnitudes
        sample_indices = self.indices[:min(len(self.indices), 100)]
        all_coeffs = []

        for idx in sample_indices:
            window = self.all_pos[idx : idx + self.window_size]
            # Calculate displacement relative to the anchor frame (t=0)
            displacement = window - window[0:1]

            # Perform Real FFT along the time dimension (dim 0)
            # Result: [T//2 + 1, N, 3] complex coefficients
            coeffs = torch.fft.rfft(displacement, dim=0)
            # Keep only the target number of low-frequency bands
            all_coeffs.append(coeffs[:self.num_freqs])

        # Stack samples: [100, K, N, 3]
        all_coeffs = torch.stack(all_coeffs)
        magnitudes = torch.abs(all_coeffs)

        # Calculate 95th percentile per frequency band K, flattening N and 3
        self.norm_stats = torch.quantile(magnitudes.view(len(sample_indices), self.num_freqs, -1), 0.95, dim=-1)
        # Average stats across the sampled windows
        self.norm_stats = self.norm_stats.mean(dim=0)

        # Safety: Prevent division by zero for static frequencies
        self.norm_stats[self.norm_stats == 0] = 1.0
        print("Normalization stats computed.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        """
        Retrieves a single data pair.
        Returns:
            input_pos: Static structure at t=0.
            spectral_target: Normalized complex coefficients (Real and Imag concatenated).
            z: Atomic numbers (for node features in the GNN/LDM).
        """
        start_idx = self.indices[i]
        window = self.all_pos[start_idx : start_idx + self.window_size]

        # 1. Input: Static Anchor Geometry (G_0)
        input_pos = window[0]

        # 2. Target: Spectral Representation (S)
        # We model displacement relative to the static pose
        displacement = window - window[0:1]

        # Compute frequency coefficients
        full_coeffs = torch.fft.rfft(displacement, dim=0)
        coeffs = full_coeffs[:self.num_freqs]

        # 3. Apply Normalization
        # Divide each frequency band by its computed 95th percentile
        norm_val = self.norm_stats.view(self.num_freqs, 1, 1)
        normalized_coeffs = coeffs / norm_val

        # 4. Prepare for Diffusion UNet
        # Diffusion models typically operate on real tensors.
        # We concatenate the Real and Imaginary parts of (x, y, z) into a 6-channel vector.
        # Resulting shape: [K, N, 6] where 6 = (Re_x, Re_y, Re_z, Im_x, Im_y, Im_z)
        target = torch.cat([normalized_coeffs.real, normalized_coeffs.imag], dim=-1)

        # Atom types (Atomic numbers)
        z = self.dataset[0].z

        return {
            'input_pos': input_pos,    # [N, 3]
            'spectral_target': target, # [K, N, 6]
            'z': z                     # [N]
        }

def _make_loader(subset, batch_size, shuffle, num_workers, pin_memory):
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


def prepare_dataloader(molecule='aspirin', batch_size=16, window_size=128, num_freqs=16,
                       num_workers=4, pin_memory=True, shuffle=True):
    """Single loader (no split) — kept for backward compatibility."""
    dataset = SpectralMD17Dataset(molecule=molecule, window_size=window_size, num_freqs=num_freqs)
    return _make_loader(dataset, batch_size, shuffle=shuffle,
                        num_workers=num_workers, pin_memory=pin_memory)


def prepare_split_dataloaders(molecule='aspirin', batch_size=16, window_size=128, num_freqs=16,
                               val_ratio=0.1, num_workers=4, pin_memory=True):
    """
    Returns (train_loader, val_loader) with a contiguous temporal split.

    The last `val_ratio` fraction of windows is used as validation so that
    the model is tested on later parts of the trajectory (no temporal leakage).
    """
    dataset  = SpectralMD17Dataset(molecule=molecule, window_size=window_size, num_freqs=num_freqs)
    n_total  = len(dataset)
    n_val    = max(1, int(n_total * val_ratio))
    n_train  = n_total - n_val

    # Contiguous split: first n_train windows → train, last n_val → val
    train_indices = list(range(n_train))
    val_indices   = list(range(n_train, n_total))

    from torch.utils.data import Subset
    train_set = Subset(dataset, train_indices)
    val_set   = Subset(dataset, val_indices)

    train_loader = _make_loader(train_set, batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = _make_loader(val_set,   batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader

def prepare_temporal_split_dataloaders(molecule='aspirin', batch_size=16, window_size=128,
                                       num_freqs=16, train_ratio=0.7, val_ratio=0.1,
                                       eval_ratio=0.2, num_workers=4, pin_memory=True):
    """
    Returns (train_loader, val_loader, eval_loader) with contiguous temporal splits.

    The sliding windows are split in order: first `train_ratio` → train,
    next `val_ratio` → val, last `eval_ratio` → eval.  No random shuffling
    across split boundaries — prevents temporal leakage from adjacent frames.
    """
    from torch.utils.data import Subset

    dataset = SpectralMD17Dataset(molecule=molecule, window_size=window_size, num_freqs=num_freqs)
    n_total = len(dataset)
    n_train = int(n_total * train_ratio)
    n_val   = int(n_total * val_ratio)
    # eval gets whatever is left (handles rounding)
    n_eval  = n_total - n_train - n_val

    train_set = Subset(dataset, list(range(n_train)))
    val_set   = Subset(dataset, list(range(n_train, n_train + n_val)))
    eval_set  = Subset(dataset, list(range(n_train + n_val, n_total)))

    train_loader = _make_loader(train_set, batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = _make_loader(val_set,   batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=pin_memory)
    eval_loader  = _make_loader(eval_set,  batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=pin_memory)

    print(f"  {molecule:<20} atoms={dataset.num_atoms:3d}  "
          f"windows: {n_train} train / {n_val} val / {n_eval} eval = {n_total} total")

    return train_loader, val_loader, eval_loader


if __name__ == "__main__":
    # Integration Test and Shape Verification
    loader = prepare_dataloader(molecule='aspirin', batch_size=4)
    batch = next(iter(loader))

    print("\nData Preparation Check:")
    print(f"Input Static Pos Shape: {batch['input_pos'].shape}")    # Expected: [Batch, N, 3]
    print(f"Spectral Target Shape:  {batch['spectral_target'].shape}") # Expected: [Batch, K, N, 6]
    print(f"Atomic Numbers Shape:   {batch['z'].shape}")            # Expected: [Batch, N]
    print(f"Target Max (Normed):    {batch['spectral_target'].max().item():.4f}")
    print("Success: Data is ready for Latent Diffusion training.")
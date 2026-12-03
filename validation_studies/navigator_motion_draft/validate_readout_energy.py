"""Validate coil-streamed motion-binning energy and CUDA temporary storage.

Run from the repository root: python validation_studies/navigator_motion_draft/validate_readout_energy.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.preprocessing.MotionBinner import _readout_kspace_energy


def validate_energy(device):
    for dtype in (torch.complex64, torch.complex128):
        for volume in (False, True):
            shape = (4, 2, 11, 7, 3) if volume else (4, 2, 11, 7)
            values = torch.randn(shape, dtype=dtype, device=device).transpose(2, 3)
            ky = torch.tensor([0, 2, 2, 10, 5])
            nex = torch.tensor([0, 1, 1, 0, 1])
            kz = torch.tensor([0, 2, 2, 1, 0]) if volume else None
            grid = values.abs().square().sum(dim=(0, 2)).cpu()
            expected = grid[nex, ky, kz] if volume else grid[nex, ky]
            actual = _readout_kspace_energy(values, ky, kz, nex).cpu()
            torch.testing.assert_close(actual, expected)
            assert actual.dtype == values.real.dtype
    print(f'PASS: {device}: 2D/3D, both complex precisions, strided storage, repeated chronological indices and host index tensors.')


def validate_cuda_workspace():
    values = torch.randn(8, 1, 128, 128, 32, dtype=torch.complex128, device='cuda')
    ky = torch.arange(128, device='cuda')
    kz = ky % 32
    nex = torch.zeros_like(ky)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = _readout_kspace_energy(values, ky, kz, nex)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    full_magnitude_bytes = values.numel() * values.real.element_size()
    assert peak < full_magnitude_bytes // 2, (peak, full_magnitude_bytes)
    expected = values.abs().square().sum(dim=(0, 2))[nex, ky, kz]
    torch.testing.assert_close(actual, expected)
    print(f'PASS: CUDA energy workspace {peak / 2**20:.2f} MiB; full magnitude bank alone would require {full_magnitude_bytes / 2**20:.2f} MiB.')


if __name__ == '__main__':
    torch.set_num_threads(2)
    validate_energy('cpu')
    if torch.cuda.is_available():
        validate_energy('cuda')
        validate_cuda_workspace()

"""Compare bounded ESPIRiT with full-volume SigPy on CPU and CUDA."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import sigpy as sp
import sigpy.mri as mr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing.CoilSensitivityCalculator import CoilSensitivityCalculator
from src.preprocessing.utils.espirit import _covariance_coefficients, _evaluate_maps, _resize_centered
from src.runtime.runtime_config import load_config
from src.utils.fftnc import fftnc, ifftnc


def validate(device):
    torch.manual_seed(31)
    for shape in ((9, 8), (7, 9), (8, 7, 6), (7, 9, 8)):
        ndim, ncoils, width = len(shape), 3, 3
        kernels = torch.randn(2, ncoils, *((width,) * ndim), dtype=torch.complex64, device=device)
        coefficients = _covariance_coefficients(kernels, width, 2**20)
        images = ifftnc(_resize_centered(kernels, shape), dims=tuple(range(-ndim, 0))).reshape(2, ncoils, -1)
        covariance = torch.einsum('rcv,rdv->vcd', images, images.conj()).reshape(*shape, ncoils, ncoils) * np.prod(shape) / width**ndim
        vectors = torch.ones((*shape, ncoils, 1), dtype=torch.complex64, device=device)
        for _ in range(30):
            product = covariance @ vectors
            vectors = product / torch.linalg.vector_norm(product, dim=-2, keepdim=True)
        vectors = vectors[..., 0]
        vectors *= vectors[..., :1].conj() / vectors[..., :1].abs()
        actual = _evaluate_maps(coefficients, shape, 30, 0., 2**20)
        torch.testing.assert_close(actual.to(torch.complex64), vectors.movedim(-1, 0), atol=3e-4, rtol=3e-4)
        # Complete SVD and map calculation against the installed original implementation.
        coords = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing='ij')
        phantom = torch.exp(-sum(3 * x.square() for x in coords))
        coils = torch.stack([phantom * (1 + .2 * c * coords[0]) * torch.exp(1j * (c * .2 * coords[-1])) for c in range(ncoils)])
        coils += 1e-4 * torch.randn_like(coils)
        kspace = fftnc(coils, dims=tuple(range(-ndim, 0))).to(torch.complex128)
        params = SimpleNamespace(espirit_calibration_width=6, espirit_kernel_width=2, espirit_max_iter=40,
                                 espirit_svd_threshold=.02, espirit_eigenvalue_crop=.8, espirit_workspace_mb=1)
        expected = mr.app.EspiritCalib(kspace.numpy().astype(np.complex64), calib_width=6, kernel_width=2,
                                      thresh=.02, crop=.8, max_iter=40, show_pbar=False).run()
        bank = kspace.unsqueeze(1)
        if ndim == 2:
            bank = bank.unsqueeze(-1)
        calculator = CoilSensitivityCalculator(params, device=device)
        actual = calculator.calculate_espirit(torch.zeros_like(bank), reference_kspace=bank)
        actual = actual[..., 0] if ndim == 2 else actual
        torch.testing.assert_close(actual.cpu().to(torch.complex64), torch.from_numpy(expected), atol=5e-4, rtol=2e-3)
        assert actual.device.type == torch.device(device).type and torch.isfinite(actual).all()
        empty = bank.clone()
        centre = tuple(n // 2 for n in empty.shape[2:])
        empty[(slice(None), 0, *centre)] = 0
        try:
            calculator.calculate_espirit(empty)
        except ValueError as error:
            assert 'fully sampled' in str(error)
        else:
            raise AssertionError('Empty ACS samples accepted')
    print(f'PASS: {device}: 2D/3D odd/even grids, exact full-grid covariance evaluation, SigPy SVD/maps, reference-only calibration and missing ACS rejection.')


def validate_peak():
    device = 'cuda'
    shape, ncoils, width = (64, 56, 48), 32, 3
    kernels = torch.randn(4, ncoils, width, width, width, device=device, dtype=torch.complex64)
    coefficients = _covariance_coefficients(kernels, width, 16 * 2**20)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    maps = _evaluate_maps(coefficients, shape, 8, 0., 16 * 2**20)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    full_covariance = np.prod(shape) * ncoils**2 * 8
    assert torch.isfinite(maps).all() and peak < full_covariance // 3
    print(f'PASS: 32-coil CUDA spatial batches: peak {peak/2**20:.1f} MiB including maps versus {full_covariance/2**20:.1f} MiB for covariance alone on the full grid.')


if __name__ == '__main__':
    torch.set_num_threads(2)
    p = load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT/'config/reconstruction/rigid_3d_mosar.toml', overrides={'coil_sensitivity_config':'espirit'})
    assert p.coil_sensitivity_method == 'espirit' and p.espirit_calibration_width == 24 and p.espirit_kernel_width == 6
    assert not hasattr(p, 'spline_magnitude_smoothing')
    validate('cpu')
    if torch.cuda.is_available():
        validate('cuda')
        validate_peak()
    else:
        print('CUDA validation skipped explicitly: no GPU available.')

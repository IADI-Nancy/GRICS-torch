"""ESPIRiT calibration with bounded, full-resolution covariance evaluation."""
import math

import torch

from src.utils.fftnc import fftnc, ifftnc


def _resize_centered(value, shape):
    result = value.new_zeros((*value.shape[:-len(shape)], *shape))
    source, target = [], []
    for old, new in zip(value.shape[-len(shape):], shape):
        count = min(old, new)
        source.append(slice(old // 2 - count // 2, old // 2 - count // 2 + count))
        target.append(slice(new // 2 - count // 2, new // 2 - count // 2 + count))
    result[(..., *target)] = value[(..., *source)]
    return result


def _covariance_coefficients(kernels, kernel_width, workspace_bytes):
    """Exact Fourier coefficients: covariance bandwidth is at most 2*k-1."""
    ndim, ncoils = kernels.ndim - 2, kernels.shape[1]
    shape = (2 * kernel_width - 1,) * ndim
    nvoxels = math.prod(shape)
    covariance = kernels.new_zeros((nvoxels, ncoils, ncoils))
    batch = max(1, workspace_bytes // max(1, nvoxels * ncoils * kernels.element_size() * 4))
    for start in range(0, kernels.shape[0], batch):
        images = ifftnc(_resize_centered(kernels[start:start + batch], shape), dims=tuple(range(-ndim, 0)))
        images = images.reshape(-1, ncoils, nvoxels)
        covariance.add_(torch.einsum('rcv,rdv->vcd', images, images.conj()))
    covariance = covariance.reshape(*shape, ncoils, ncoils)
    covariance.mul_(nvoxels / kernel_width**ndim)
    return fftnc(covariance, dims=tuple(range(ndim))) / math.sqrt(nvoxels)


def _evaluate_maps(coefficients, shape, max_iter, crop, workspace_bytes, output_dtype=torch.complex128):
    """Evaluate the covariance Fourier polynomial, then solve voxel batches.

    No map interpolation: these are samples of the same covariance function as
    zero-padding the calibration kernels to the full grid before inverse FFT.
    """
    ncoils = coefficients.shape[-1]
    device = coefficients.device
    # Put the shortest output axis last to bound the persistent Fourier contraction.
    order = sorted(range(len(shape)), key=lambda axis: shape[axis], reverse=True)
    shape_ordered = tuple(shape[axis] for axis in order)
    coefficients = coefficients.permute(*order, len(shape), len(shape) + 1).contiguous()
    phases = []
    for size, width in zip(shape_ordered, coefficients.shape[:-2]):
        positions = (torch.arange(size, device=device, dtype=torch.float32) - size // 2) / size
        frequencies = torch.arange(width, device=device, dtype=torch.float32) - width // 2
        phases.append(torch.exp(2j * torch.pi * positions[:, None] * frequencies[None, :]))
    if len(shape) == 3:
        # [Lx, Ly, Nz, coil, coil], rather than [Nx, Ny, Nz, coil, coil].
        required = math.prod(coefficients.shape[:2]) * shape_ordered[2] * ncoils**2 * coefficients.element_size()
        if required > workspace_bytes:
            raise MemoryError(f'ESPIRiT Fourier contraction needs {required / 2**20:.1f} MiB; increase espirit_workspace_mb.')
        coefficients = torch.einsum('lmncd,zn->lmzcd', coefficients, phases[2])
    maps = torch.empty((ncoils, *shape), dtype=output_dtype, device=device)
    ordered_maps = maps.permute(0, *(axis + 1 for axis in order))
    depth = shape_ordered[2] if len(shape) == 3 else 1
    bytes_per_row = depth * ncoils**2 * coefficients.element_size() * 4
    rows = max(1, min(shape_ordered[1], workspace_bytes // bytes_per_row))
    print(f'[ESPIRiT] Full-resolution GPU spatial batches: {rows * depth} voxels maximum.' if device.type == 'cuda'
          else f'[ESPIRiT] Full-resolution CPU spatial batches: {rows * depth} voxels maximum.', flush=True)
    for x in range(shape_ordered[0]):
        plane = torch.einsum('l,lm...->m...', phases[0][x], coefficients)
        for y in range(0, shape_ordered[1], rows):
            covariance = torch.einsum('ym,m...->y...', phases[1][y:y + rows], plane)
            # Match SigPy's all-ones start and power-method iteration count.
            vectors = torch.ones((*covariance.shape[:-1], 1), dtype=covariance.dtype, device=device)
            for _ in range(max_iter):
                product = covariance @ vectors
                eigenvalues = torch.linalg.vector_norm(product, dim=-2, keepdim=True)
                vectors = product / eigenvalues.clamp_min(torch.finfo(product.real.dtype).tiny)
            vectors = vectors[..., 0]
            phase = vectors[..., :1]
            vectors = vectors * (phase.conj() / phase.abs().clamp_min(torch.finfo(phase.real.dtype).tiny))
            vectors *= (eigenvalues[..., 0, 0] > crop).unsqueeze(-1)
            ordered_maps[:, x, y:y + rows] = vectors.movedim(-1, 0).to(output_dtype)
    return maps


def espirit_maps(calibration, shape, params, device):
    """Learn kernels from a cropped ACS tensor, then evaluate full-grid maps."""
    calibration = calibration.to(device=device, dtype=torch.complex64).contiguous()
    if not torch.isfinite(calibration).all() or not torch.any(calibration.abs() > 0):
        raise ValueError('ESPIRiT calibration must contain finite, nonzero data.')
    if torch.any(torch.all(calibration == 0, dim=0)):
        raise ValueError('ESPIRiT calibration contains empty k-space samples; select a fully sampled calibration region.')
    kernel_width = params.espirit_kernel_width
    blocks = calibration
    ndim = calibration.ndim - 1
    for axis in range(ndim):
        blocks = blocks.unfold(axis + 1, kernel_width, 1)
    matrix = blocks.reshape(calibration.shape[0], -1, kernel_width**ndim).permute(1, 0, 2).reshape(-1, calibration.shape[0] * kernel_width**ndim)
    print(f'[ESPIRiT] Calibration SVD {matrix.shape[0]} x {matrix.shape[1]} on {device}; output grid {tuple(shape)}.', flush=True)
    left, singular, vectors = torch.linalg.svd(matrix, full_matrices=False)
    del left
    kernels = vectors[singular > params.espirit_svd_threshold * singular.max()].reshape(-1, calibration.shape[0], *((kernel_width,) * ndim))
    del matrix, blocks, vectors, singular, calibration
    workspace = params.espirit_workspace_mb * 2**20
    coefficients = _covariance_coefficients(kernels, kernel_width, workspace)
    del kernels
    return _evaluate_maps(coefficients, shape, params.espirit_max_iter, params.espirit_eigenvalue_crop, workspace)

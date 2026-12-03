import math

import torch

from src.utils.fftnc import ifftnc
from src.reconstruction.utils.coil_batching import CoilBatchPlanner
from src.preprocessing.utils.spline import spline_fft_solver


class CoilSensitivityCalculator:
    """Calculate coil sensitivity maps from calibration k-space."""

    VALID_METHODS = {"espirit", "odille-spline"}

    def __init__(self, params, *, device=None):
        self.params = params
        self.device = device

    def calculate(self, kspace, reference_kspace=None):
        method = str(self.params.coil_sensitivity_method).strip().lower()
        if method not in self.VALID_METHODS:
            raise ValueError(
                "coil_sensitivity_method must be one of "
                f"{sorted(self.VALID_METHODS)}."
            )

        if method == "espirit":
            return self.calculate_espirit(kspace, reference_kspace=reference_kspace)
        return self.calculate_odille_spline(kspace, reference_kspace=reference_kspace)

    @staticmethod
    def _average_repetitions(kspace):
        if kspace.shape[1] == 1:
            return kspace[:, 0]
        return torch.mean(kspace, dim=1)

    def calculate_espirit(self, kspace, reference_kspace=None):
        from src.preprocessing.utils.espirit import espirit_maps

        source = kspace if reference_kspace is None else reference_kspace
        shape = tuple(kspace.shape[2:])
        ndim = 3 if shape[-1] > 1 else 2
        width = self.params.espirit_calibration_width
        if width > min(shape[:ndim]):
            raise ValueError('espirit_calibration_width exceeds the smallest encoded spatial dimension.')
        slices = tuple(slice(size // 2 - width // 2, size // 2 - width // 2 + width) for size in shape[:ndim])
        # Crop host data before averaging or transfer; no full-bank GPU copy.
        cropped = source[(slice(None), slice(None), *slices)]
        calibration = self._average_repetitions(cropped)
        if ndim == 2:
            calibration = calibration[..., 0]
        device = torch.device(self.device or kspace.device)
        if device.type == 'cuda':
            free, _ = torch.cuda.mem_get_info(device)
            reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            required = kspace.shape[0] * math.prod(shape) * 16 + self.params.espirit_workspace_mb * 2**20
            if required > free + reusable:
                raise MemoryError('ESPIRiT: insufficient CUDA memory for full sensitivity maps and configured workspace.')
        result = espirit_maps(calibration, shape[:ndim], self.params, device)
        return result if ndim == 3 else result.unsqueeze(-1)

    def calculate_odille_spline(self, kspace, reference_kspace=None):
        del reference_kspace
        # Reserve the final maps before choosing temporary FFT workspace.
        smaps = torch.empty_like(kspace[:, 0], dtype=torch.complex128, device=self.device or kspace.device)
        planner = CoilBatchPlanner(smaps, torch.complex128, 'Odille spline')
        reference_abs = torch.zeros_like(smaps[0].real, dtype=torch.float32)
        surface_max = torch.zeros((), device=smaps.device, dtype=torch.float32)
        # First pass establishes global RSS and the common phase threshold.
        for start, end in planner.batches():
            kspace_calib = self._average_repetitions(kspace[start:end].to(smaps.device)).to(torch.complex64)
            coil_images = ifftnc(kspace_calib, dims=(-3, -2, -1))
            surface_abs = torch.abs(coil_images)
            if not torch.isfinite(surface_abs).all():
                raise ValueError("Odille-spline coil images must be finite with positive magnitude; check imaging k-space.")
            reference_abs.add_(torch.sum(surface_abs ** 2, dim=0))
            surface_max = torch.maximum(surface_max, surface_abs.max())
            del kspace_calib, coil_images, surface_abs
        if surface_max <= 0:
            raise ValueError("Odille-spline coil images must be finite with positive magnitude; check imaging k-space.")
        reference_abs.sqrt_()
        threshold = float((0.05 * surface_max).item())
        lambda_magnitude = float(self.params.spline_magnitude_smoothing)
        lambda_phase = float(self.params.spline_phase_smoothing)
        if lambda_magnitude > 0:
            reference_abs = spline_fft_solver(reference_abs.permute(2, 0, 1).to(torch.complex128), lambda_magnitude).abs().permute(1, 2, 0)
        eps = float(self.params.coil_sensitivity_eps)
        reference_denominator = torch.where(reference_abs > 0, reference_abs, torch.full_like(reference_abs, eps))
        del reference_abs
        smaps_max = torch.zeros((), device=smaps.device, dtype=torch.float64)
        # Recompute profiles rather than retaining all coils' images and phases.
        for start, end in planner.batches():
            kspace_calib = self._average_repetitions(kspace[start:end].to(smaps.device)).to(torch.complex64)
            coil_images = ifftnc(kspace_calib, dims=(-3, -2, -1))
            surface_abs = torch.abs(coil_images)
            surface_phase = coil_images / surface_abs.clamp_min(threshold)
            del kspace_calib, coil_images
            if lambda_magnitude > 0:
                surface_abs = spline_fft_solver(surface_abs.permute(0, 3, 1, 2).to(torch.complex128), lambda_magnitude).abs().permute(0, 2, 3, 1)
            if lambda_phase > 0:
                surface_phase = spline_fft_solver(surface_phase.permute(0, 3, 1, 2), lambda_phase).permute(0, 2, 3, 1)
            phase_factor = torch.exp(1j * torch.angle(surface_phase))
            maps = surface_abs * phase_factor / reference_denominator.unsqueeze(0)
            smaps[start:end] = maps
            smaps_max = torch.maximum(smaps_max, maps.abs().max())
            del surface_abs, surface_phase, phase_factor, maps
        if float(smaps_max.item()) <= 0.0:
            raise ValueError("GRICS sensitivity maps have non-positive maximum; cannot normalize.")
        smaps.div_(smaps_max)
        return smaps

import torch

from src.preprocessing.utils.spline import spline_fft_solver
from src.utils.fftnc import ifftnc
from src.reconstruction.utils.coil_batching import CoilBatchPlanner


class CalibrationImageCalculator:
    """Build a mean-one magnitude image independently of coil sensitivity maps.

    Uses repetition-averaged imaging k-space before simulated motion is applied.
    Smoothing acts within each x/y plane, including for 3D volumes.
    """

    def __init__(self, params, *, device=None):
        self.params = params
        self.device = device

    def calculate(self, kspace):
        """Convert [coil, repetition, x, y, z] k-space to a real [x, y, z] image."""
        reference_abs = torch.zeros_like(kspace[0, 0].real, dtype=torch.float32, device=self.device or kspace.device)
        planner = CoilBatchPlanner(reference_abs.unsqueeze(0).expand(kspace.shape[0], *reference_abs.shape), torch.complex128, 'calibration image')
        for start, end in planner.batches():
            kspace_calib = torch.mean(kspace[start:end].to(reference_abs.device), dim=1).to(torch.complex64)
            coil_images = ifftnc(kspace_calib, dims=(-3, -2, -1))
            reference_abs.add_(torch.sum(torch.abs(coil_images) ** 2, dim=0))
            del kspace_calib, coil_images
        reference_abs.sqrt_()
        reference_abs = spline_fft_solver(
            reference_abs.permute(2, 0, 1).to(torch.complex128), self.params.calibration_image_smoothing,
        ).abs().permute(1, 2, 0)
        reference_sum = reference_abs.sum()
        if not torch.isfinite(reference_abs).all() or reference_sum <= 0:
            raise ValueError("Calibration image must be finite with positive sum; check imaging k-space.")
        return reference_abs * (reference_abs.numel() / reference_sum)

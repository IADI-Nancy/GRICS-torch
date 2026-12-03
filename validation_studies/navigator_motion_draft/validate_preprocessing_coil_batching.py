"""Compare grouped preprocessing against full-coil formulas on CPU and CUDA."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.preprocessing.CoilSensitivityCalculator import CoilSensitivityCalculator
from src.preprocessing.CalibrationImageCalculator import CalibrationImageCalculator
from src.preprocessing.DataPreparer import DataPreparer
from src.preprocessing.InputDataLoader import InputDataLoader
from src.reconstruction.utils.coil_batching import CoilBatchPlanner
from src.preprocessing.utils.spline import spline_fft_solver
from src.utils.fftnc import ifftnc


def reference_maps(kspace, magnitude, phase):
    images = ifftnc(kspace.mean(1).to(torch.complex64), dims=(-3, -2, -1))
    surface = images.abs()
    reference = surface.square().sum(0).sqrt()
    phases = images / surface.clamp_min(.05 * surface.max())
    if magnitude:
        surface = spline_fft_solver(surface.permute(0, 3, 1, 2).to(torch.complex128), magnitude).abs().permute(0, 2, 3, 1)
        reference = spline_fft_solver(reference.permute(2, 0, 1).to(torch.complex128), magnitude).abs().permute(1, 2, 0)
    if phase:
        phases = spline_fft_solver(phases.permute(0, 3, 1, 2), phase).permute(0, 2, 3, 1)
    denominator = torch.where(reference > 0, reference, torch.full_like(reference, 1e-8))
    maps = surface * torch.exp(1j * torch.angle(phases)) / denominator
    return (maps / maps.abs().max()).to(torch.complex128)


def validate(device, host=False):
    for nz in (1, 4):
        for repetitions in (1, 2):
            for magnitude, phase in ((0., 0.), (1000., 0.), (0., 1000.), (1000., 1000.)):
                kspace = torch.randn(5, repetitions, 12, 10, nz, device='cpu' if host else device, dtype=torch.complex128)
                params = SimpleNamespace(spline_magnitude_smoothing=magnitude, spline_phase_smoothing=phase, coil_sensitivity_eps=1e-8,
                                         calibration_image_smoothing=1000., data_dimension='2D' if nz == 1 else '3D')
                reference_kspace = kspace.to(device)
                expected = reference_maps(reference_kspace, magnitude, phase)
                unit = kspace[0, 0].numel() * 16 * CoilBatchPlanner.workspace_factor
                with patch.object(CoilBatchPlanner, '_memory_budget', return_value=2 * unit):
                    actual = CoilSensitivityCalculator(params, device=device).calculate_odille_spline(kspace)
                    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
                    actual_calibration = CalibrationImageCalculator(params, device=device).calculate(kspace)
                    data = SimpleNamespace(kspace=kspace, smaps=actual, params=params, runtime=SimpleNamespace(t_device=device))
                    DataPreparer._compute_ifft_image_from_input_kspace(data)
                reference = ifftnc(reference_kspace.mean(1).to(torch.complex64), dims=(-3, -2, -1)).abs().square().sum(0).sqrt()
                reference = spline_fft_solver(reference.permute(2, 0, 1).to(torch.complex128), 1000.).abs().permute(1, 2, 0)
                reference *= reference.numel() / reference.sum()
                torch.testing.assert_close(actual_calibration, reference, atol=1e-6, rtol=1e-6)
                combined = (ifftnc(reference_kspace.mean(1), dims=(-3, -2, -1)) * actual.conj()).sum(0)
                if nz == 1:
                    combined = combined.squeeze(-1)
                torch.testing.assert_close(data.input_ifft_image, combined, atol=1e-12, rtol=1e-12)
    print(f'PASS: {device}, host sources={host}: 16 cases; Odille maps, calibration image, and coil combination match full-coil formulas.')


def validate_host_loader():
    source = torch.randn(8, 1, 64, 48, 8, dtype=torch.complex128)
    arrays = dict(kspace=source.numpy(), reference_kspace=source.clone().numpy(),
                  motion_data=torch.ones(4, 1).numpy(), idx_ky=torch.arange(4).numpy(),
                  idx_kz=torch.zeros(4, dtype=torch.int64).numpy(), idx_nex=torch.zeros(4, dtype=torch.int64).numpy())
    loader = InputDataLoader.__new__(InputDataLoader)
    loader.params = SimpleNamespace(data_dimension='3D', kspace_sampling_type='from-data')
    loader.t_device = torch.device('cuda')
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with patch.object(InputDataLoader, '_prepare_3d_sampling_and_motion_inputs'):
        loader._initialize_realworld_data(arrays)
    assert loader.kspace.device.type == loader.reference_kspace.device.type == 'cpu'
    assert loader._input_motion_data.device.type == 'cuda'
    assert torch.cuda.max_memory_allocated() - baseline < source.numel() * source.element_size() // 4
    torch.testing.assert_close(loader.kspace, source)
    print('PASS: real-data loader keeps both source banks on CPU while sampling/physiology stay on GPU; no GPU source-bank allocation.')


def validate_normalization():
    for mode in ('max', 'rms'):
        source = torch.randn(3, 2, 9, 7, 4, dtype=torch.complex128)
        reference = source[:, :, ::2].clone()
        original, original_reference = source.clone(), reference.clone()
        params = SimpleNamespace(normalize_kspace=True, kspace_norm_mode=mode, kspace_norm_eps=1e-8)
        data = SimpleNamespace(params=params, kspace=source, reference_kspace=reference)
        scale = source.abs().max() if mode == 'max' else torch.linalg.vector_norm(source) / source.numel()**.5
        DataPreparer._normalize_kspace_if_enabled(data)
        torch.testing.assert_close(data.kspace, original / scale)
        torch.testing.assert_close(data.reference_kspace, original_reference / scale)
        torch.testing.assert_close(source, original, rtol=0, atol=0)
        torch.testing.assert_close(reference, original_reference, rtol=0, atol=0)
        assert data.kspace.device.type == data.reference_kspace.device.type == 'cpu'
    print('PASS: host normalization preserves loader sources and matches max/RMS formulas.')


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(17)
    validate_normalization()
    validate('cpu')
    if torch.cuda.is_available():
        validate_host_loader()
        validate('cuda')
        validate('cuda', host=True)
    else:
        print('CUDA validation skipped: no GPU available.')

"""Validate stacked contrast equations, shared state mappings, and common motion.

Run from the repository root: python validation_studies/navigator_motion_draft/validate_joint_contrasts.py
"""
import gc
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.reconstruction.JointReconstructor import JointReconstructor
from src.reconstruction.MultiContrastJointReconstructor import JointContrastJacobian, MultiContrastJointReconstructor, PreparedContrast
from src.reconstruction.MotionPerturbationSimulator import MotionPerturbationSimulator
from src.reconstruction.joint_reconstructor_utils.motion_preconditioners import PseudoGaussSeidelMotionPreconditioner
from src.runtime.runtime_config import load_config

spec = importlib.util.spec_from_file_location('coil_fixture', Path(__file__).with_name('validate_coil_batching.py'))
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def validate_dense_system(device):
    live, peak = [0], [0]
    class MatrixJacobian:
        def __init__(self, matrix):
            self.matrix = matrix
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        def __del__(self):
            live[0] -= 1
        def adjoint(self, value):
            return self.matrix.mH @ value.to(device)
        def normal(self, value):
            return self.matrix.mH @ (self.matrix @ value.to(torch.complex128))
    matrices = [torch.randn(11, 6, dtype=torch.complex128, device=device) for _ in range(2)]
    weights = (.5, 2.)
    residuals = [torch.randn(11, dtype=torch.complex128) for _ in range(2)]
    operator = JointContrastJacobian([lambda matrix=matrix: MatrixJacobian(matrix) for matrix in matrices], weights, device)
    normal = sum(weight * matrix.mH @ matrix for matrix, weight in zip(matrices, weights))
    rhs = sum(weight * matrix.mH @ residual.to(device) for matrix, weight, residual in zip(matrices, weights, residuals))
    delta = torch.randn(6, dtype=torch.complex128, device=device)
    torch.testing.assert_close(operator.normal(delta), normal @ delta, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(operator.adjoint(residuals), rhs, atol=1e-12, rtol=1e-12)
    params = load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT / 'config/reconstruction/rigid_2d.toml',
                         overrides=dict(regularization_scaling='direct', use_calibration_weighted_image=False, rigid_motion_damping='identity',
                                        lambda_m=.3, tol_motion=1e-11, max_iter_motion=64, cg_stop_on_stagnation=False,
                                        verbose=False, N_motion_states=2, runtime_device='cpu'))
    params.cg_use_reg_scale_proxy = False
    maps = torch.ones(1, 4, 4, 1, dtype=torch.complex128, device=device)
    worker = JointReconstructor(torch.zeros(1, 1, 4, 4, 1, dtype=torch.complex128), maps,
                                [[torch.arange(8, device=device), torch.arange(8, 16, device=device)]], torch.tensor([[-1.], [1.]], device=device), params)
    data = {'MotionModel': torch.zeros(3, 2, device=device), 'J': operator}
    actual = worker._solve_motion(data, residuals).flatten()
    expected = torch.linalg.solve(normal.real + .3 * torch.eye(6, device=device), rhs.real)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    gc.collect()
    assert peak[0] == 1 and live[0] == 0
    print(f'PASS: {device}: weighted normal/RHS and motion CG match the dense joint system; regularization counted once; one live Jacobian.')


def validate_preconditioner():
    maps, image, alpha, motion, samples = fixture.inputs(4, torch.complex128, 'gather', 'non-rigid', 'cpu')
    def factory(scale):
        return MotionPerturbationSimulator(maps, image.numel(), samples, 2, image * scale, motion, gradient_boundary='zero')
    weights = (.5, 2.)
    local = sum(weight * PseudoGaussSeidelMotionPreconditioner.local_normal_from_motion_simulator(factory(scale), image_scale=1.)
                for weight, scale in zip(weights, (1., .6)))
    expected = PseudoGaussSeidelMotionPreconditioner(local, lambda_scaled=.2, voxel_spacing=(1., 1., 1.))
    actual = JointContrastJacobian([lambda: factory(1.), lambda: factory(.6)], weights, 'cpu').build_preconditioner(lambda_scaled=.2, voxel_spacing=(1., 1., 1.), image_scale=1.)
    torch.testing.assert_close(torch.from_numpy(actual.diagonals), torch.from_numpy(expected.diagonals), atol=1e-5, rtol=1e-6)
    print('PASS: preconditioner factors the sum of weighted contrast blocks with one regularization stencil.')


def validate_coordinator(device, model, folder):
    params = load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT / f'config/reconstruction/{"rigid" if model == "rigid" else "nonrigid"}_3d.toml',
                         overrides=dict(regularization_scaling='direct', use_calibration_weighted_image=False, N_motion_states=2,
                                        ResolutionLevels=[.5, 1.], GN_iterations_per_level=[2, 2], max_iter_recon=3, max_iter_motion=2,
                                        lambda_m=.1, save_debug_plots=False, save_reconstruction_logs=False, print_to_console=False, verbose=False,
                                        warp_backend='gather',
                                        runtime_device='cpu', cache_root=str(folder / 'cache'), **({'motion_preconditioner': True} if model == 'non-rigid' else {})))
    params.Nex = 1
    params.cg_use_reg_scale_proxy = False
    params.logs_folder = params.reconstruction_folder = str(folder)
    maps = torch.ones(2, 8, 6, 4, dtype=torch.complex128)
    contrasts = []
    for index in range(2):
        ky = torch.tensor([0, 1]) if index == 0 else torch.tensor([3, 4])
        kz = torch.tensor([0, 1]) if index == 0 else torch.tensor([2, 2])
        bank = torch.zeros(2, 1, 8, 6, 4, dtype=torch.complex128)
        for y, z in zip(ky, kz):
            bank[:, 0, :, y, z] = torch.randn(2, 8, dtype=torch.complex128)
        contrasts.append(PreparedContrast(f'contrast{index}', bank, maps, torch.tensor([[-1.], [-.8]]) if index == 0 else torch.tensor([[.8], [1.]]),
                                          ky, kz, torch.zeros(2, dtype=torch.long), params, float(index + 1), None, None, {}))
    bank_before = contrasts[1].kspace.clone()
    joint = MultiContrastJointReconstructor(contrasts, contrast_weights=(1., 1.), device=device)
    torch.testing.assert_close(contrasts[1].kspace, bank_before * 2)
    level = joint._prepare_level(0, .5, None)
    assert level[0]['MotionModel'] is level[1]['MotionModel']
    torch.testing.assert_close(level[0]['MotionStateIndices'], level[1]['MotionStateIndices'])
    torch.testing.assert_close(level[0]['MotionSignal'], level[1]['MotionSignal'])
    # The first contrast has no samples in this crop; joint state retention is still valid.
    assert not any(indices.numel() for indices in level[0]['SamplingIndices'][0])
    assert any(indices.numel() for indices in level[1]['SamplingIndices'][0])
    del level
    if model == 'non-rigid':
        for worker in joint.reconstructors:
            worker.motion_states_per_level[1] = 1
        merged = joint._prepare_level(1, 1., None)
        assert len(merged[0]['MotionSignal']) == len(merged[1]['MotionSignal']) == 1
        for current, worker in zip(merged, joint.reconstructors):
            assert sum(indices.numel() for indices in current['SamplingIndices'][0]) == sum(indices.numel() for indices in worker.Data_full['SamplingIndices'][0])
            worker.motion_states_per_level[1] = 2
        del merged
    images, motion = joint.run()
    assert images.shape == (2, 8, 6, 4) and torch.isfinite(images).all() and torch.isfinite(motion).all()
    images_zero, motion_zero = joint.run(motion_correction=False)
    assert not torch.count_nonzero(motion_zero) and torch.isfinite(images_zero).all()
    assert all(torch.isfinite(torch.tensor(entry['relative_residual'])) for entry in joint.history)
    print(f'PASS: {device}, {model}: common intensity/state mapping, absent contrast/state at coarse resolution, stacked images, shared motion, preconditioner, and zero-motion mode.')


def validate_image_identity_and_rollback(device, folder):
    from src.utils.fftnc import fftnc

    params = load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT / 'config/reconstruction/nonrigid_3d.toml',
                         overrides=dict(regularization_scaling='direct', use_calibration_weighted_image=False, N_motion_states=2,
                                        ResolutionLevels=[1.], GN_iterations_per_level=[2], max_iter_recon=20, tol_recon=1e-10,
                                        lambda_r=0., motion_preconditioner=False, save_debug_plots=False, save_reconstruction_logs=False,
                                        print_to_console=False, verbose=False, warp_backend='gather', runtime_device='cpu', cache_root=str(folder / 'cache')))
    params.Nex = 1
    params.cg_use_reg_scale_proxy = False
    params.logs_folder = params.reconstruction_folder = str(folder)
    maps = torch.ones(2, 8, 6, 4, dtype=torch.complex128)
    truth = [torch.randn(8, 6, 4, dtype=torch.complex128)]
    truth.append(-.6 * truth[0] * torch.exp(torch.tensor(.15j)))
    ky, kz = torch.meshgrid(torch.arange(6), torch.arange(4), indexing='ij')
    ky, kz = ky.flatten(), kz.flatten()
    signal = torch.linspace(-1., 1., len(ky))[:, None]
    contrasts = [PreparedContrast(f'contrast{index}', fftnc(image[None, None] * maps[:, None], dims=(-3, -2, -1)) / scale,
                                  maps, signal, ky, kz, torch.zeros_like(ky), params, scale, None, None, {})
                 for index, (image, scale) in enumerate(zip(truth, (2., 5.)))]
    joint = MultiContrastJointReconstructor(contrasts, contrast_weights=(.5, 2.), device=device)
    images, motion = joint.run(motion_correction=False)
    torch.testing.assert_close(images, torch.stack(truth).to(device), atol=1e-8, rtol=1e-8)
    assert not torch.count_nonzero(motion)
    with patch.object(joint.reconstructors[0], '_solve_image', side_effect=[torch.zeros_like(images[0]), torch.ones_like(images[0]) * 1e6]), patch.object(joint.reconstructors[1], '_solve_image', side_effect=[torch.zeros_like(images[1]), torch.ones_like(images[1]) * 1e6]), patch.object(joint.reconstructors[0], '_solve_motion', return_value=torch.ones(3, 8, 6, 4, 1, device=device) * .1):
        rolled_images, rolled_motion = joint.run()
    assert not torch.count_nonzero(rolled_images) and not torch.count_nonzero(rolled_motion)
    assert joint.history[-1]['relative_residual'] > joint.history[0]['relative_residual']
    print(f'PASS: {device}: exact separate-image recovery with different normalization divisors and complex phases; joint rollback restores both images and shared motion together.')


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(71)
    validate_preconditioner()
    with TemporaryDirectory(prefix='joint-contrast-validation-') as directory:
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            validate_dense_system(device)
            validate_image_identity_and_rollback(device, Path(directory))
            for model in ('rigid', 'non-rigid'):
                validate_coordinator(device, model, Path(directory))

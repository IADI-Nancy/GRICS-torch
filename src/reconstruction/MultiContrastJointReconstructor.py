"""Alternating contrast images and one motion model on a shared state partition."""
from dataclasses import dataclass
from functools import partial
import math
from types import SimpleNamespace

import torch

from src.preprocessing.MotionBinner import MotionBinner, _readout_kspace_energy
from src.preprocessing.MotionSamplingPreparer import MotionSamplingPreparer
from src.preprocessing.utils.sampling import flatten_index_list
from src.reconstruction.JointReconstructor import JointReconstructor, _GaussNewtonIterationResult
from src.reconstruction.utils.calibration_prior import fourier_crop_calibration_image
from src.reconstruction.utils.configuration import _parse_gn_iterations_per_level, image_regularization_weight_for_level
from src.reconstruction.utils.initialization import initialize_zero_image_and_motion
from src.reconstruction.utils.logging import JointReconstructionLogger
from src.reconstruction.utils.motion_preconditioners import PseudoGaussSeidelMotionPreconditioner
from src.reconstruction.utils.operators import build_motion_operator, build_encoding_operator, build_motion_perturbation_simulator
from src.reconstruction.utils.resampling.downsample import downsample_kspace, downsample_sampling_indices, reduce_motion_states
from src.reconstruction.utils.resampling.resize import resize_img_xy
from src.reconstruction.utils.resampling.upsample import upsample_data
from src.reconstruction.utils.state import extract_image_and_motion_for_next_level
from src.reconstruction.utils.timing import Timer


def _cpu_values(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_values(item) for item in value]
    return value


@dataclass
class PreparedContrast:
    """Own CPU acquisition storage after the preparation object's GPU buffers are released."""
    name: str
    kspace: torch.Tensor
    smaps: torch.Tensor
    motion_data: torch.Tensor
    ky_idx: torch.Tensor
    kz_idx: torch.Tensor
    nex_idx: torch.Tensor
    params: object
    kspace_scale: float
    calibration_image: torch.Tensor | None
    voxel_spacing_mm: tuple | None
    motion_plot_context: dict

    @classmethod
    def from_prepared_data(cls, data, *, name, coil_maps):
        if not data._contrast_data_prepared:
            raise ValueError('Prepare each contrast before capturing joint inputs.')
        return cls(name, data.kspace.detach().to('cpu', copy=True), coil_maps,
                   data._motion_curve_for_binning.detach().cpu(),
                   flatten_index_list(data.ky_idx).cpu(), flatten_index_list(data.kz_idx).cpu(), flatten_index_list(data.nex_idx).cpu(),
                   data.params, data.kspace_scale, _cpu_values(data.grics_reference_image),
                   data.reconstruction_voxel_spacing(), _cpu_values(data.motion_plot_context or {'y_limits': data._motion_plot_y_limits}))

    def readout_energy(self):
        """Use the shared coil-streamed chronological energy reduction."""
        return _readout_kspace_energy(self.kspace, self.ky_idx, self.kz_idx, self.nex_idx)


class JointContrastJacobian:
    """A stacked Jacobian whose normal and adjoint sum weighted contrast terms.

    Factories construct one Jacobian at a time: warped-gradient caches are never
    retained for all contrasts simultaneously. Residual collections stay on CPU.
    """

    def __init__(self, factories, weights, device):
        if not factories or len(factories) != len(weights) or any(not math.isfinite(value) or value <= 0 for value in weights):
            raise ValueError('Provide one finite positive weight per contrast Jacobian.')
        self.factories = factories
        self.weights = tuple(weights)
        self.device = torch.device(device)

    def adjoint(self, residuals):
        if len(residuals) != len(self.factories):
            raise ValueError('Provide one residual per contrast.')
        output = None
        for factory, weight, residual in zip(self.factories, self.weights, residuals):
            jacobian = factory()
            term = jacobian.adjoint(residual) * weight
            output = term if output is None else output.add_(term)
            del jacobian, term
        return output

    def normal(self, delta):
        output = None
        for factory, weight in zip(self.factories, self.weights):
            jacobian = factory()
            term = jacobian.normal(delta) * weight
            output = term if output is None else output.add_(term)
            del jacobian, term
        return output

    def build_preconditioner(self, *, lambda_scaled, voxel_spacing, image_scale):
        local = None
        for factory, weight in zip(self.factories, self.weights):
            jacobian = factory()
            term = PseudoGaussSeidelMotionPreconditioner.local_normal_from_motion_simulator(jacobian, image_scale=image_scale)
            term.mul_(weight)
            local = term if local is None else local.add_(term)
            del jacobian, term
        # Add the regularization stencil and factor only after summing data blocks.
        return PseudoGaussSeidelMotionPreconditioner(local, lambda_scaled=lambda_scaled, voxel_spacing=voxel_spacing)


@dataclass
class _ContrastImageResult:
    """Keep one contrast's image solve and residual measurements together."""
    image: torch.Tensor
    residual: torch.Tensor
    elapsed: float
    residual_norm: float


class MultiContrastJointReconstructor:
    """Own a contrast image bank and shared motion; reuse single-image CG machinery."""

    def __init__(self, contrasts, *, contrast_weights, device):
        self._validate_contrasts(contrasts, contrast_weights)
        self.contrasts = contrasts
        self.weights = tuple(float(weight) for weight in contrast_weights)
        self.device = torch.device(device)
        self.params = contrasts[0].params
        self.images = None
        self.motion = None
        self.history = []

        scale = self._normalize_contrast_scales()
        signals = [contrast.motion_data for contrast in contrasts]
        if self.params.motion_binning_mode == 'kspace_energy':
            energy = [contrast.readout_energy() * weight for contrast, weight in zip(contrasts, self.weights)]
        else:
            energy = [torch.ones(len(signal), dtype=signal.dtype) for signal in signals]
        self.readout_labels, self.motion_signal = MotionBinner.assign_joint_states(signals, energy, self.params)
        self._build_contrast_reconstructors(scale)
        print(f'[joint contrasts] {len(contrasts)} images, one {self.params.reconstruction_motion_type} motion model; common state partition and acquisition intensity divisor {scale:g}; weights={self.weights}.', flush=True)
        print('[joint contrasts] K-space/residual banks stay on CPU; image CG and streamed contrast Jacobians use the selected compute device. Jacobian gradient caches are rebuilt per contrast normal product.', flush=True)

    # ___________________________________
    # Reconstruction
    # ___________________________________

    @torch.no_grad()
    def run(self, *, motion_correction=True):
        """Alternate per-contrast image solves and one shared motion solve at each resolution."""
        if type(motion_correction) is not bool:
            raise ValueError('motion_correction must be a boolean.')
        self.history = []
        self.images = self.motion = None
        iterations = _parse_gn_iterations_per_level(self.params, self.params.ResolutionLevels)
        loggers = [JointReconstructionLogger(worker.params, iterations, worker.motion_plot_context) for worker in self.reconstructors]
        for logger in loggers:
            logger.start_run()
            logger.append(f'Joint contrast reconstruction: {[contrast.name for contrast in self.contrasts]}; weights={self.weights}; one shared motion update per GN cycle.')
            if not motion_correction:
                logger.append('Motion correction disabled: all contrasts use zero motion.')
        if not motion_correction:
            print('[joint contrasts] Motion correction disabled: all images use zero motion.', flush=True)
        previous = None
        final_images = final_motion = None
        for level, resolution in enumerate(self.params.ResolutionLevels):
            with Timer() as preparation:
                for logger in loggers:
                    logger.start_level(level, resolution)
                data = self._prepare_level(level, resolution, previous)
            for worker, current, logger in zip(self.reconstructors, data, loggers):
                logger.level_prepared(current, image_regularization_weight_for_level(worker.params, level))
                logger.append(f'Joint level initialization: {preparation.elapsed:.6f} s; {len(current["MotionSignal"])} shared states.')
            measured_norms = [float(torch.linalg.vector_norm(current['KspaceData']).item()) for current in data]
            measured_joint_norm = sum(weight * value ** 2 for weight, value in zip(self.weights, measured_norms)) ** .5
            best_residual = float('inf')
            best_images = best_motion = None
            for iteration in range(iterations[level]):
                final_iteration = level == len(iterations) - 1 and iteration == iterations[level] - 1
                update_motion = motion_correction and (not final_iteration or self.params.update_motion_on_final_iteration)
                for logger in loggers:
                    logger.start_iteration(iteration, iterations[level])
                # All image solves use the same fixed motion for this iteration.
                motion_before = data[0]['MotionModel']
                warp = build_motion_operator(data[0], self.params)
                image_results = self._solve_contrast_images(data, warp, level, iteration)
                residuals = [result.residual for result in image_results]
                residual_norms = [result.residual_norm for result in image_results]
                joint_residual = sum(weight * value ** 2 for weight, value in zip(self.weights, residual_norms)) ** .5 / max(measured_joint_norm, 1e-30)
                self.history.append(dict(level=level, iteration=iteration, relative_residual=joint_residual, contrast_residuals=[norm / max(value, 1e-30) for norm, value in zip(residual_norms, measured_norms)]))
                # Restore the preceding accepted image/motion pair if the fit worsens.
                if self.params.gn_early_stopping and iteration and joint_residual > best_residual:
                    for current, image, logger in zip(data, best_images, loggers):
                        current['ReconstructedImage'], current['MotionModel'] = image, best_motion
                        current.pop('MotionOperator')
                        logger.iteration_stopped_early()
                    del residuals, warp, image_results
                    break
                motion_update = motion_elapsed = None
                if update_motion:
                    motion_update, motion_elapsed = self._solve_shared_motion(data, residuals, level, iteration)
                    motion = (motion_before + motion_update.real).detach()
                else:
                    motion = motion_before
                best_residual = joint_residual
                # Save the images with the motion that produced their residuals.
                best_images = [result.image.clone() for result in image_results]
                best_motion = motion_before.clone()
                for worker, current, logger, image_result, measured_norm in zip(self.reconstructors, data, loggers, image_results, measured_norms):
                    current['MotionModel'] = motion
                    current.pop('MotionOperator')
                    result = _GaussNewtonIterationResult(image_result.image, motion, image_result.residual, motion_before, motion_update, image_result.elapsed, motion_elapsed)
                    relative_residual = image_result.residual_norm / max(measured_norm, 1e-30)
                    logger.record_residual(relative_residual)
                    logger.append(f'Joint weighted data residual: {joint_residual:.6e}; one common motion solve.')
                    logger.iteration_finished(result, relative_residual, worker.last_image_cg_info, self.reconstructors[0].last_motion_cg_info)
                del result, image_result, residuals, warp, image_results
            shared_state = extract_image_and_motion_for_next_level(data[0])
            previous = [{**shared_state, 'ReconstructedImage': current['ReconstructedImage']} for current in data]
            final_images, final_motion = best_images, best_motion
            if self.params.update_motion_on_final_iteration:
                final_images = [current['ReconstructedImage'] for current in data]
                final_motion = data[0]['MotionModel']
            for current, logger in zip(data, loggers):
                logger.level_finished(current)
            del data, current
        if final_images is None:
            raise RuntimeError('Joint contrast reconstruction produced no estimates.')
        if self.params.reconstruction_motion_type == 'rigid':
            full_motion = previous[0]['RigidMotionModelFull'].clone().to(final_motion.dtype)
            full_motion[:, previous[0]['MotionStateIndices']] = final_motion
            final_motion = full_motion
        self.images = torch.stack([image * contrast.kspace_scale for image, contrast in zip(final_images, self.contrasts)])
        self.motion = final_motion
        for image, logger in zip(self.images, loggers):
            logger.finish_reconstruction(image, final_motion)
            logger.run_finished()
        return self.images, self.motion

    # ___________________________________
    # Image and shared motion solves
    # ___________________________________

    def _solve_contrast_images(self, data, warp, level, iteration):
        """Solve each image at fixed shared motion and keep residuals on CPU."""
        results = []
        for weight, worker, current, contrast in zip(self.weights, self.reconstructors, data, self.contrasts):
            current['MotionOperator'] = warp
            current['E'] = build_encoding_operator(current, worker.params)
            print(f'[joint image CG] Contrast {contrast.name}, resolution {level + 1}, GN {iteration + 1}.', flush=True)
            regularization_weight = image_regularization_weight_for_level(worker.params, level) / weight
            with Timer() as timer:
                image = worker._solve_image(current, regularization_weight=regularization_weight)
            current['ReconstructedImage'] = image
            residual = current['E'].residual(image.flatten(), current['KspaceData'], output_device='cpu')
            residual_norm = float(torch.linalg.vector_norm(residual).item())
            results.append(_ContrastImageResult(image, residual, timer.elapsed, residual_norm))
            del current['E']
        return results

    def _solve_shared_motion(self, data, residuals, level, iteration):
        """Combine weighted contrast Jacobians into one motion update."""
        factories = [partial(build_motion_perturbation_simulator, current, worker.params)
                     for current, worker in zip(data, self.reconstructors)]
        jacobian = JointContrastJacobian(factories, self.weights, self.device)
        print(f'[joint motion CG] {len(data)} contrast residuals, resolution {level + 1}, GN {iteration + 1}; regularization applied once.', flush=True)
        motion_data = {**data[0], 'J': jacobian}
        with Timer() as timer:
            motion_update = self.reconstructors[0]._solve_motion(motion_data, residuals)
        return motion_update, timer.elapsed

    # ___________________________________
    # Contrast preparation
    # ___________________________________

    @staticmethod
    def _validate_contrasts(contrasts, contrast_weights):
        """Check storage ownership and the settings shared by all contrasts."""
        if len(contrasts) < 2 or len(contrasts) != len(contrast_weights):
            raise ValueError('Joint reconstruction requires at least two contrasts and matching weights.')
        if any(not math.isfinite(weight) or weight <= 0 for weight in contrast_weights):
            raise ValueError('Contrast weights must be finite and positive.')
        for contrast in contrasts:
            tensors = (contrast.kspace, contrast.motion_data, contrast.ky_idx, contrast.kz_idx, contrast.nex_idx)
            if any(value.device.type != 'cpu' for value in tensors):
                raise ValueError('PreparedContrast acquisition banks, signals, and chronological indices must be CPU-owned.')
            if contrast.motion_data.ndim != 2 or any(values.numel() != len(contrast.motion_data) for values in (contrast.ky_idx, contrast.kz_idx, contrast.nex_idx)):
                raise ValueError('Contrast signals and chronological indices must have matching readout counts.')
        shared_settings = ('reconstruction_motion_type', 'N_motion_states', 'ResolutionLevels', 'GN_iterations_per_level',
                'lambda_m', 'regularization_scaling', 'warp_backend', 'compute_precision', 'motion_binning_mode',
                'motion_quantization_bins', 'motion_step_real', 'motion_gradient_boundary', 'max_iter_motion',
                'tol_motion', 'motion_preconditioner', 'update_motion_on_final_iteration', 'gn_early_stopping',
                'rigid_interpolation', 'rigid_motion_damping', 'jacobian_rotation_factor', 'warm_start_rescale',
                '_motion_states_per_level', 'Nex', 'cg_stop_on_stagnation', 'cg_true_residual_interval',
                'cg_stagnation_consecutive_steps', 'cg_stagnation_countdown_steps', 'cg_use_reg_scale_proxy', 'cg_reg_scale_num_probes')
        for contrast in contrasts[1:]:
            if contrast.kspace.shape != contrasts[0].kspace.shape or contrast.voxel_spacing_mm != contrasts[0].voxel_spacing_mm:
                raise ValueError('Joint contrast grids, receiver counts, repetitions, and voxel spacing must match.')
            if any(getattr(contrast.params, key, None) != getattr(contrasts[0].params, key, None) for key in shared_settings):
                raise ValueError('Joint contrasts require the same motion, resolution, and solver settings.')
            if contrast.smaps is not contrasts[0].smaps and not torch.equal(contrast.smaps, contrasts[0].smaps):
                raise ValueError('Joint contrasts must use identical complex coil sensitivity maps.')

    def _normalize_contrast_scales(self):
        """Use one intensity divisor without changing relative contrast amplitudes."""
        scale = self.contrasts[0].kspace_scale
        if any(not math.isfinite(contrast.kspace_scale) or contrast.kspace_scale <= 0 for contrast in self.contrasts):
            raise ValueError('Acquisition normalization divisors must be finite and positive.')
        for contrast in self.contrasts:
            contrast.kspace.mul_(contrast.kspace_scale / scale)
            contrast.kspace_scale = scale
        return scale

    def _build_contrast_reconstructors(self, scale):
        """Create per-contrast image solvers on the common motion-state partition."""
        maps = self.contrasts[0].smaps.to(self.device)
        self.reconstructors = []
        for contrast, label in zip(self.contrasts, self.readout_labels):
            mask = torch.ones_like(label, dtype=torch.bool)
            ky, kz = MotionSamplingPreparer._group_by_labels(contrast.ky_idx, contrast.kz_idx, contrast.nex_idx, label,
                                                            mask, self.params.Nex, self.params.N_motion_states)
            sampling = MotionSamplingPreparer.build_sampling_per_nex_per_motion(ky, 'cpu', maps.shape[1], maps.shape[2], Nz=maps.shape[3], binned_kz_indices=kz)
            context = {**contrast.motion_plot_context, 'motion_curve': contrast.motion_data, 'labels': label,
                       'ky_idx': contrast.ky_idx, 'kz_idx': contrast.kz_idx, 'nex_idx': contrast.nex_idx,
                       'resolution_levels': contrast.params.ResolutionLevels, 'data_type': contrast.params.data_type,
                       'alpha_visual_scale': None}
            if contrast.params.save_debug_plots:
                from src.utils.plotting import save_clustered_motion_plots

                save_clustered_motion_plots(motion_curve=contrast.motion_data, labels=label, ky_idx=contrast.ky_idx,
                                            kz_idx=contrast.kz_idx, nex_idx=contrast.nex_idx, nbins=self.params.N_motion_states,
                                            output_folder=contrast.params.initial_data_folder, resolution_levels=self.params.ResolutionLevels,
                                            data_type=contrast.params.data_type, y_limits=context.get('y_limits'))
            worker = JointReconstructor(contrast.kspace, maps, sampling, self.motion_signal.to(self.device), contrast.params,
                                        kspace_scale=scale, motion_plot_context=context, calibration_image_prior=contrast.calibration_image,
                                        voxel_spacing_mm=contrast.voxel_spacing_mm)
            self.reconstructors.append(worker)

    # ___________________________________
    # Resolution preparation
    # ___________________________________

    def _prepare_level(self, level, resolution, previous):
        """Crop all contrasts, select shared states, and initialize each image on the new grid."""
        reconstructors = self.reconstructors
        full_data = reconstructors[0].Data_full
        nx, ny = int(round(full_data['Nx'] * resolution)), int(round(full_data['Ny'] * resolution))
        nz = max(2, int(round(full_data['Nz'] * resolution))) if full_data['Nz'] > 1 else 1
        shape = (nx, ny, nz) if nz > 1 else (nx, ny)
        full_shape = (full_data['Nx'], full_data['Ny'], full_data['Nz']) if full_data['Nz'] > 1 else (full_data['Nx'], full_data['Ny'])
        coil_maps = full_data['SensitivityMaps'] if shape == full_shape else resize_img_xy(full_data['SensitivityMaps'], shape)
        contrast_kspaces = [downsample_kspace(worker.Data_full, nx, ny, nz) for worker in reconstructors]
        contrast_sampling = [downsample_sampling_indices(worker.Data_full, worker.Data_full['SamplingIndices'], nx, ny, nz) for worker in reconstructors]
        # Retain a motion state when any contrast has samples at this resolution.
        active_states = [state for state in range(len(self.motion_signal)) if any(bins[state].numel() for contrast in contrast_sampling for bins in contrast)]
        if not active_states:
            raise ValueError(f'No acquired samples remain in any contrast at resolution {resolution}.')
        pooled_sampling = [[bins[state] for state in active_states] for contrast in contrast_sampling for bins in contrast]
        motion_signal = self.motion_signal[active_states]
        state_indices = torch.tensor(active_states, dtype=torch.long)
        target_states = reconstructors[0].motion_states_per_level[level]
        if target_states < len(active_states):
            # One reduction over the pooled contrast data preserves state correspondence.
            params = SimpleNamespace(**{**vars(self.params), 'Nex': sum(worker.params.Nex for worker in reconstructors)})
            weighted_kspace = torch.cat([values * weight ** .5 for values, weight in zip(contrast_kspaces, self.weights)], dim=1)
            pooled_sampling, motion_signal = reduce_motion_states(pooled_sampling, target_states, motion_signal, params, 'cpu', kspace=weighted_kspace)
            del weighted_kspace
            state_indices = torch.arange(len(motion_signal))
        active_states = [state for state in range(len(motion_signal)) if any(bins[state].numel() for bins in pooled_sampling)]
        state_indices = state_indices[active_states].to(self.device)
        motion_signal = motion_signal[active_states].to(self.device)
        pooled_sampling = [[bins[state].to(self.device) for state in active_states] for bins in pooled_sampling]
        # Split the pooled repetitions back into one level dictionary per contrast.
        data = []
        offset = 0
        for index, worker in enumerate(reconstructors):
            worker._current_level_idx = level
            current = dict(Nx=nx, Ny=ny, Nz=nz, SensitivityMaps=coil_maps, KspaceData=contrast_kspaces[index],
                           Nsamples=contrast_kspaces[index].shape[-1], SamplingIndices=pooled_sampling[offset:offset + worker.params.Nex],
                           MotionSignal=motion_signal, MotionStateIndices=state_indices)
            offset += worker.params.Nex
            if worker.calibration_image_prior is not None:
                current['CalibrationImagePrior'] = fourier_crop_calibration_image(worker.calibration_image_prior, shape)
            if previous is None:
                initialize_zero_image_and_motion(current, params=worker.params, device=self.device, Nalpha=worker.Nalpha, Nphysio=worker.Nphysio)
            else:
                upsample_data(previous[index], current, worker.params, worker.Nalpha, self.device)
            # Images are independent; motion tensors belong to the shared solve.
            if index:
                current['MotionModel'] = data[0]['MotionModel']
                if 'RigidMotionModelFull' in data[0]:
                    current['RigidMotionModelFull'] = data[0]['RigidMotionModelFull']
            data.append(current)
        return data

"""Shared Siemens navigator reconstruction, contrast handling, and DICOM export."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.utils.dicom_labels import navigator_series_description

from pipelines.utils.postprocessing import grics_zero_fill_volume_shapes, zero_fill_loaded_reconstruction
from src.preprocessing.DataPreparer import DataPreparer
from src.preprocessing.real_data.RawDataCache import RawDataCache
from src.preprocessing.real_data.real_data_io import convert_siemens_to_ismrmrd
from src.reconstruction.JointReconstructor import JointReconstructor
from src.reconstruction.MultiContrastJointReconstructor import MultiContrastJointReconstructor, PreparedContrast
from src.runtime.output_layout import managed_execution, record_reconstruction, write_reconstruction
from src.runtime.runtime_config import load_config
from src.runtime.runtime_setup import initialize_runtime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _mp2rage_combination_settings():
    with (REPO_ROOT / 'config/reconstruction/mp2rage_joint.toml').open('rb') as stream:
        settings = tomllib.load(stream)['combination']
    threshold = settings['denominator_floor_fraction']
    percentile = settings['denominator_reference_percentile']
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('MP2RAGE denominator_floor_fraction must be a finite number in (0, 1].')
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)) or not np.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError('MP2RAGE denominator_reference_percentile must be a finite number in (0, 100].')
    return threshold, percentile


def combine_mp2rage(first, second):
    """Return the complex MP2RAGE ratio with a relative denominator floor."""
    if first.shape != second.shape or first.ndim != 3 or not first.is_complex() or not second.is_complex():
        raise ValueError('MP2RAGE requires matching complex [x, y, z] contrast images.')
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise ValueError('MP2RAGE input images must be finite.')
    denominator = first.abs().square() + second.abs().square()
    threshold, percentile = _mp2rage_combination_settings()
    print(f'[MP2RAGE] Computing denominator percentile {percentile:g} over the full volume on CPU; floor coefficient={threshold:g}.', flush=True)
    reference = float(np.percentile(denominator.detach().cpu().numpy(), percentile))
    floor = threshold * reference
    if denominator.max() == 0:
        print('[MP2RAGE] Both contrasts are zero everywhere; returning an explicitly zero combination.', flush=True)
        return torch.zeros_like(first)
    if floor == 0:
        print('[MP2RAGE] Reference percentile is zero; only zero denominators are assigned zero output.', flush=True)
        return (first.conj() * second) / torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    print(f'[MP2RAGE] Denominator floor: {float(floor):.6g}; {int((denominator < floor).sum())} voxels clamped.', flush=True)
    return (first.conj() * second) / denominator.clamp_min(floor)


def _set_common_motion_reference(data, reference=None):
    """Use INV2 readout means/scales for both contrasts, preserving a common zero."""
    loader = data.input_loader
    synchronized = loader.raw_data_preparer.synchronization
    signals = np.asarray(synchronized['acquisition_values'])
    modes = (None if data.params.navigator_signal_source == 'linear_time' else
             loader.raw_data_preparer.physiological_reader.metadata['navigator_temporal_modes'])
    if reference is None:
        mean, scale = signals.mean(axis=0), signals.std(axis=0)
        reference = {'mean': mean, 'scale': scale, 'navigator_modes': None if modes is None else modes.copy()}
    else:
        if modes is not None and (modes.shape != reference['navigator_modes'].shape or not np.allclose(modes, reference['navigator_modes'], atol=1e-10, rtol=1e-8)):
            raise ValueError('The two contrasts must use identical second-set navigator modes.')
        mean, scale = reference['mean'], reference['scale']
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError('Common navigator normalization requires finite, nonconstant signals.')
    loader.motion_data = torch.as_tensor((signals - mean) / scale, device=loader.motion_data.device, dtype=loader.motion_data.dtype)
    print('[MP2RAGE] Using INV2 readout mean and standard deviation for both motion signals on the shared scanner clock.', flush=True)
    return reference


def _validate_acquisition_sets(source_file, single_contrast):
    """Reject incompatible sequences before reconstructing a partial acquisition."""
    import ismrmrd
    from src.utils.ismrmrd_io import ReadOnlyDataset

    with ReadOnlyDataset(source_file) as dataset:
        heads = dataset.read_acquisition_headers()
    names = ('ACQ_IS_NOISE_MEASUREMENT', 'ACQ_IS_NAVIGATION_DATA', 'ACQ_IS_DUMMYSCAN_DATA',
             'ACQ_IS_PHASECORR_DATA', 'ACQ_IS_HPFEEDBACK_DATA', 'ACQ_IS_RTFEEDBACK_DATA')
    excluded = sum(1 << (getattr(ismrmrd, name) - 1) for name in names)
    sets = set(heads['idx']['set'][(heads['flags'] & excluded) == 0].tolist())
    expected = {0} if single_contrast else {0, 1}
    if sets != expected:
        raise ValueError(f'Pipeline requires imaging set counters {sorted(expected)}; found {sorted(sets)}.')


def _joint_contrast_weights():
    with (REPO_ROOT / 'config/reconstruction/mp2rage_joint.toml').open('rb') as stream:
        settings = tomllib.load(stream)['joint_reconstruction']
    if set(settings) != {'contrast_weights'}:
        raise ValueError('Joint reconstruction config must contain only contrast_weights.')
    weights = settings['contrast_weights']
    if not isinstance(weights, list) or len(weights) != 2 or any(isinstance(weight, bool) or not isinstance(weight, (int, float)) or not np.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError('MP2RAGE contrast_weights must contain two finite positive numbers in INV2, INV1 order.')
    return weights


@managed_execution
def run_navigator_pipeline(raw_data_file, *, acquisition_type, output_root, device, reconstruction_config, overrides, dicom_header_dir, dicom_file_index, no_motion_correction, coil_maps_file, without_navigators, input_cache):
    """Reconstruct one MPRAGE image or two MP2RAGE contrasts using explicit source layouts."""
    from pydicom.uid import generate_uid
    from src.utils.dicom_export import write_volume_dicoms

    if acquisition_type not in {"MPRAGE", "MP2RAGE"}:
        raise ValueError("acquisition_type must be MPRAGE or MP2RAGE.")
    single_contrast = acquisition_type == "MPRAGE"
    navigator_set = 0 if single_contrast else 1

    raw_data_file = Path(raw_data_file)
    if not raw_data_file.is_file():
        raise FileNotFoundError(raw_data_file)
    if raw_data_file.suffix.lower() != '.dat':
        raise ValueError('Navigator pipeline input must be a Siemens .dat file.')
    if dicom_file_index is not None and (type(dicom_file_index) is not int or dicom_file_index < 1):
        raise ValueError('dicom_file_index must be a positive integer or None for the sorted index within its source folder.')
    if dicom_file_index is None:
        siblings = sorted(path for path in raw_data_file.resolve().parent.iterdir() if path.is_file() and path.suffix.lower() == '.dat')
        dicom_file_index = siblings.index(raw_data_file.resolve()) + 1
    if type(no_motion_correction) is not bool:
        raise ValueError('no_motion_correction must be a boolean.')
    if type(without_navigators) is not bool:
        raise ValueError('without_navigators must be a boolean.')
    overrides = dict(overrides or {})
    if without_navigators:
        overrides.update(navigator_signal_source='linear_time', motion_binning_mode='uniform_time')
        print('[motion signal] Without navigators: replacing measured eigenmodes with one linear-time channel and equal-count temporal bins.', flush=True)
    owned = {'navigator_type', 'navigator_set', 'navigator_imaging_set', 'data_type', 'output_root', 'workflow_label', 'runtime_device'}
    if owned & overrides.keys():
        raise ValueError(f'Use pipeline arguments instead of overriding pipeline-owned settings: {sorted(owned & overrides.keys())}.')
    if single_contrast:
        overrides.setdefault('navigator_directions', [0])
        print(f'[MPRAGE] Selected navigator ordinals: {overrides["navigator_directions"]}; the reader validates availability and removes the complete navigator group from imaging.', flush=True)
    output_root = Path(output_root)
    results, common_motion, shared_maps, run_folder, geometry = {}, None, None, None, None
    conversion_cache = None
    navigator_reference = None
    prepared_contrasts = []
    coil_maps_file = None if coil_maps_file is None else Path(coil_maps_file)
    coil_maps_identity = None
    contrast_weights = None if single_contrast else _joint_contrast_weights()
    contrasts = ((0, "mprage"),) if single_contrast else ((1, "inv2"), (0, "inv1"))
    for set_index, name in contrasts:
        params = load_config(data_type='ismrmrd-navigators', reconstruction_config=REPO_ROOT / reconstruction_config,
                             overrides={**overrides, 'navigator_type': 'mosar-mprage' if single_contrast else 'mosar', 'navigator_set': navigator_set, 'navigator_imaging_set': set_index,
                                        'runtime_device': device, 'output_root': str(output_root.parent if run_folder is None else run_folder / 'contrasts'),
                                        'workflow_label': output_root.name if run_folder is None else name})
        if params.reconstruction_dimension != '3D' or params.reconstruction_motion_type not in {'rigid', 'non-rigid'} or params.kspace_sampling_type != 'from-data' or params.simulated_motion_type != 'as-it-is':
            raise ValueError('Navigator pipelines require 3D rigid or non-rigid reconstruction with recorded sampling and recorded motion.')
        runtime = initialize_runtime(params)
        if run_folder is None:
            run_folder = Path(params.run_folder)
        if conversion_cache is None:
            conversion_cache = RawDataCache(params.cache_root, remove_on_release=params.remove_temporary_data_after_run)
            try:
                source_file = convert_siemens_to_ismrmrd(str(raw_data_file), conversion_cache)
                _validate_acquisition_sets(source_file, single_contrast)
            except BaseException:
                conversion_cache.close()
                raise
        data = DataPreparer(params, runtime, filename=source_file, navigator_reference=navigator_reference)
        try:
            if input_cache is None:
                data.load_input_data()
            else:
                input_cache.load(data)
            navigator_reference = data.input_loader.raw_data_preparer.physiological_reader.reference
            if data.input_loader.Nz <= 1:
                raise ValueError('Navigator pipeline requires a 3D slab with more than one partition.')
            target_shape, encoded_shape = grics_zero_fill_volume_shapes(data.input_loader)
            if not single_contrast:
                common_motion = _set_common_motion_reference(data, common_motion)
            if coil_maps_file is not None and coil_maps_identity is None:
                stat = raw_data_file.stat()
                coil_maps_identity = dict(source=str(raw_data_file.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    settings={key: value for key, value in vars(params).items() if key.startswith(('espirit_', 'spline_')) or key in ('coil_sensitivity_method', 'coil_sensitivity_eps')})
                if coil_maps_file.exists():
                    cached = torch.load(coil_maps_file, map_location='cpu', weights_only=True)
                    if cached['identity'] != coil_maps_identity:
                        raise ValueError(f'Coil-map source/settings differ from {coil_maps_file}; use a new output folder or remove that map file before retrying.')
                    shared_maps = cached['maps'].to(torch.complex128)
                    print(f'[csm] Reusing acquisition coil maps: {coil_maps_file}', flush=True)
            data.prepare_reconstructor_inputs(coil_sensitivity_maps=shared_maps, defer_motion_binning=not single_contrast)
            if coil_maps_file is not None and not coil_maps_file.exists():
                shared_maps = data.smaps.detach().cpu()
                coil_maps_file.parent.mkdir(parents=True, exist_ok=True)
                temporary = coil_maps_file.with_suffix('.tmp')
                torch.save(dict(identity=coil_maps_identity, maps=shared_maps.to(torch.complex64)), temporary)
                temporary.replace(coil_maps_file)
                print(f'[csm] Saved acquisition coil maps for all reconstruction methods: {coil_maps_file}', flush=True)
            if shared_maps is None:
                shared_maps = None if single_contrast else data.smaps.detach().cpu()
            if geometry is None:
                geometry = SimpleNamespace(ismrmrd_header=data.ismrmrd_header, _input_slice_geometry=data._input_slice_geometry)
            elif data.ismrmrd_header != geometry.ismrmrd_header or data._input_slice_geometry != geometry._input_slice_geometry:
                raise ValueError('INV1 and INV2 must share the same acquisition geometry.')
            if single_contrast:
                print(f'[{acquisition_type}] Reconstructing {name.upper()}.', flush=True)
                reconstructor = JointReconstructor.from_prepared_data(data)
                image, motion = reconstructor.run(motion_correction=not no_motion_correction)
                native_image, motion = image.detach().cpu(), motion.detach().cpu()
                image = zero_fill_loaded_reconstruction(native_image, target_shape, encoded_shape)
                paths = write_reconstruction(params, image, motion, native_image=native_image,
                                             image_stage='after_postprocessing', record_paths=True, status='reconstructed', tensor_export='pipeline',
                                             imaging_set=set_index, navigator_set=navigator_set, coil_maps_source='MPRAGE', motion_normalization_source='MPRAGE',
                                             motion_correction=not no_motion_correction)
                results[name] = {'image': image, 'motion': motion, 'params': params, **paths}
                del reconstructor, native_image
            else:
                prepared_contrasts.append(PreparedContrast.from_prepared_data(data, name=name, coil_maps=shared_maps))
                print(f'[joint contrasts] Prepared {name.upper()} on CPU for the shared motion solve.', flush=True)
        finally:
            data.input_loader.raw_data_cache.close()
            del data
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            # Keep the converted measurement leased until both contrasts finish.
            if conversion_cache is not None and (set_index == 0 or sys.exc_info()[0] is not None):
                conversion_cache.close()
    joint_tensor = shared_motion_file = shared_states_file = common_kspace_scale = None
    if not single_contrast:
        reconstructor = MultiContrastJointReconstructor(prepared_contrasts, contrast_weights=contrast_weights, device=runtime.t_device)
        common_kspace_scale = prepared_contrasts[0].kspace_scale
        images, shared_motion = reconstructor.run(motion_correction=not no_motion_correction)
        images, shared_motion = images.detach().cpu(), shared_motion.detach().cpu()
        for index, contrast in enumerate(prepared_contrasts):
            native_image = images[index]
            image = zero_fill_loaded_reconstruction(native_image, target_shape, encoded_shape)
            paths = write_reconstruction(contrast.params, image, shared_motion, native_image=native_image,
                                         image_stage='after_postprocessing', record_paths=True, status='reconstructed', tensor_export='pipeline',
                                         imaging_set=contrast.params.navigator_imaging_set, navigator_set=1, coil_maps_source='INV2', motion_normalization_source='INV2',
                                         motion_correction=not no_motion_correction, joint_contrast_reconstruction=True, contrast_weights=contrast_weights, common_kspace_scale=common_kspace_scale,
                                         motion_model_source='shared INV2/INV1 fit')
            results[contrast.name] = {'image': image, 'motion': shared_motion, 'params': contrast.params, **paths}
        if prepared_contrasts[0].params.save_reconstruction_tensors:
            joint_tensor = Path(prepared_contrasts[0].params.results_folder) / 'images_joint_native.pt'
            shared_motion_file = joint_tensor.with_name('motion_parameters_shared.pt')
            torch.save(images, joint_tensor)
            torch.save(shared_motion, shared_motion_file)
            shared_states_file = joint_tensor.with_name('joint_motion_states.pt')
            torch.save({'centers': reconstructor.motion_signal.cpu(), 'readout_labels': {contrast.name: labels.cpu() for contrast, labels in zip(prepared_contrasts, reconstructor.readout_labels)}}, shared_states_file)
        del reconstructor, images, prepared_contrasts
    combined = None if single_contrast else combine_mp2rage(results['inv1']['image'], results['inv2']['image'])
    if no_motion_correction:
        mode_index = 0
    elif params.reconstruction_motion_type == 'non-rigid':
        mode_index = 1
    elif params.rigid_interpolation == 'fourier':
        mode_index = 2 if without_navigators else 3
    else:
        mode_index = 4 if without_navigators else 5
    series_base = 1000 * dicom_file_index + mode_index
    mode = {0: 'no_moco', 1: 'non_rigid', 2: 'rigid_fourier_without_navigators', 3: 'rigid_fourier', 4: 'rigid_linear_without_navigators', 5: 'rigid_linear'}[mode_index]
    subject_name = raw_data_file.resolve().parent.name
    if len(subject_name) > 64:
        raise ValueError('Source folder name exceeds the 64-character DICOM patient field limit.')
    read_dir = np.asarray(next(iter(geometry._input_slice_geometry.values()))['read_dir'])
    dicom_rows_reversed = bool(read_dir[2] > max(abs(read_dir[0]), abs(read_dir[1])))
    study_uid, frame_uid = generate_uid(), generate_uid()
    series = {}
    images = (("mprage", results["mprage"]["image"]),) if single_contrast else (("inv1", results["inv1"]["image"]), ("inv2", results["inv2"]["image"]), ("combined", combined))
    for index, (name, image) in enumerate(images):
        description = navigator_series_description(acquisition_type, name, mode)
        series_number = series_base + (0 if name in ('mprage', 'combined') else 100 * int(name[-1]))
        bounds = (-0.5, 0.5) if name == 'combined' else (0., max(float(image.abs().max()), np.finfo(float).eps))
        files, uids = write_volume_dicoms(image.real if name == 'combined' else image, run_folder / 'exports/dicom' / name, geometry,
                                         series_number=series_number, reference_dicom_path=dicom_header_dir,
                                         series_description=description, protocol_name=description,
                                         study_instance_uid=study_uid, frame_of_reference_uid=frame_uid, pixel_value_range=bounds,
                                         sequence_index=0 if single_contrast else None if name == 'combined' else int(name[-1]) - 1, patient_name=subject_name, patient_id=subject_name, superior_first=True)
        series[name] = {'files': [str(path) for path in files], 'series_number': series_number, **uids}
    if not single_contrast:
        for index, name in enumerate(('inv1', 'inv2')):
            phase_name = f'{name}_phase'
            description = navigator_series_description(acquisition_type, phase_name, mode)
            series_number = series_base + 100 * (index + 1) + 10
            files, uids = write_volume_dicoms(results[name]['image'].angle(), run_folder / 'exports/dicom' / phase_name, geometry,
                                             series_number=series_number, reference_dicom_path=dicom_header_dir,
                                             series_description=description, protocol_name=description,
                                             study_instance_uid=study_uid, frame_of_reference_uid=frame_uid, pixel_value_range=(-np.pi, np.pi), sequence_index=index, image_component='P', patient_name=subject_name, patient_id=subject_name, superior_first=True)
            series[phase_name] = {'files': [str(path) for path in files], 'units': 'radians', 'magnitude_series': name, 'series_number': series_number, **uids}
    combined_file = None
    if not single_contrast and results['inv2']['params'].save_reconstruction_tensors:
        combined_file = Path(results['inv2']['output_dir']) / 'image_mp2rage_combined.pt'
        torch.save(combined, combined_file)
    manifest = {'source': str(raw_data_file.resolve()), 'acquisition_type': acquisition_type, 'subject_name': subject_name, 'dicom_file_index': dicom_file_index, 'dicom_rows_reversed': dicom_rows_reversed,
                'motion_correction': not no_motion_correction, 'navigator_set': navigator_set,
                'coil_maps_source': 'MPRAGE' if single_contrast else 'INV2', 'dicom_series': series,
                'motion_signal_source': params.navigator_signal_source, 'motion_binning_mode': params.motion_binning_mode}
    if not single_contrast:
        manifest.update(joint_contrast_reconstruction=True, common_kspace_scale=common_kspace_scale, shared_states_tensor=str(shared_states_file) if shared_states_file else None, contrast_order=['inv2', 'inv1'], contrast_weights=contrast_weights,
                        joint_native_tensor=str(joint_tensor) if joint_tensor else None, shared_motion_tensor=str(shared_motion_file) if shared_motion_file else None,
                        motion_normalization_source='INV2', motion_mean=common_motion['mean'].tolist(), motion_scale=common_motion['scale'].tolist(),
                        combination='conj(INV1)*INV2/max(abs(INV1)^2+abs(INV2)^2, denominator_floor_fraction*percentile(Den, denominator_reference_percentile)); all-zero inputs -> 0', denominator_floor_fraction=_mp2rage_combination_settings()[0], denominator_reference_percentile=_mp2rage_combination_settings()[1], combined_dicom_component='real', combined_tensor=str(combined_file) if combined_file else None)
    manifest_file = run_folder / f'exports/{acquisition_type.lower()}.json'
    manifest_file.write_text(json.dumps(manifest, indent=2) + '\n')
    for name, result in results.items():
        record_reconstruction(result['params'], status='complete', dicom_files=series[name]['files'], navigator_manifest=str(manifest_file))
    return {'run_folder': run_folder, 'contrasts': results, 'combined_image': combined, 'dicom_series': series, 'manifest_file': manifest_file}


def run_cli(run_pipeline, *, description, output_root, reconstruction_config, argv=None):
    """Parse common Siemens navigator pipeline arguments."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('raw_data_file', type=Path, help='Siemens .dat file.')
    parser.add_argument('--output-root', type=Path, default=output_root)
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    parser.add_argument('--without-navigators', action='store_true', help='Replace measured navigator eigenmodes with one scanner-time ramp; split readouts into N_motion_states equal-count chronological groups.')
    parser.add_argument('--no-motion-correction', action='store_true', help='Run iterative image reconstruction with motion fixed to zero at every resolution.')
    parser.add_argument('--reconstruction-config', type=Path, default=Path(reconstruction_config))
    parser.add_argument('--dicom-header-dir', type=Path)
    parser.add_argument('--dicom-file-index', type=int, help='Positive acquisition index within the subject folder; default is the 1-based position among sorted sibling .dat files. Series = 1000*index + contrast (0/100/200) + phase (0/10) + reconstruction offset.')
    args = parser.parse_args(argv)
    result = run_pipeline(**vars(args))
    print(f"[run] Outputs: {result['run_folder']}")
    return result

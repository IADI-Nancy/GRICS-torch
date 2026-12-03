"""Strict, file-owned configuration. TOML values precede explicit call overrides."""
from pathlib import Path
from types import SimpleNamespace
import math

ISMRMRD_READER_DATA_TYPES = {
    f'{source}-{physiology}'
    for source in ('ismrmrd', 'siemens')
    for physiology in ('saec', 'polaris', 'physio_text', 'physio_array', 'navigators')
}
REAL_DATA_TYPES = {'preprocessed-real'} | ISMRMRD_READER_DATA_TYPES
SYNTHETIC_DATA_TYPES = {'shepp-logan', 'from_image'}

_RIGID_MOTION_KEYS = {
    "num_motion_events",
    "rigid_motion_amplitude_scale",
    "max_tx",
    "max_ty",
    "max_phi",
    "max_center_x",
    "max_center_y",
    "max_tx_3d",
    "max_ty_3d",
    "max_tz_3d",
    "max_rx_3d",
    "max_ry_3d",
    "max_rz_3d",
    "max_center_x_3d",
    "max_center_y_3d",
    "max_center_z_3d",
    "motion_tau",
}

_NONRIGID_MOTION_KEYS = {
    "nonrigid_motion_amplitude",
    "nonrigid_discrete_s_scale",
    "nonrigid_resp_cycles_min",
    "nonrigid_resp_cycles_max",
    "nonrigid_diaphragm_level",
    "nonrigid_diaphragm_sharpness",
    "nonrigid_lateral_sigma_lr",
    "nonrigid_lateral_sigma_ap",
    "nonrigid_ap_fraction",
    "nonrigid_lr_fraction",
    "nonrigid_anterior_bias",
    "nonrigid_inferior_gain",
    "nonrigid_top_decay",
}

_PATH_KEYS = {'output_root', 'workflow_label', 'cache_root'}
_RUNTIME_KEYS = {
    'save_debug_plots', 'save_reconstruction_logs', 'save_reconstruction_tensors', 'use_deterministic_algorithms', 'runtime_device', 'verbose', 'print_to_console',
    'remove_temporary_data_after_run', 'cache_preprocessed_data', 'jupyter_notebook_flag', 'flip_for_display',
    'seed', 'seed_enabled',
}
_NORMALIZATION_KEYS = {'normalize_kspace', 'kspace_norm_mode', 'kspace_norm_eps'}
_PHYSIOLOGICAL_DATA_KEYS = {
    'rawdata_sensor_type', 'saec_belt_lowpass_cutoff_hz',
    'saec_marmot_lowpass_cutoff_hz', 'saec_marmot_highpass_cutoff_hz',
}
_PHYSIO_CLOCK_KEYS = {'physio_clock_drift_seconds'}
_POLARIS_KEYS = {'polaris_channel_mode', 'polaris_lowpass_cutoff_hz'}
_NAVIGATOR_KEYS = {'navigator_signal_source', 'navigator_type', 'navigator_set', 'navigator_imaging_set', 'navigator_eigenmodes', 'navigator_directions', 'navigator_startup_profiles',
                   'navigator_regularization', 'navigator_resolution_levels', 'navigator_registration_loops', 'navigator_extrapolation'}
_CSM_ESPIRIT_KEYS = {'coil_sensitivity_method', 'espirit_calibration_width', 'espirit_kernel_width', 'espirit_max_iter', 'espirit_svd_threshold', 'espirit_eigenvalue_crop', 'espirit_workspace_mb'}
_CSM_ODILLE_SPLINE_KEYS = {'coil_sensitivity_method', 'spline_magnitude_smoothing', 'spline_phase_smoothing', 'coil_sensitivity_eps'}
_CSM_KEYS = _CSM_ESPIRIT_KEYS | _CSM_ODILLE_SPLINE_KEYS
_CALIBRATION_IMAGE_KEYS = {'calibration_image_smoothing'}
_RECONSTRUCTION_KEYS = {
    'reconstruction_dimension', 'reconstruction_motion_type', 'N_motion_states',
    'coil_sensitivity_config',
    'motion_binning_mode', 'motion_quantization_bins',
    'ResolutionLevels', 'GN_iterations_per_level',
    'update_motion_on_final_iteration', 'gn_early_stopping',
    'cg_stop_on_stagnation', 'cg_true_residual_interval', 'cg_stagnation_consecutive_steps', 'cg_stagnation_countdown_steps',
    'cg_use_reg_scale_proxy', 'cg_reg_scale_num_probes', 'lambda_r', 'lambda_m',
    'use_calibration_weighted_image', 'regularization_scaling', 'motion_preconditioner',
    'motion_gradient_boundary', 'compute_precision', 'warp_backend', 'rigid_interpolation', 'rigid_motion_damping',
    'jacobian_rotation_factor', 'motion_step_real', 'warm_start_rescale', 'voxel_spacing_mm',
    'max_iter_recon', 'max_iter_motion', 'tol_recon', 'tol_motion',
}
_SAMPLING_KEYS = {'kspace_sampling_type', 'NshotsPerNex', 'Nex', 'acceleration_factor', 'calibration_lines'}
_SHEPP_KEYS = {'data_dimension', 'N_SheppLogan', 'Ncoils_SheppLogan', 'Nz_SheppLogan',
               'SheppLoganFillFraction'}
_IMAGE_KEYS = {'data_dimension', 'Ncoils_input', 'image_resize_factor'}
_RIGID_GEOMETRY_KEYS = {'FoVxy_mm', 'FoVz_mm'}
_MOTION_KEYS = {'motion_simulation_config_dimension', 'simulated_motion_type', 'simulation_interpolation'} | _RIGID_GEOMETRY_KEYS | _RIGID_MOTION_KEYS | _NONRIGID_MOTION_KEYS
_FILE_SCHEMAS = {
    'general': {'paths': _PATH_KEYS, 'runtime': _RUNTIME_KEYS,
                'kspace_normalization': _NORMALIZATION_KEYS},
    'physiological_data': {'physiological_data': _PHYSIOLOGICAL_DATA_KEYS},
    'polaris': {'polaris': _POLARIS_KEYS | _PHYSIO_CLOCK_KEYS},
    'physio': {'physio': _PHYSIO_CLOCK_KEYS},
    'navigators': {'navigators': _NAVIGATOR_KEYS},
    'reconstruction': {'reconstruction': _RECONSTRUCTION_KEYS},
    'sampling': {'sampling': _SAMPLING_KEYS},
    'shepp-logan': {'shepp_logan': _SHEPP_KEYS},
    'from_image': {'from_image': _IMAGE_KEYS},
    'motion': {'motion': _MOTION_KEYS},
    'postprocessing': {'postprocessing': {'normalize_image_by_grics_reference'}},
    'coil_sensitivity': {'coil_sensitivity': _CSM_KEYS},
    'calibration_image': {'calibration_image': _CALIBRATION_IMAGE_KEYS},
}
_OVERRIDE_KEYS = (_CALIBRATION_IMAGE_KEYS | _PATH_KEYS | _RUNTIME_KEYS | _NORMALIZATION_KEYS | (_CSM_KEYS - {'coil_sensitivity_method'}) |
                  _RECONSTRUCTION_KEYS | _SAMPLING_KEYS | _SHEPP_KEYS | _IMAGE_KEYS |
                  _MOTION_KEYS | _PHYSIOLOGICAL_DATA_KEYS | _POLARIS_KEYS | _PHYSIO_CLOCK_KEYS | _NAVIGATOR_KEYS)
_BOOL_KEYS = {
    'save_debug_plots', 'use_deterministic_algorithms',
    'verbose', 'print_to_console', 'remove_temporary_data_after_run', 'cache_preprocessed_data',
    'jupyter_notebook_flag', 'flip_for_display', 'seed_enabled', 'normalize_kspace',
    'update_motion_on_final_iteration', 'gn_early_stopping',
    'save_reconstruction_logs', 'save_reconstruction_tensors', 'cg_stop_on_stagnation', 'cg_use_reg_scale_proxy',
    'use_calibration_weighted_image', 'motion_preconditioner',
    'jacobian_rotation_factor', 'motion_step_real', 'warm_start_rescale',
}


def _require(cfg, keys, context):
    missing = sorted(set(keys) - cfg.keys())
    if missing:
        raise ValueError(f'Missing {context} settings: {missing}. Set them in the owning TOML or overrides.')


def _load_toml_flat(path, kind, _include_chain=()):
    """Load one file-owned TOML configuration, expanding common motion files.

    Only ``[motion].include`` is supported. It names one relative TOML fragment;
    included settings are read first, and the selecting file may not redefine them.
    This keeps every effective setting unambiguous.
    """
    import tomllib

    path = Path(path).resolve()
    if path in _include_chain:
        chain = ' -> '.join(str(item) for item in (*_include_chain, path))
        raise ValueError(f'Motion configuration include cycle: {chain}.')
    schema = _FILE_SCHEMAS[kind]
    with path.open('rb') as handle:
        data = tomllib.load(handle)
    unknown_sections = data.keys() - schema.keys()
    if unknown_sections:
        raise ValueError(f'{path}: invalid {kind} sections: {sorted(unknown_sections)}.')
    result = {}
    for section, entries in data.items():
        if not isinstance(entries, dict):
            raise ValueError(f'{path}: expected a [{section}] table.')
        include = entries.get('include')
        if include is not None:
            if kind != 'motion' or section != 'motion':
                raise ValueError(f'{path}: include is allowed only in a [motion] table.')
            if not isinstance(include, str) or not include.strip():
                raise ValueError(f'{path}: motion.include must be one nonempty relative path.')
            include_path = Path(include)
            if include_path.is_absolute() or '..' in include_path.parts:
                raise ValueError(f'{path}: motion.include must be a relative path below its directory.')
            included = _load_toml_flat(path.parent / include_path, 'motion', (*_include_chain, path))
            duplicate = result.keys() & included.keys()
            if duplicate:
                raise ValueError(f'{path}: duplicate settings from included common motion files: {sorted(duplicate)}.')
            result.update(included)
        for key, value in entries.items():
            if key == 'include':
                continue
            if key not in schema[section]:
                raise ValueError(f'{path}: setting {section}.{key} is not allowed in this file/section.')
            if key in result:
                raise ValueError(f'{path}: setting {key} duplicates an included motion setting.')
            result[key] = value
    return result


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}; got {value!r}.')
    return value


def _number(value, name, *, minimum=None, positive=False, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number; got {value!r}.')
    if positive and value <= 0:
        raise ValueError(f'{name} must be > 0.')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}.')
    if maximum is not None and value > maximum:
        raise ValueError(f'{name} must be <= {maximum}.')
    return value


def _choice(value, name, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f'{name} must be one of {sorted(choices)}; got {value!r}.')


def _apply_overrides(cfg, overrides, allowed):
    for key, value in (overrides or {}).items():
        if key not in allowed:
            raise ValueError(f'Unknown or misplaced configuration override: {key}.')
        cfg[key] = value


def _validate_general(cfg):
    _require(cfg, _PATH_KEYS | _RUNTIME_KEYS | _NORMALIZATION_KEYS, 'general')
    for key in _BOOL_KEYS & cfg.keys():
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be a boolean.')
    for key in _PATH_KEYS:
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f'{key} must be a nonempty path string.')
    _integer(cfg['seed'], 'seed', 0)
    _choice(cfg['runtime_device'], 'runtime_device', {'cpu', 'gpu'})
    _choice(cfg['kspace_norm_mode'], 'kspace_norm_mode', {'rms', 'max'})
    _number(cfg['kspace_norm_eps'], 'kspace_norm_eps', positive=True)


def _validate_physiological_data(cfg):
    """Validate reader, sensor, and clock settings, including misplaced overrides."""
    data_type = cfg['data_type']
    saec_data = data_type in {'ismrmrd-saec', 'siemens-saec'}
    polaris_data = data_type in {'ismrmrd-polaris', 'siemens-polaris'}
    generic_physio_data = data_type in {
        f'{source}-{kind}' for source in ('ismrmrd', 'siemens')
        for kind in ('physio_text', 'physio_array')
    }
    if data_type.endswith('-navigators'):
        _require(cfg, _NAVIGATOR_KEYS, 'navigator')
        _choice(cfg['navigator_signal_source'], 'navigator_signal_source', {'navigator', 'linear_time'})
        if (cfg['navigator_signal_source'] == 'linear_time') != (cfg['motion_binning_mode'] == 'uniform_time'):
            raise ValueError('linear_time navigator_signal_source and uniform_time motion_binning_mode must be selected together.')
        _choice(cfg['navigator_type'], 'navigator_type', {'mosar', 'mosar-mprage'})
        _integer(cfg['navigator_set'], 'navigator_set', 0)
        if cfg['navigator_set'] not in (0, 1):
            raise ValueError('navigator_set must be 0 or 1.')
        _integer(cfg['navigator_imaging_set'], 'navigator_imaging_set', 0)
        if cfg['navigator_imaging_set'] not in (0, 1):
            raise ValueError('navigator_imaging_set must be 0 or 1.')
        _integer(cfg['navigator_eigenmodes'], 'navigator_eigenmodes')
        _integer(cfg['navigator_startup_profiles'], 'navigator_startup_profiles', 0)
        _integer(cfg['navigator_registration_loops'], 'navigator_registration_loops')
        _number(cfg['navigator_regularization'], 'navigator_regularization', positive=True)
        _choice(cfg['navigator_extrapolation'], 'navigator_extrapolation', {'edge', 'raise', 'autoregression'})
        directions = cfg['navigator_directions']
        if not isinstance(directions, list) or not directions or any(type(value) is not int or value not in (0, 1, 2) for value in directions) or len(set(directions)) != len(directions):
            raise ValueError('navigator_directions must be a nonempty list of distinct integers from 0, 1, 2.')
        if cfg['navigator_type'] == 'mosar-mprage' and (cfg['navigator_set'] != 0 or cfg['navigator_imaging_set'] != 0):
            raise ValueError('mosar-mprage requires navigator_set=0 and navigator_imaging_set=0.')
        levels = cfg['navigator_resolution_levels']
        if not isinstance(levels, list) or not levels:
            raise ValueError('navigator_resolution_levels must be a nonempty list.')
        for level in levels:
            _number(level, 'navigator_resolution_levels entry', positive=True, maximum=1)
        if levels[-1] != 1 or any(a >= b for a, b in zip(levels, levels[1:])):
            raise ValueError('navigator_resolution_levels must increase strictly and end at 1.0.')
        shift = cfg.get('physio_clock_drift_seconds', 0)
        _number(shift, 'physio_clock_drift_seconds')
        if shift != 0:
            raise ValueError('Navigator and imaging timestamps share a scanner clock; physio_clock_drift_seconds must be zero.')
        cfg['physio_clock_drift_seconds'] = 0.0
    elif cfg.keys() & _NAVIGATOR_KEYS:
        raise ValueError(f'Navigator settings incompatible with {data_type}.')
    if saec_data:
        _require(cfg, _PHYSIOLOGICAL_DATA_KEYS, 'physiological-data')
        if not isinstance(cfg['rawdata_sensor_type'], str) or not cfg['rawdata_sensor_type']:
            raise ValueError('rawdata_sensor_type must be a nonempty string.')
        for key in ('saec_belt_lowpass_cutoff_hz', 'saec_marmot_lowpass_cutoff_hz',
                    'saec_marmot_highpass_cutoff_hz'):
            _number(cfg[key], key, positive=True)
    elif cfg.keys() & _PHYSIOLOGICAL_DATA_KEYS:
        raise ValueError(f'Physiological-data settings incompatible with {data_type}: {sorted(cfg.keys() & _PHYSIOLOGICAL_DATA_KEYS)}.')
    if polaris_data:
        _require(cfg, _POLARIS_KEYS, 'Polaris')
        _choice(cfg['polaris_channel_mode'], 'polaris_channel_mode', {'all', 'largest-amplitude'})
        _number(cfg['polaris_lowpass_cutoff_hz'], 'polaris_lowpass_cutoff_hz', positive=True)
    elif cfg.keys() & _POLARIS_KEYS:
        raise ValueError(f'Polaris settings incompatible with {data_type}: {sorted(cfg.keys() & _POLARIS_KEYS)}.')
    if polaris_data or generic_physio_data:
        _require(cfg, _PHYSIO_CLOCK_KEYS, 'physiological sensor')
        cfg['physio_clock_drift_seconds'] = float(_number(
            cfg['physio_clock_drift_seconds'], 'physio_clock_drift_seconds'))
    elif saec_data:
        # SAEC uses its Siemens stop trigger; retain zero for the shared preparer.
        shift = _number(cfg.get('physio_clock_drift_seconds', 0.0), 'physio_clock_drift_seconds')
        if shift != 0:
            raise ValueError('physio_clock_drift_seconds is supported only for Polaris, text and array physiology.')
        cfg['physio_clock_drift_seconds'] = 0.0
    elif cfg.keys() & _PHYSIO_CLOCK_KEYS and not data_type.endswith('-navigators'):
        raise ValueError(f'Physiological clock settings incompatible with {data_type}.')


def _validate_csm(cfg):
    _require(cfg, {'coil_sensitivity_method'}, 'coil sensitivity')
    method = cfg['coil_sensitivity_method']
    _choice(method, 'coil_sensitivity_method', {'espirit', 'odille-spline'})
    expected = _CSM_ESPIRIT_KEYS if method == 'espirit' else _CSM_ODILLE_SPLINE_KEYS
    supplied = cfg.keys() & _CSM_KEYS
    if supplied != expected:
        missing = sorted(expected - supplied)
        irrelevant = sorted(supplied - expected)
        settings_file = 'espirit.toml' if method == 'espirit' else 'odille_spline.toml'
        raise ValueError(
            f"Invalid settings for coil sensitivity method {method!r}. "
            f"Missing settings: {missing}. Settings belonging to another method: {irrelevant}. "
            f"Select coil_sensitivity_config = \"{method}\" in your reconstruction TOML "
            f"(config/reconstruction/), and configure this method in "
            f"config/coil_sensitivity_and_calibration/{settings_file}. "
            "Remove settings belonging to the other method from the coil-sensitivity TOML "
            "and from the Python load_config(overrides=...) dictionary; "
            "changing the TOML selection alone does not remove explicit Python overrides.")
    if method == 'espirit':
        for key in ('espirit_calibration_width', 'espirit_kernel_width', 'espirit_max_iter', 'espirit_workspace_mb'):
            _integer(cfg[key], key)
        _number(cfg['espirit_svd_threshold'], 'espirit_svd_threshold', positive=True, maximum=1)
        if cfg['espirit_svd_threshold'] >= 1:
            raise ValueError('espirit_svd_threshold must be strictly less than 1.')
        _number(cfg['espirit_eigenvalue_crop'], 'espirit_eigenvalue_crop', minimum=0, maximum=1)
        if cfg['espirit_kernel_width'] > cfg['espirit_calibration_width']:
            raise ValueError('espirit_kernel_width cannot exceed espirit_calibration_width.')
    else:
        for key in ('spline_magnitude_smoothing', 'spline_phase_smoothing'):
            _number(cfg[key], key, minimum=0)
        _number(cfg['coil_sensitivity_eps'], 'coil_sensitivity_eps', positive=True)


def _validate_source(cfg):
    _choice(cfg['reconstruction_dimension'], 'reconstruction_dimension', {'2D', '3D'})
    # Real input dimensionality is taken from the explicitly selected reconstruction tag.
    if 'data_dimension' not in cfg and cfg['data_type'] in REAL_DATA_TYPES:
        cfg['data_dimension'] = cfg['reconstruction_dimension']
    _require(cfg, {'data_dimension'}, 'data source')
    _choice(cfg['data_dimension'], 'data_dimension', {'2D', '3D'})
    if cfg['data_dimension'] != cfg['reconstruction_dimension']:
        raise ValueError('data_dimension must match reconstruction_dimension.')
    if cfg['data_type'] == 'shepp-logan':
        _require(cfg, _SHEPP_KEYS, 'Shepp-Logan source')
        for key in ('N_SheppLogan', 'Nz_SheppLogan', 'Ncoils_SheppLogan'):
            _integer(cfg[key], key)
        if cfg['Ncoils_SheppLogan'] % 4:
            raise ValueError('Ncoils_SheppLogan must be divisible by 4.')
        dim = '3D' if cfg['Nz_SheppLogan'] > 1 else '2D'
        if dim != cfg['data_dimension']:
            raise ValueError('Nz_SheppLogan conflicts with data_dimension.')
        _number(cfg['SheppLoganFillFraction'], 'SheppLoganFillFraction', positive=True, maximum=1)
    if cfg['data_type'] == 'from_image':
        _require(cfg, _IMAGE_KEYS, 'image source')
        if cfg['data_dimension'] != '2D':
            raise ValueError('from_image supports only 2D data.')
        _integer(cfg['Ncoils_input'], 'Ncoils_input')
        if cfg['Ncoils_input'] % 4:
            raise ValueError('Ncoils_input must be divisible by 4.')
        _number(cfg['image_resize_factor'], 'image_resize_factor', positive=True)


def _validate_sampling(cfg):
    _choice(cfg['kspace_sampling_type'], 'kspace_sampling_type', {'linear', 'interleaved', 'random', 'from-data'})
    if cfg['kspace_sampling_type'] == 'from-data':
        if cfg['data_type'] not in REAL_DATA_TYPES:
            raise ValueError('from-data sampling requires real input data.')
        extra = (cfg.keys() & _SAMPLING_KEYS) - {'kspace_sampling_type'}
        if extra:
            raise ValueError(f'from-data sampling reads acquisition counts from data; remove {sorted(extra)}.')
        return
    _require(cfg, _SAMPLING_KEYS, 'simulated sampling')
    for key in ('NshotsPerNex', 'Nex', 'acceleration_factor'):
        _integer(cfg[key], key)
    _integer(cfg['calibration_lines'], 'calibration_lines', 0)
    if cfg['acceleration_factor'] > 1 and cfg['calibration_lines'] == 0:
        raise ValueError('Accelerated sampling requires positive calibration_lines.')
    cfg['Nshots'] = cfg['NshotsPerNex'] * cfg['Nex']


def validate_sampling_size(params, ny, nz):
    """Validate data-dependent sampling bounds once the image dimensions are known."""
    if params.kspace_sampling_type == 'from-data':
        return
    if params.calibration_lines > ny:
        raise ValueError('calibration_lines cannot exceed the ky matrix size.')
    if params.acceleration_factor > ny:
        raise ValueError('acceleration_factor cannot exceed the ky matrix size.')
    acquired = set(range(0, ny, params.acceleration_factor))
    if params.acceleration_factor > 1:
        start = (ny - params.calibration_lines) // 2
        acquired.update(range(start, start + params.calibration_lines))
    if params.NshotsPerNex > len(acquired) * nz:
        raise ValueError('NshotsPerNex cannot exceed the number of acquired readouts per repetition.')
    if nz > 1 and params.kspace_sampling_type in {'linear', 'interleaved'}:
        # These 3D orders assign ky groups (with all kz partitions) to each shot.
        for shot in range(params.NshotsPerNex):
            if params.kspace_sampling_type == 'linear':
                candidates = range(shot * ny // params.NshotsPerNex, (shot + 1) * ny // params.NshotsPerNex)
            else:
                candidates = range(shot, ny, params.NshotsPerNex)
            if not acquired.intersection(candidates):
                raise ValueError('Sampling configuration creates an empty 3D shot.')
    return len(acquired) * nz * params.Nex


def _validate_motion(cfg):
    _require(cfg, {'simulated_motion_type'}, 'motion')
    mode = cfg['simulated_motion_type']
    _choice(mode, 'simulated_motion_type', {'as-it-is', 'rigid-per-readout', 'rigid-per-shot', 'non-rigid-per-readout', 'non-rigid-per-shot'})
    supplied = cfg.keys() & (_RIGID_MOTION_KEYS | _NONRIGID_MOTION_KEYS)
    if mode == 'as-it-is':
        if cfg['data_type'] not in REAL_DATA_TYPES or cfg['kspace_sampling_type'] != 'from-data':
            raise ValueError('as-it-is motion requires real data with from-data sampling; reordered data requires simulated motion.')
        if supplied or cfg.keys() & {'motion_simulation_config_dimension', 'simulation_interpolation'}:
            raise ValueError('as-it-is motion cannot have synthetic motion parameters.')
        return
    _require(cfg, {'motion_simulation_config_dimension'}, 'motion')
    _choice(cfg['motion_simulation_config_dimension'], 'motion_simulation_config_dimension', {'2D', '3D'})
    if cfg['motion_simulation_config_dimension'] != cfg['data_dimension']:
        raise ValueError('motion_simulation_config_dimension must match data_dimension.')
    rigid = mode.startswith('rigid-')
    _require(cfg, {'simulation_interpolation'}, 'motion')
    _choice(cfg['simulation_interpolation'], 'simulation_interpolation', {'linear', 'fourier'})
    if not rigid and cfg['simulation_interpolation'] == 'fourier':
        raise ValueError('simulation_interpolation = "fourier" is available for rigid motion only.')
    if rigid:
        required = {'rigid_motion_amplitude_scale'}
        if cfg['data_dimension'] == '2D':
            required |= {'max_tx', 'max_ty', 'max_phi', 'max_center_x', 'max_center_y'}
        else:
            required |= {'max_tx_3d', 'max_ty_3d', 'max_tz_3d', 'max_rx_3d', 'max_ry_3d', 'max_rz_3d', 'max_center_x_3d', 'max_center_y_3d', 'max_center_z_3d'}
        if mode.endswith('-per-readout'):
            required |= {'num_motion_events', 'motion_tau'}
    else:
        common = _NONRIGID_MOTION_KEYS - {'nonrigid_discrete_s_scale', 'nonrigid_motion_amplitude', 'nonrigid_resp_cycles_min', 'nonrigid_resp_cycles_max'}
        required = common | ({'nonrigid_discrete_s_scale'} if mode.endswith('-per-shot') else {'nonrigid_motion_amplitude', 'nonrigid_resp_cycles_min', 'nonrigid_resp_cycles_max'})
    irrelevant = supplied - required
    if not rigid and cfg.keys() & _RIGID_GEOMETRY_KEYS:
        raise ValueError(f'Rigid-motion geometry is incompatible with {mode}: {sorted(cfg.keys() & _RIGID_GEOMETRY_KEYS)}.')
    if irrelevant:
        raise ValueError(f'Parameters incompatible with {mode}: {sorted(irrelevant)}.')
    _require(cfg, required, f'{mode} motion')
    if rigid:
        _require(cfg, {'FoVxy_mm'} | ({'FoVz_mm'} if cfg['data_dimension'] == '3D' else set()), 'motion field of view')
        for key in required:
            if key in {'num_motion_events', 'motion_tau'}:
                _integer(cfg[key], key)
            else:
                _number(cfg[key], key, minimum=None if key.startswith('max_center_') else 0)
    else:
        for key in required:
            _number(cfg[key], key, minimum=-1 if key == 'nonrigid_diaphragm_level' else 0)
        for key in ('nonrigid_lateral_sigma_lr', 'nonrigid_lateral_sigma_ap', 'nonrigid_diaphragm_sharpness'):
            _number(cfg[key], key, positive=True)
        _number(cfg['nonrigid_diaphragm_level'], 'nonrigid_diaphragm_level', minimum=-1, maximum=1)
        _number(cfg['nonrigid_anterior_bias'], 'nonrigid_anterior_bias', minimum=0, maximum=1)
        if mode.endswith('-per-readout'):
            if cfg['nonrigid_resp_cycles_min'] > cfg['nonrigid_resp_cycles_max']:
                raise ValueError('nonrigid_resp_cycles_min cannot exceed nonrigid_resp_cycles_max.')



def _validate_reconstruction(cfg):
    required = _RECONSTRUCTION_KEYS - {'motion_quantization_bins', 'cg_reg_scale_num_probes', 'compute_precision', 'warp_backend',
                                       'rigid_interpolation', 'rigid_motion_damping',
                                       'jacobian_rotation_factor', 'motion_step_real', 'warm_start_rescale', 'voxel_spacing_mm'}
    cfg.setdefault('compute_precision', 'double')
    _choice(cfg['compute_precision'], 'compute_precision', {'double', 'single'})
    cfg.setdefault('warp_backend', 'sparse')
    _choice(cfg['warp_backend'], 'warp_backend', {'sparse', 'gather'})
    # Solver corrections; false reproduces the GRICS-torch 2.0 numerics.
    for key in ('jacobian_rotation_factor', 'motion_step_real', 'warm_start_rescale'):
        cfg.setdefault(key, True)
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be a boolean.')
    if 'voxel_spacing_mm' in cfg:
        spacing = cfg['voxel_spacing_mm']
        if not isinstance(spacing, list) or len(spacing) not in (2, 3):
            raise ValueError('voxel_spacing_mm must be a list of 2 (2D) or 3 (3D) positive numbers in mm.')
        cfg['voxel_spacing_mm'] = [float(_number(v, 'voxel_spacing_mm entry', positive=True)) for v in spacing]
    if cfg.get('reconstruction_motion_type') == 'rigid':
        required.remove('motion_preconditioner')
    _require(cfg, required, 'reconstruction')
    if cfg['motion_binning_mode'] == 'kspace_energy':
        _require(cfg, {'motion_quantization_bins'}, 'kspace-energy motion binning')
    elif cfg['motion_binning_mode'] == 'uniform_time':
        if 'motion_quantization_bins' in cfg:
            _integer(cfg['motion_quantization_bins'], 'motion_quantization_bins')
    elif 'motion_quantization_bins' in cfg:
        raise ValueError('motion_quantization_bins is only valid when motion_binning_mode="kspace_energy".')
    if cfg['cg_use_reg_scale_proxy']:
        _require(cfg, {'cg_reg_scale_num_probes'}, 'CG regularization-scale proxy')
    elif 'cg_reg_scale_num_probes' in cfg:
        raise ValueError('cg_reg_scale_num_probes is only valid when cg_use_reg_scale_proxy=true.')
    _choice(cfg['reconstruction_motion_type'], 'reconstruction_motion_type', {'rigid', 'non-rigid'})
    _choice(cfg['regularization_scaling'], 'regularization_scaling', {'direct', 'voxel_aware'})
    if cfg['reconstruction_motion_type'] == 'rigid':
        if 'motion_preconditioner' in cfg:
            raise ValueError('motion_preconditioner is only valid for non-rigid reconstruction.')
        cfg.setdefault('rigid_interpolation', 'linear')
        _choice(cfg['rigid_interpolation'], 'rigid_interpolation', {'linear', 'fourier'})
        if cfg['rigid_interpolation'] == 'fourier' and cfg['warp_backend'] == 'gather':
            raise ValueError('warp_backend = "gather" stores linear-interpolation warps; it cannot be combined with rigid_interpolation = "fourier".')
        cfg.setdefault('rigid_motion_damping', 'diagonal')
        _choice(cfg['rigid_motion_damping'], 'rigid_motion_damping', {'diagonal', 'identity'})
    else:
        if type(cfg['motion_preconditioner']) is not bool:
            raise ValueError('motion_preconditioner must be a boolean.')
        for key in ('rigid_interpolation', 'rigid_motion_damping'):
            if key in cfg:
                raise ValueError(f'{key} is only valid for rigid reconstruction.')
    _choice(cfg['motion_gradient_boundary'], 'motion_gradient_boundary', {'zero', 'one_sided'})
    if type(cfg['use_calibration_weighted_image']) is not bool:
        raise ValueError('use_calibration_weighted_image must be a boolean.')
    levels = cfg['ResolutionLevels']
    if not isinstance(levels, list) or not levels:
        raise ValueError('ResolutionLevels must be a nonempty list.')
    for value in levels:
        _number(value, 'ResolutionLevels entry', positive=True, maximum=1)
    if any(a >= b for a, b in zip(levels, levels[1:])) or levels[-1] != 1:
        raise ValueError('ResolutionLevels must increase strictly and end at 1.0.')
    iterations = cfg['GN_iterations_per_level']
    if isinstance(iterations, list) and len(iterations) != len(levels):
        raise ValueError(f'GN_iterations_per_level has {len(iterations)} entries; ResolutionLevels has {len(levels)}.')
    if not isinstance(iterations, (int, list)) or type(iterations) is bool:
        raise ValueError('GN_iterations_per_level must be a positive integer or a list of positive integers.')
    for value in iterations if isinstance(iterations, list) else [iterations]:
        _integer(value, 'GN_iterations_per_level entry')
    for key in ('max_iter_recon', 'max_iter_motion', 'cg_true_residual_interval'):
        _integer(cfg[key], key)
    if cfg['cg_use_reg_scale_proxy']:
        _integer(cfg['cg_reg_scale_num_probes'], 'cg_reg_scale_num_probes')
    for key in ('cg_stagnation_consecutive_steps', 'cg_stagnation_countdown_steps'):
        _integer(cfg[key], key, 0)
    for key in ('tol_recon', 'tol_motion'):
        _number(cfg[key], key, positive=True)
    for key in ('lambda_r', 'lambda_m'):
        values = cfg[key]
        if key == 'lambda_r' and isinstance(values, list):
            if len(values) != len(levels):
                raise ValueError('lambda_r must have one value per resolution level.')
        else:
            values = [values]
        for value in values:
            _number(value, key, minimum=0)
    if cfg['reconstruction_motion_type'] == 'non-rigid' and cfg['motion_preconditioner'] and cfg['lambda_m'] == 0:
        raise ValueError('motion_preconditioner=true requires lambda_m > 0.')
    _choice(cfg['motion_binning_mode'], 'motion_binning_mode', {'kmeans', 'kspace_energy', 'uniform_time'})
    if cfg['motion_binning_mode'] == 'kspace_energy':
        _integer(cfg['motion_quantization_bins'], 'motion_quantization_bins', 2)
    configured_states = cfg['N_motion_states']
    if isinstance(configured_states, list):
        if len(configured_states) != len(levels):
            raise ValueError(f'N_motion_states has {len(configured_states)} entries; ResolutionLevels has {len(levels)}.')
        states_per_level = [_integer(value, 'N_motion_states entry') for value in configured_states]
    else:
        states = _integer(configured_states, 'N_motion_states')
        states_per_level = [states] * len(levels)
    per_shot = cfg['simulated_motion_type'].endswith('-per-shot')
    if per_shot and isinstance(configured_states, list):
        raise ValueError('N_motion_states must be a scalar for per-shot simulation because the shot count determines the number of states.')
    if per_shot and 'Nshots' in cfg:
        shot_count = cfg['Nshots']
        if configured_states != shot_count:
            print(f"[config] Per-shot simulation: N_motion_states changed from {configured_states} to {shot_count} (shot count).", flush=True)
        states_per_level = [shot_count] * len(levels)
    full_states = max(states_per_level)
    if cfg['reconstruction_motion_type'] == 'rigid' and any(value != full_states for value in states_per_level):
        raise ValueError('Explicit per-level motion-state merging requires non-rigid reconstruction; empty states are removed automatically.')
    cfg['N_motion_states'] = full_states
    cfg['_motion_states_per_level'] = states_per_level


def _apply_notebook_logging(cfg, overrides):
    """Quiet notebook logs unless the caller explicitly overrides that setting."""
    if not cfg['jupyter_notebook_flag']:
        return
    for key in ('verbose', 'print_to_console'):
        if key not in (overrides or {}) and cfg[key]:
            cfg[key] = False
            print(f"[config] Notebook mode: {key} changed from True to False. Use overrides to keep it enabled.", flush=True)


def load_postprocessing_config(path, *, overrides=None):
    cfg = _load_toml_flat(path, 'postprocessing')
    allowed = _FILE_SCHEMAS['postprocessing']['postprocessing']
    _apply_overrides(cfg, overrides, allowed)
    _require(cfg, allowed, 'postprocessing')
    if type(cfg['normalize_image_by_grics_reference']) is not bool:
        raise ValueError('normalize_image_by_grics_reference must be a boolean.')
    return SimpleNamespace(**cfg)


def _load_general_config(root):
    """Load shared runtime settings from config/general.toml."""
    return _load_toml_flat(root / 'general.toml', 'general')


def _load_reconstruction_config(reconstruction_config):
    """Load the required reconstruction settings."""
    return _load_toml_flat(reconstruction_config, 'reconstruction')


def _load_coil_sensitivity_config(root, cfg):
    """Load the coil-sensitivity file selected by reconstruction settings."""
    _require(cfg, {'coil_sensitivity_config'}, 'reconstruction')
    csm_method = cfg['coil_sensitivity_config']
    csm_files = {'espirit': 'espirit.toml', 'odille-spline': 'odille_spline.toml'}
    if not isinstance(csm_method, str) or csm_method not in csm_files:
        raise ValueError('coil_sensitivity_config must be espirit or odille-spline.')
    return _load_toml_flat(root / 'coil_sensitivity_and_calibration' / csm_files[csm_method], 'coil_sensitivity')


def _load_physiological_data_config(root, data_type):
    """Load the physiological-data file selected automatically by data_type."""
    if data_type not in ISMRMRD_READER_DATA_TYPES:
        return {}
    physio_type = data_type.split('-', 1)[1]
    physio_kinds = {'saec': 'physiological_data', 'polaris': 'polaris', 'physio_text': 'physio', 'physio_array': 'physio', 'navigators': 'navigators'}
    return _load_toml_flat(root / 'physiological_data' / f'{physio_type}.toml', physio_kinds[physio_type])


def _load_synthetic_data_config(root, cfg):
    """Load the synthetic-source file selected by data type and reconstruction dimension."""
    data_type = cfg['data_type']
    if data_type not in SYNTHETIC_DATA_TYPES:
        return {}
    if data_type == 'shepp-logan':
        _require(cfg, {'reconstruction_dimension'}, 'reconstruction')
        dimension = cfg['reconstruction_dimension']
        _choice(dimension, 'reconstruction_dimension', {'2D', '3D'})
        filename = f'shepp_logan_{dimension.lower()}.toml'
    else:
        filename = 'from_image.toml'
    return _load_toml_flat(root / 'synthetic_data' / filename, data_type)


def _load_source_config(root, cfg):
    """Load source files selected automatically from the accumulated settings."""
    source_cfg = _load_physiological_data_config(root, cfg['data_type'])
    source_cfg.update(_load_synthetic_data_config(root, cfg))
    return source_cfg


def _load_sampling_simulation_config(root, data_type, sampling_config, overrides):
    """Use recorded sampling by default for real data."""
    cfg = {}
    if sampling_config is not None:
        cfg.update(_load_toml_flat(sampling_config, 'sampling'))
    elif data_type in REAL_DATA_TYPES and (overrides or {}).get('kspace_sampling_type', 'from-data') == 'from-data':
        cfg.update(_load_toml_flat(root / 'sampling_simulation/from_data.toml', 'sampling'))
    return cfg


def _load_motion_simulation_config(root, data_type, motion_simulation_config):
    """Keep recorded motion by default for real data."""
    cfg = {}
    if motion_simulation_config is not None:
        cfg.update(_load_toml_flat(motion_simulation_config, 'motion'))
    elif data_type in REAL_DATA_TYPES:
        cfg.update(_load_toml_flat(root / 'motion_simulation/as_is.toml', 'motion'))
    return cfg


def _validate_synthetic_data_settings(cfg):
    """Reject synthetic source settings belonging to a different data type."""
    data_type = cfg['data_type']
    source_only = (_SHEPP_KEYS | _IMAGE_KEYS) - {'data_dimension'}
    permitted_source = _SHEPP_KEYS if data_type == 'shepp-logan' else _IMAGE_KEYS if data_type == 'from_image' else set()
    misplaced = (cfg.keys() & source_only) - permitted_source
    if misplaced:
        raise ValueError(f'Source settings incompatible with {data_type}: {sorted(misplaced)}.')


def _validate_known_source_size(cfg):
    """Check dependent limits when source dimensions are known before loading data."""
    if cfg['data_type'] != 'shepp-logan':
        return
    spatial = [cfg['N_SheppLogan'], cfg['N_SheppLogan']]
    if cfg['data_dimension'] == '3D':
        spatial.append(cfg['Nz_SheppLogan'])
    params = SimpleNamespace(**cfg)
    validate_reconstruction_size(params, spatial)
    validate_calibration_size(params, spatial)
    readouts = validate_sampling_size(params, cfg['N_SheppLogan'], cfg['Nz_SheppLogan'])
    validate_motion_readout_count(params, readouts)


def load_config(*, data_type, reconstruction_config, sampling_config=None, motion_simulation_config=None, overrides=None):
    """Load file-owned settings, apply overrides, then validate dependent sections."""
    _choice(data_type, 'data_type', REAL_DATA_TYPES | SYNTHETIC_DATA_TYPES)
    root = Path(__file__).resolve().parents[2] / 'config'
    cfg = _load_general_config(root)
    cfg['data_type'] = data_type
    cfg.update(_load_reconstruction_config(reconstruction_config))
    if overrides and 'coil_sensitivity_config' in overrides:
        cfg['coil_sensitivity_config'] = overrides['coil_sensitivity_config']
    cfg.update(_load_coil_sensitivity_config(root, cfg))
    cfg.update(_load_toml_flat(root / 'coil_sensitivity_and_calibration' / 'calibration_image.toml', 'calibration_image'))
    cfg.update(_load_source_config(root, cfg))
    cfg.update(_load_sampling_simulation_config(root, data_type, sampling_config, overrides))
    cfg.update(_load_motion_simulation_config(root, data_type, motion_simulation_config))

    _apply_overrides(cfg, overrides, _OVERRIDE_KEYS)
    _require(cfg, {'kspace_sampling_type'}, 'sampling')
    _validate_synthetic_data_settings(cfg)
    _validate_general(cfg)
    _validate_physiological_data(cfg)
    _validate_csm(cfg)
    _require(cfg, _CALIBRATION_IMAGE_KEYS, 'calibration_image')
    _number(cfg['calibration_image_smoothing'], 'calibration_image_smoothing', minimum=0)
    _validate_source(cfg)
    _validate_sampling(cfg)
    _validate_motion(cfg)
    _validate_reconstruction(cfg)
    _validate_known_source_size(cfg)
    _apply_notebook_logging(cfg, overrides)
    return SimpleNamespace(**cfg)


def validate_reconstruction_size(params, spatial_shape):
    """Reject resolution levels that collapse a known image axis to zero."""
    # downsample_data keeps a genuinely 3D volume at depth >= 2 even when
    # its requested coarse depth rounds to zero or one. Only the other axes
    # can therefore collapse; retain the existing checks for 2D inputs.
    checked_shape = spatial_shape[:2] if len(spatial_shape) == 3 and spatial_shape[2] > 1 else spatial_shape
    for level in params.ResolutionLevels:
        if any(int(size * level) < 1 for size in checked_shape):
            raise ValueError("ResolutionLevels would produce an empty spatial dimension.")


def validate_calibration_size(params, spatial_shape):
    """Validate requested calibration support against actual data dimensions."""
    if params.coil_sensitivity_method == 'espirit':
        if params.espirit_calibration_width > min(spatial_shape):
            raise ValueError('espirit_calibration_width exceeds the smallest encoded spatial dimension.')


def validate_motion_readout_count(params, readouts):
    """Validate motion-state/event counts when acquisition size is known."""
    if type(params.N_motion_states) is int and params.N_motion_states > readouts:
        raise ValueError('N_motion_states cannot exceed the number of acquired readouts.')
    if params.simulated_motion_type == 'rigid-per-readout' and params.num_motion_events > readouts:
        raise ValueError('num_motion_events cannot exceed the number of acquired readouts.')

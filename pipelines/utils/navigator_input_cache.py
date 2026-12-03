"""One-acquisition RAM reuse for sequential Siemens navigator comparisons."""
import copy
import gc
import json
from pathlib import Path

import torch

from src.preprocessing.real_data.RawDataCache import RawDataCache
from src.preprocessing.real_data.real_data_io import convert_siemens_to_ismrmrd


class NavigatorInputCache:
    """Retain decoded contrast inputs, and lease one conversion until file completion.

    This is an explicit, in-process comparison cache. Reconstruction preparation
    clones k-space before normalization; cached acquisition tensors stay unchanged.
    No image, motion, map, or prepared-data tensors are written by this cache.
    """

    def __init__(self, source, cache_root):
        self.source = Path(source).resolve()
        self.identity = RawDataCache.source_identity(self.source)
        self.raw_data_cache = RawDataCache(cache_root, remove_on_release=True)
        self._source_file = None
        self._loaders = {}

    @property
    def source_file(self):
        if self._source_file is None:
            self._source_file = Path(convert_siemens_to_ismrmrd(str(self.source), self.raw_data_cache)).resolve()
        return self._source_file

    def load(self, data):
        if RawDataCache.source_identity(self.source) != self.identity:
            raise ValueError('Source file changed while reusing decoded acquisition inputs.')
        if Path(data.filename).resolve() != self.source_file:
            raise ValueError('Input cache belongs to another converted acquisition.')
        params = data.params
        if params.data_type != 'ismrmrd-navigators' or params.data_dimension != '3D' or params.kspace_sampling_type != 'from-data' or params.simulated_motion_type != 'as-it-is':
            raise ValueError('Input reuse requires recorded 3D Siemens navigator data without simulated sampling/motion.')
        reader = data.input_loader._create_physiological_reader()
        key = json.dumps(dict(reader=reader.cache_parameters, device=str(data.runtime.t_device),
                              clock_drift=params.physio_clock_drift_seconds, allow_constant=params.N_motion_states == 1), sort_keys=True)
        if key not in self._loaders:
            data.load_input_data()
            if data.input_loader.kspace.device.type != 'cpu':
                raise ValueError('Decoded acquisition reuse requires CPU-owned k-space.')
            self._loaders[key] = copy.copy(data.input_loader)
            print(f'[input reuse] Retained decoded imaging set {params.navigator_imaging_set} in RAM for this file.', flush=True)
        else:
            fresh = data.input_loader
            loader = copy.copy(self._loaders[key])
            loader.params = params
            loader.navigator_reference = fresh.navigator_reference
            loader.raw_data_cache = fresh.raw_data_cache
            params.Nex = int(loader.kspace.shape[1])
            data.input_loader = loader
            print(f'[input reuse] Reusing decoded imaging set {params.navigator_imaging_set} from RAM; no repeated sample decoding or navigator registration.', flush=True)

    def close(self):
        self._loaders.clear()
        self.raw_data_cache.close()
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

"""Validate first-set single navigators and one-image MPRAGE export.

Run from the repository root: python validation_studies/navigator_motion_draft/validate_mprage_pipeline.py
"""
from contextlib import nullcontext
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ismrmrd
import numpy as np
import pydicom
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipelines.siemens_MPRAGE_navigators import run_pipeline
from src.preprocessing.real_data.ISMRMRDReader import ISMRMRDReader
from src.utils.ismrmrd_io import ReadOnlyDataset
from src.runtime.runtime_config import load_config

spec = importlib.util.spec_from_file_location('mp2rage_fixture', Path(__file__).with_name('validate_mosar_pipeline.py'))
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def write_fixture(path, *, triplets=False):
    """Keep one or three navigators per shot; single shots include central filler."""
    original = path.with_name('two_sets.mrd')
    fixture.write_fixture(original)
    with ReadOnlyDataset(original) as source:
        header = ismrmrd.xsd.CreateFromDocument(source.read_xml_header())
        header.encoding[0].encodingLimits.set.maximum = 0
        header.sequenceParameters.TI = [700.]
        header.sequenceParameters.flipAngle_deg = [4.]
        target = ismrmrd.Dataset(str(path), 'dataset', create_if_needed=True)
        try:
            target.write_xml_header(ismrmrd.xsd.ToXML(header))
            heads = source.read_acquisition_headers()
            selected = np.flatnonzero(heads['idx']['set'] == 0)
            for shot in range(12):
                block = selected[shot * 35:(shot + 1) * 35]
                indices = list(block) if triplets else [block[0], *block[3:34]]
                for position, index in enumerate(indices):
                    # Extra central readouts must not become navigators.
                    if not triplets and shot == 11 and position >= 30:
                        index = block[-1]
                    acquisition = source.read_acquisition(int(index))
                    acquisition.scan_counter = shot * len(indices) + position
                    acquisition.acquisition_time_stamp = 10000 + (shot * len(indices) + position) * 4
                    target.append_acquisition(acquisition)
        finally:
            target.close()


def validate_config():
    overrides = dict(navigator_type='mosar-mprage', navigator_set=0, navigator_imaging_set=0)
    for directions in ([0], [1], [2], [0, 2], [0, 1, 2]):
        params = load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT / 'config/reconstruction/rigid_3d.toml',
                             overrides={**overrides, 'navigator_directions': directions})
        assert params.navigator_directions == directions
    for invalid in ({'navigator_set': 1}, {'navigator_imaging_set': 1}, {'navigator_directions': []},
                    {'navigator_directions': [0, 0]}, {'navigator_directions': [3]}):
        try:
            load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT / 'config/reconstruction/rigid_3d.toml',
                        overrides={**overrides, 'navigator_directions': [0, 1, 2], **invalid})
        except ValueError as error:
            assert 'navigator' in str(error)
        else:
            raise AssertionError(f'Invalid MPRAGE config accepted: {invalid}')
    print('PASS: real load_config accepts MPRAGE navigator subsets/triplets and rejects invalid sets, empty/duplicate/out-of-range ordinals.')


def run_validation(*, without_navigators=False, reconstruction_overrides=None):
    torch.set_num_threads(2)
    validate_config()
    with TemporaryDirectory(prefix='grics-mprage-validation-') as directory:
        folder = Path(directory)
        mrd = folder / 'mprage.mrd'
        write_fixture(mrd)
        options = dict(read_navigators=True, navigator_type='mosar-mprage', navigator_set=0, imaging_set=0)
        raw = ISMRMRDReader(mrd, **options).read_data()
        assert len(raw['navigators']) == 12 and len(raw['time_seconds']) == 372
        assert all(record['counters']['set'] == 0 and record['direction_index'] == 0 for record in raw['navigators'])
        assert [record['acquisition_index'] for record in raw['navigators']] == list(range(0, 384, 32))
        # A later missing navigator must reject the entire cadence.
        with ReadOnlyDataset(mrd) as dataset:
            heads = dataset.read_acquisition_headers()
            limits = ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header()).encoding[0].encodingLimits
        bad = heads.copy()
        bad['idx']['kspace_encode_step_1'][5 * 32] = 0
        try:
            ISMRMRDReader(mrd, **options)._mosar_mprage_navigator_indices(bad, limits, 0)
        except ValueError as error:
            assert 'later shot' in str(error)
        else:
            raise AssertionError('Missing navigator must reject extraction')
        # A single MPRAGE set can carry three navigator ordinals per shot.
        triplets = folder / 'triplets.mrd'
        fixture.write_fixture(triplets)
        with ReadOnlyDataset(triplets) as dataset:
            triplet_heads = dataset.read_acquisition_headers()
            limits = ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header()).encoding[0].encodingLimits
        selected = triplet_heads[triplet_heads['idx']['set'] == 0].copy()
        reader = ISMRMRDReader(triplets, **options)
        extracted = reader._mosar_mprage_navigator_indices(selected, limits, 0)
        assert list(extracted) == [shot * 35 + direction for shot in range(12) for direction in range(3)]
        assert list(extracted.values()) == [(shot, direction) for shot in range(12) for direction in range(3)]
        for case in ('missing', 'incomplete', 'shape'):
            bad = selected.copy()
            if case == 'missing':
                bad['idx']['kspace_encode_step_1'][5 * 35 + 1] = 0
            elif case == 'incomplete':
                bad = bad[:-1]
            else:
                bad['number_of_samples'][5 * 35 + 2] += 1
            try:
                reader._mosar_mprage_navigator_indices(bad, limits, 0)
            except ValueError:
                pass
            else:
                raise AssertionError(f'Malformed triplet layout accepted: {case}')
        raw_file = folder / 'mprage.dat'
        raw_file.write_bytes(struct.pack('<II', 2933312, 6))
        triplet_source = folder / 'triplet_source' / 'mprage.mrd'
        triplet_source.parent.mkdir()
        write_fixture(triplet_source, triplets=True)
        source_mrd = mrd
        converted = []
        subprocess_run = subprocess.run

        def convert(command, **kwargs):
            if '-z' not in command:
                return subprocess_run(command, **kwargs)
            output = Path(command[command.index('-o') + 1])
            shutil.copyfile(source_mrd, output)
            converted.append(output)

        overrides = dict(cache_root=str(folder / 'cache'), save_debug_plots=False, print_to_console=False, verbose=False,
                         ResolutionLevels=[.5, 1.], GN_iterations_per_level=[2, 2], N_motion_states=2,
                         max_iter_recon=3, max_iter_motion=1, cg_reg_scale_num_probes=1,
                         espirit_calibration_width=4, espirit_kernel_width=2, espirit_max_iter=5, save_reconstruction_tensors=True)
        overrides.update(reconstruction_overrides or {})
        for directions, no_motion_correction in (([0], False), ([0], True), ([0, 1, 2], False), ([0, 1, 2], True)):
            source_mrd = triplet_source if len(directions) == 3 else mrd
            output = ('without_motion' if no_motion_correction else 'with_motion') + ('_triplets' if len(directions) == 3 else '')
            reuse = patch('src.preprocessing.CoilSensitivityCalculator.CoilSensitivityCalculator.calculate', side_effect=AssertionError('Saved acquisition maps must be reused')) if len(directions) == 3 and no_motion_correction else nullcontext()
            with patch('src.preprocessing.real_data.real_data_io.subprocess.run', side_effect=convert), reuse:
                result = run_pipeline(raw_file, output_root=folder / output,
                                      reconstruction_config=ROOT / 'config/reconstruction/rigid_3d.toml', device='cpu',
                                      overrides={**overrides, 'navigator_directions': directions}, no_motion_correction=no_motion_correction, without_navigators=without_navigators,
                                      coil_maps_file=folder / 'shared_maps.pt' if len(directions) == 3 else None)
            assert set(result['contrasts']) == {'mprage'} and set(result['dicom_series']) == {'mprage'}
            assert result['combined_image'] is None
            contrast = result['contrasts']['mprage']
            assert contrast['params'].navigator_set == 0 and contrast['params'].navigator_directions == directions
            assert torch.isfinite(contrast['image']).all()
            if no_motion_correction:
                assert not torch.count_nonzero(contrast['motion'])
            manifest = json.loads(result['manifest_file'].read_text())
            assert manifest['navigator_set'] == 0 and manifest['acquisition_type'] == 'MPRAGE'
            assert 'combination' not in manifest
            files = result['dicom_series']['mprage']['files']
            assert len(files) == 4
            datasets = [pydicom.dcmread(file) for file in files]
            assert len({item.SeriesInstanceUID for item in datasets}) == 1
            assert float(datasets[0].InversionTime) == 700.
            assert ('NO MOCO' in datasets[0].SeriesDescription) == no_motion_correction
        assert len(converted) == 4 and not any(path.exists() for path in converted)
    print('PASS: first-set cadence, central filler retained, malformed cadence rejected, single/triplet corrected/uncorrected multi-resolution MPRAGE through load_config, one image/DICOM series, and temporary conversion cleanup.')


if __name__ == '__main__':
    run_validation()

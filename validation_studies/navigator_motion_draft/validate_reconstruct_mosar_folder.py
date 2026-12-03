"""Validate batch resume, subject grouping, copy checks, and isolated failure handling.

Run with openpyxl installed: python validation_studies/navigator_motion_draft/validate_reconstruct_mosar_folder.py
"""
import importlib.util
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from openpyxl import load_workbook
import ismrmrd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipelines import reconstruct_mosar_folder as batch
from src.preprocessing.real_data.ISMRMRDReader import ISMRMRDReader
from src.utils.ismrmrd_io import ReadOnlyDataset


def write_raw(path, kind, *, vd=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f'<ParamString."tProtocolName"> {{ "ns_{kind.lower()}_test" }}'.encode()
    header = struct.pack('<II', 10016, 1) + header
    header += b'\0' * (10016 - len(header))
    measurement = header + b'payload'
    if vd:
        directory = struct.pack('<II', 0, 2)
        directory += struct.pack('<IIQQ', 1, 1, 512, len(measurement)) + b'\0' * 128
        directory += struct.pack('<IIQQ', 2, 2, 512, len(measurement)) + b'\0' * 128
        path.write_bytes(directory + b'\0' * (512 - len(directory)) + measurement)
    else:
        path.write_bytes(measurement)


def validate_headers(folder):
    for vd in (False, True):
        for kind in ('MPRAGE', 'MP2RAGE'):
            path = folder / f'{kind}_{vd}.dat'
            write_raw(path, kind, vd=vd)
            assert batch.read_sequence_type(path) == kind
    truncated = folder / 'MP2RAGE_True.dat'
    truncated.write_bytes(truncated.read_bytes()[:-2])
    try:
        batch.read_sequence_type(truncated)
    except ValueError:
        pass
    else:
        raise AssertionError('Truncated declared VD measurement accepted')
    unknown = folder / 'mp2rage_filename.dat'
    write_raw(unknown, 'unknown')
    try:
        batch.read_sequence_type(unknown)
    except ValueError:
        pass
    else:
        raise AssertionError('Filename was used to guess an unknown sequence')
    print('PASS: VB/VD raw header classification, truncated measurement rejection, and no filename guessing.')


def validate_resume(folder):
    root, output = folder / 'data', folder / 'output'
    first, second = root / 'subject1/a.dat', root / 'subject1/b.DAT'
    write_raw(first, 'MPRAGE')
    write_raw(second, 'MP2RAGE')
    args = SimpleNamespace(data_root=root, output_root=output, workbook=None, modes=list(batch.MODES[:4]), coil_sensitivity_config=None, espirit_eigenvalue_crop=None, device='cpu', dry_run=False)
    launches = []
    fail_once = [True]
    def probe(path, kind, cache):
        return [0] if kind == 'MPRAGE' else [0, 1, 2]
    def worker(command, **kwargs):
        job = json.loads(Path(command[-1]).read_text())
        launches.append((Path(job['source']).name, job['mode']))
        if job['mode'] == 'rigid_fourier' and Path(job['source']) == first and fail_once[0]:
            fail_once[0] = False
            return SimpleNamespace(returncode=1)
        manifest = Path(job['result_file']).with_name('export.json')
        names = ('mprage',) if job['kind'] == 'MPRAGE' else ('inv1', 'inv2', 'combined', 'inv1_phase', 'inv2_phase')
        dicom = manifest.with_suffix('.dcm')
        dicom.write_bytes(b'mock export; real DICOM checks live in pipeline validation')
        manifest.write_text(json.dumps({'dicom_series': {name: {'files': [str(dicom)]} for name in names}}))
        Path(job['result_file']).write_text(json.dumps({'manifest': str(manifest), 'device': job['device']}))
        return SimpleNamespace(returncode=0)
    workbook = output / 'progress.xlsx'
    with patch.object(batch, 'probe_navigators', side_effect=probe), patch.object(batch, 'run_reconstruction', side_effect=worker):
        batch.run_batch(args)
        assert len(launches) == 8  # Other modes continue after a failure.
        book = load_workbook(workbook)
        assert book.sheetnames == ['Acquisitions', 'Attempts']
        assert book.active.title == 'Acquisitions'
        rows = [dict(zip(batch.DETAIL_COLUMNS, row)) for row in book['Acquisitions'].iter_rows(min_row=2, values_only=True)]
        assert len(rows) == 2 and {row['subject'] for row in rows} == {'subject1'}
        assert [row['dicom_file_index'] for row in rows] == [1, 2]
        assert [(row['acquisition_type'], row['navigators_per_group']) for row in rows] == [('MPRAGE', 1), ('MP2RAGE', 3)]
        assert not rows[0]['rigid_fourier'] and rows[1]['rigid_fourier']
        batch.run_batch(args)
        assert launches[8:] == [('a.dat', 'rigid_fourier')]
        count = len(launches)
        batch.run_batch(args)
        assert len(launches) == count
        # Phase migration invalidates only completed MP2RAGE methods missing phase exports.
        ledger = batch.ProgressWorkbook(workbook, root)
        mp2_manifest = Path(rows[1]['no_moco'])
        saved_manifest = mp2_manifest.read_text()
        report = json.loads(saved_manifest)
        del report['dicom_series']['inv1_phase']
        mp2_manifest.write_text(json.dumps(report))
        assert ledger.pending(root / rows[0]['acquisition'], ['no_moco']) == []
        assert ledger.pending(root / rows[1]['acquisition'], ['no_moco']) == ['no_moco']
        mp2_manifest.write_text(saved_manifest)
        # A removed/blank subject summary can no longer invalidate completed cells.
        book = load_workbook(workbook)
        book.create_sheet('Subjects').append(('subject',))
        book.save(workbook)
        batch.run_batch(args)
        assert len(launches) == count
        assert load_workbook(workbook).sheetnames == ['Acquisitions', 'Attempts']
        # Clearing a detail/method cell reruns just one acquisition.
        book = load_workbook(workbook)
        book['Acquisitions'].cell(2, batch.DETAIL_COLUMNS.index('no_moco') + 1).value = None
        book.save(workbook)
        batch.run_batch(args)
        assert launches[count:] == [('a.dat', 'no_moco')]
        count = len(launches)
        book = load_workbook(workbook)
        book['Acquisitions'].delete_rows(2)
        book.save(workbook)
        batch.run_batch(args)
        assert len(launches) == count + 4
        assert {name for name, _ in launches[count:]} == {'a.dat'}
        count = len(launches)
        first.write_bytes(first.read_bytes() + b'changed')
        batch.run_batch(args)
        assert len(launches) == count  # Excel alone controls completion, even if the source changed.
        count = len(launches)
        third = root / 'subject2/c.dat'
        write_raw(third, 'MPRAGE')
        batch.run_batch(args)
        assert len(launches) == count + 4  # A new subject starts immediately.
        count = len(launches)
        before = workbook.read_bytes()
        args.dry_run = True
        batch.run_batch(args)
        assert len(launches) == count and workbook.read_bytes() == before
        args.dry_run = False
        args.modes = list(batch.DEFAULT_MODES)
        batch.run_batch(args)
        assert {mode for _, mode in launches[count:]} == {'rigid_linear_without_navigators', 'rigid_fourier_without_navigators'}
        completed = len(launches)
        batch.run_batch(args)
        assert len(launches) == completed
        args.data_root = first
        args.output_root = folder / 'single_file_output'
        args.modes = ['no_moco']
        before = len(launches)
        batch.run_batch(args)
        assert launches[before:] == [('a.dat', 'no_moco')]
    print('PASS: one-file input does not reconstruct neighboring files.')
    print('PASS: requested comparison cases have independent completion cells and reruns skip completed cases.')
    print('PASS: one row per acquisition, partial failure/retry, successful skips, single-cell/row deletion, Excel-only completion, immediate new-subject processing, and read-only dry run.')


def validate_workbook_extension(folder):
    from openpyxl import Workbook
    path = folder / 'previous_columns.xlsx'
    book = Workbook()
    sheet = book.active
    sheet.title = 'Acquisitions'
    sheet.append(batch.DETAIL_COLUMNS[:-2])
    sheet.append(('subject', 'subject/a.dat', 'MPRAGE', 1, '100', '200', None, None, None, 'original_manifest.json'))
    book.create_sheet('Attempts').append(batch.ATTEMPT_COLUMNS)
    book.save(path)
    progress = batch.ProgressWorkbook(path, folder)
    record = progress.records['subject/a.dat']
    assert record['non_rigid'] == 'original_manifest.json'
    assert record['rigid_linear_without_navigators'] is None
    assert record['rigid_fourier_without_navigators'] is None
    progress.save()
    print('PASS: new case columns are added without changing existing completion cells.')


def validate_worker_settings(folder):
    job_path = folder / 'job.json'
    manifest = folder / 'manifest.json'
    for kind in ('MPRAGE', 'MP2RAGE'):
        module = 'pipelines.siemens_MPRAGE_navigators' if kind == 'MPRAGE' else 'pipelines.siemens_MP2RAGE_navigators'
        for mode in batch.MODES:
            job_path.write_text(json.dumps(dict(kind=kind, source='source.dat', mode=mode, directions=[0, 1, 2], cache_root=str(folder), output_root=str(folder), device='cpu', result_file=str(folder / 'result.json'),
                                                coil_sensitivity_config='espirit', espirit_eigenvalue_crop=.7, dicom_file_index=2)))
            with patch(f'{module}.run_pipeline', return_value={'manifest_file': manifest, 'run_folder': folder, 'contrasts': {'image': {'params': SimpleNamespace(runtime_device='cpu')}}}) as run:
                batch.run_worker(job_path)
            kwargs = run.call_args.kwargs
            assert kwargs['overrides']['coil_sensitivity_config'] == 'espirit'
            assert kwargs['overrides']['espirit_eigenvalue_crop'] == .7
            assert kwargs['dicom_file_index'] == 2
            assert kwargs['coil_maps_file'] is None
            assert kwargs['without_navigators'] == mode.endswith('_without_navigators')
            assert kwargs['overrides']['navigator_signal_source'] == 'navigator'
            assert kwargs['no_motion_correction'] == (mode == 'no_moco')
            assert kwargs['overrides']['navigator_directions'] == [0, 1, 2]
            if mode in ('rigid_fourier', 'rigid_fourier_without_navigators'):
                assert kwargs['overrides']['rigid_interpolation'] == 'fourier' and kwargs['overrides']['warp_backend'] == 'sparse'
    print('PASS: both pipeline routes and all six worker configurations; only the two explicit rigid cases replace navigator signals.')


def validate_cpu_fallback(folder):
    root, output = folder / 'fallback_data', folder / 'fallback_output'
    first, second = root / 'subject/a.dat', root / 'subject/b.dat'
    write_raw(first, 'MPRAGE')
    write_raw(second, 'MPRAGE')
    args = SimpleNamespace(data_root=root, output_root=output, workbook=None, modes=list(batch.MODES[:4]), coil_sensitivity_config=None, espirit_eigenvalue_crop=None, device='gpu', dry_run=False)
    launches = []
    def worker(command, **kwargs):
        job = json.loads(Path(command[-1]).read_text())
        name, mode, device = Path(job['source']).name, job['mode'], job['device']
        launches.append((name, mode, device))
        result = Path(job['result_file'])
        if name == 'a.dat':
            if device == 'gpu' and mode in ('no_moco', 'rigid_linear'):
                result.write_text(json.dumps({'gpu_failure': True, 'error': 'CUDA out of memory', 'device': device}))
                return SimpleNamespace(returncode=1)
            if mode == 'rigid_linear':
                result.write_text(json.dumps({'gpu_failure': False, 'error': 'CPU allocation failed', 'device': device}))
                return SimpleNamespace(returncode=1)
            if mode == 'rigid_fourier':
                result.write_text(json.dumps({'gpu_failure': False, 'error': 'Invalid input data', 'device': device}))
                return SimpleNamespace(returncode=1)
            if mode == 'non_rigid':
                return SimpleNamespace(returncode=-9)  # Unknown killed process: no guessed fallback.
        manifest = result.with_name('export.json')
        dicom = result.with_suffix('.dcm')
        dicom.write_bytes(b'mock DICOM')
        manifest.write_text(json.dumps({'dicom_series': {'mprage': {'files': [str(dicom)]}}}))
        result.write_text(json.dumps({'manifest': str(manifest), 'device': device}))
        return SimpleNamespace(returncode=0)
    with patch.object(batch, 'probe_navigators', return_value=[0]), patch.object(batch, 'run_reconstruction', side_effect=worker):
        batch.run_batch(args)
    assert launches[:6] == [('a.dat', 'no_moco', 'gpu'), ('a.dat', 'no_moco', 'cpu'), ('a.dat', 'rigid_linear', 'gpu'), ('a.dat', 'rigid_linear', 'cpu'), ('a.dat', 'rigid_fourier', 'gpu'), ('a.dat', 'non_rigid', 'gpu')]
    assert launches[6:] == [('b.dat', mode, 'gpu') for mode in args.modes]
    book = load_workbook(output / 'progress.xlsx')
    rows = [dict(zip(batch.DETAIL_COLUMNS, row)) for row in book['Acquisitions'].iter_rows(min_row=2, values_only=True)]
    assert rows[0]['no_moco'] and all(not rows[0][mode] for mode in batch.MODES[1:])
    attempts = [dict(zip(batch.ATTEMPT_COLUMNS, row)) for row in book['Attempts'].iter_rows(min_row=2, values_only=True)]
    assert sum(row['status'] == 'retrying_cpu' for row in attempts) == 2
    assert any(row['status'] == 'complete' and 'device=cpu' in row['message'] for row in attempts)
    assert all(Path(row['log_file']).is_file() for row in attempts)
    assert batch.is_gpu_failure(MemoryError('encoding: insufficient GPU workspace for one FFT coil'))
    assert not batch.is_gpu_failure(ValueError('Invalid navigator layout'))
    job_path = folder / 'failed_worker.json'
    result_file = folder / 'failed_worker_result.json'
    job_path.write_text(json.dumps(dict(kind='MPRAGE', source='source.dat', mode='no_moco', directions=[0], cache_root=str(folder), output_root=str(folder), device='gpu', result_file=str(result_file), without_navigators=False)))
    with patch('pipelines.siemens_MPRAGE_navigators.run_pipeline', side_effect=RuntimeError('CUDA out of memory')):
        try:
            batch.run_worker(job_path)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Worker must propagate the failed reconstruction')
    assert json.loads(result_file.read_text())['gpu_failure'] is True
    print('PASS: explicit GPU-to-CPU fallback, CPU failure/invalid input/unknown exit handling, per-device logs and Excel history, successful marking, and continuation on GPU for later cases.')


def validate_fixed_outputs(folder):
    from src.runtime.output_layout import RunOutputs, fixed_run_directory

    output_root = folder / 'fixed_method'
    output_root.mkdir()
    sentinel = output_root / 'batch_gpu.log'
    sentinel.write_text('keep this log')
    with fixed_run_directory('current'):
        params = SimpleNamespace(output_root=str(folder), workflow_label='fixed_method', data_dimension='3D')
        output = RunOutputs(params)
        first = output.root
        (first / 'stale.dcm').write_text('previous attempt')
        try:
            batch.clear_previous_output(output_root)
        except RuntimeError as error:
            assert 'active reconstruction' in str(error)
        else:
            raise AssertionError('An active output directory was removed')
        output.close()
        batch.clear_previous_output(output_root)
        second = RunOutputs(SimpleNamespace(output_root=str(folder), workflow_label='fixed_method', data_dimension='3D'))
        assert second.root == first and not (second.root / 'stale.dcm').exists()
        second.close()
    assert sentinel.read_text() == 'keep this log'
    regular = RunOutputs(SimpleNamespace(output_root=str(folder), workflow_label='normal_pipeline', data_dimension='3D'))
    assert regular.root.name != 'current'
    regular.close()
    print('PASS: fixed result directory replaces only its previous output, active run locks are respected, and the naming scope resets correctly.')


def validate_single_mp2rage(folder):
    spec = importlib.util.spec_from_file_location('fixture', Path(__file__).with_name('validate_mosar_pipeline.py'))
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    original, single = folder / 'triplets.mrd', folder / 'single.mrd'
    fixture.write_fixture(original)
    with ReadOnlyDataset(original) as source:
        target = ismrmrd.Dataset(str(single), 'dataset', create_if_needed=True)
        try:
            header = ismrmrd.xsd.CreateFromDocument(source.read_xml_header())
            header.acquisitionSystemInformation = ismrmrd.xsd.acquisitionSystemInformationType(systemVendor='SIEMENS')
            header.encoding[0].encodingLimits.kspace_encoding_step_2.center = 1
            target.write_xml_header(ismrmrd.xsd.ToXML(header))
            for index in range(source.number_of_acquisitions()):
                if index % 35 not in (1, 2):
                    acquisition = source.read_acquisition(index)
                    acquisition.idx.user[5], acquisition.idx.user[6] = 4, 2
                    target.append_acquisition(acquisition)
        finally:
            target.close()
    raw = ISMRMRDReader(single, read_navigators=True, navigator_type='mosar', navigator_set=1, imaging_set=0).read_data()
    assert len(raw['navigators']) == 12 and len(raw['time_seconds']) == 384
    assert {record['direction_index'] for record in raw['navigators']} == {0}
    with patch('src.preprocessing.real_data.real_data_io.convert_siemens_to_ismrmrd', return_value=str(single)):
        assert batch.probe_navigators(folder / 'raw.dat', 'MP2RAGE', None) == [0]
    print('PASS: single-navigator MP2RAGE extraction, imaging exclusion, and folder probing use corrected Siemens centres.')


if __name__ == '__main__':
    with TemporaryDirectory(prefix='mosar-batch-validation-') as directory:
        folder = Path(directory)
        validate_headers(folder)
        validate_resume(folder)
        validate_workbook_extension(folder)
        validate_worker_settings(folder)
        validate_cpu_fallback(folder)
        validate_fixed_outputs(folder)
        validate_single_mp2rage(folder)

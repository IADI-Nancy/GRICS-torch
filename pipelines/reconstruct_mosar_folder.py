#!/usr/bin/env python
"""Batch Siemens navigator reconstructions, with an Excel resume ledger with one row per acquisition."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODES = ('no_moco', 'rigid_linear', 'rigid_fourier', 'non_rigid', 'rigid_linear_without_navigators', 'rigid_fourier_without_navigators')
DEFAULT_MODES = ('non_rigid', 'rigid_linear_without_navigators', 'rigid_fourier_without_navigators')
DETAIL_COLUMNS = ('subject', 'acquisition', 'acquisition_type', 'navigators_per_group', 'size_bytes', 'mtime_ns', *MODES, 'dicom_file_index')
ATTEMPT_COLUMNS = ('time_utc', 'subject', 'acquisition', 'mode', 'status', 'message', 'log_file')


def source_stamp(path):
    stat = path.stat()
    return str(stat.st_size), str(stat.st_mtime_ns)


def read_sequence_type(path):
    """Read the last Siemens measurement's header, without reading sample payloads."""
    size = path.stat().st_size
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('Incomplete Siemens file header.')
        first, count = struct.unpack('<II', prefix)
        offset = 0
        if first < 10000 and 1 <= count <= 64:
            # VD/VE measurement directory: uint32 ids, uint64 offset/length,
            # then 64-byte patient and protocol labels per 152-byte entry.
            stream.seek(8 + (count - 1) * 152)
            entry = stream.read(152)
            if len(entry) != 152:
                raise ValueError('Incomplete Siemens measurement directory.')
            _, _, offset, length = struct.unpack('<IIQQ', entry[:24])
            if offset + length > size:
                raise ValueError('Last Siemens measurement extends beyond the file; copying may be incomplete.')
        stream.seek(offset)
        raw_length = stream.read(4)
        if len(raw_length) != 4:
            raise ValueError('Missing Siemens measurement header.')
        header_length = struct.unpack('<I', raw_length)[0]
        if header_length < 8 or offset + header_length > size:
            raise ValueError('Incomplete Siemens measurement header.')
        header = stream.read(header_length - 4).decode('latin1')
    # The custom sequence executable is shared by MPRAGE and MP2RAGE. Use
    # protocol fields, never the input filename, to distinguish the contrasts.
    protocols = re.findall(r'<ParamString\."tProtocolName">\s*\{\s*"([^"]*)"', header)
    protocols += re.findall(r'\btProtocolName\s*=\s*"([^"]*)"', header)
    kinds = set()
    for protocol in protocols:
        name = protocol.lower()
        if 'mp2rage' in name:
            kinds.add('MP2RAGE')
        elif 'mprage' in name:
            kinds.add('MPRAGE')
    if len(kinds) != 1:
        raise ValueError(f'Raw protocol name does not unambiguously identify MPRAGE/MP2RAGE: {protocols!r}')
    return kinds.pop()


class ProgressWorkbook:
    """Each acquisition/method cell alone determines whether that case is complete."""
    def __init__(self, path, data_root):
        try:
            from openpyxl import Workbook, load_workbook
        except ImportError as error:
            raise RuntimeError('Excel tracking requires openpyxl: python -m pip install openpyxl==3.1.5') from error
        self.path = path
        self.data_root = data_root
        self.book = load_workbook(path) if path.exists() else Workbook()
        if not path.exists():
            self.book.remove(self.book.active)
        if 'Subjects' in self.book.sheetnames:
            self.book.remove(self.book['Subjects'])
            print('[batch] Removed the subject summary; acquisition/method cells alone now control retries.', flush=True)
        for name, columns in (('Acquisitions', DETAIL_COLUMNS), ('Attempts', ATTEMPT_COLUMNS)):
            sheet = self.book[name] if name in self.book.sheetnames else self.book.create_sheet(name)
            if sheet.max_row == 1 and sheet.cell(1, 1).value is None:
                for column, value in enumerate(columns, 1):
                    sheet.cell(1, column, value)
            existing = tuple(cell.value for cell in sheet[1])
            if name == 'Acquisitions' and existing == columns[:len(existing)] and len(existing) < len(columns):
                for column, value in enumerate(columns[len(existing):], len(existing) + 1):
                    sheet.cell(1, column, value)
                print('[batch] Added missing progress columns; existing completion entries are preserved.', flush=True)
            elif existing != columns:
                raise ValueError(f'Unexpected columns in Excel worksheet {name}; keep its header row unchanged.')
            sheet.freeze_panes = 'A2'
        self.book.active = self.book.sheetnames.index('Acquisitions')
        self.records = {}
        for row in self.book['Acquisitions'].iter_rows(min_row=2, values_only=True):
            record = dict(zip(DETAIL_COLUMNS, row))
            if not record['acquisition']:
                continue
            if record['acquisition'] in self.records:
                raise ValueError(f'Duplicate acquisition row: {record["acquisition"]}')
            self.records[record['acquisition']] = record

    def identity(self, path):
        relative = path.relative_to(self.data_root)
        return str(relative), str(relative.parent)

    def assign_file_indices(self, files):
        for path in files:
            self.record(path)
        used = {}
        for record in self.records.values():
            index = record['dicom_file_index']
            if index is None:
                continue
            subject_indices = used.setdefault(record['subject'], set())
            if type(index) is not int or index < 1 or index in subject_indices:
                raise ValueError(f'Invalid or duplicate DICOM file index for subject {record["subject"]}: {index}')
            subject_indices.add(index)
        for acquisition in sorted(self.records):
            record = self.records[acquisition]
            if record['dicom_file_index'] is None:
                subject_indices = used.setdefault(record['subject'], set())
                index = max(subject_indices, default=0) + 1
                record['dicom_file_index'] = index
                subject_indices.add(index)

    def record(self, path):
        relative, subject = self.identity(path)
        size, mtime = source_stamp(path)
        previous = self.records.get(relative)
        if previous is None:
            previous = dict.fromkeys(DETAIL_COLUMNS)
            previous.update(subject=subject, acquisition=relative, size_bytes=size, mtime_ns=mtime)
            self.records[relative] = previous
        return previous

    def pending(self, path, modes):
        record = self.record(path)
        pending = [mode for mode in modes if not record[mode]]
        completed = [mode for mode in modes if record[mode]]
        if completed and (record['acquisition_type'] or read_sequence_type(path)) == 'MP2RAGE':
            for mode in completed:
                try:
                    manifest = json.loads(Path(record[mode]).read_text())
                    series = manifest['dicom_series']
                    phases_ready = all(series.get(name, {}).get('files') and all(Path(file).is_file() and Path(file).stat().st_size > 0 for file in series[name]['files']) for name in ('inv1_phase', 'inv2_phase'))
                except (OSError, ValueError, KeyError, TypeError):
                    phases_ready = False
                if not phases_ready:
                    print(f'[batch] MP2RAGE phase export missing: {path.name}, {mode}; reconstruction will be rerun to save magnitude and phase DICOMs.', flush=True)
                    pending.append(mode)
        return [mode for mode in modes if mode in pending]

    def attempt(self, path, mode, status, message='', log_file=''):
        relative, subject = self.identity(path)
        self.book['Attempts'].append((datetime.now(timezone.utc).isoformat(), subject, relative, mode, status, message, str(log_file)))
        self.save()

    def save(self):
        # Update the same workbook atomically after each outcome. Edit it between runs.
        details = self.book['Acquisitions']
        details.delete_rows(2, details.max_row)
        for key in sorted(self.records):
            details.append([self.records[key].get(column) for column in DETAIL_COLUMNS])
        from openpyxl.styles import Alignment, Font
        from openpyxl.utils import get_column_letter

        for sheet in self.book.worksheets:
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True)
                name = cell.value
                width = 65 if name in ('acquisition', 'acquisitions', 'message', 'log_file') else 26
                if name in MODES and sheet.title == 'Acquisitions':
                    width = 55
                sheet.column_dimensions[get_column_letter(cell.column)].width = width
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical='top', wrap_text=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f'.{self.path.stem}.tmp.xlsx')
        try:
            self.book.save(temporary)
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


def probe_navigators(path, kind, cache):
    """Lease one conversion for all modes and validate the source navigator layout."""
    import ismrmrd
    from src.preprocessing.real_data.ISMRMRDReader import ISMRMRDReader
    from src.preprocessing.real_data.real_data_io import convert_siemens_to_ismrmrd
    from src.utils.ismrmrd_io import ReadOnlyDataset
    from pipelines.utils.siemens_navigators import _validate_acquisition_sets

    converted = convert_siemens_to_ismrmrd(path, cache)
    _validate_acquisition_sets(converted, kind == 'MPRAGE')
    with ReadOnlyDataset(converted) as dataset:
        heads = dataset.read_acquisition_headers()
        header = ismrmrd.xsd.CreateFromDocument(dataset.read_xml_header())
    ISMRMRDReader._correct_siemens_encoding_centres(header, heads)
    limits = header.encoding[0].encodingLimits
    single = kind == 'MPRAGE'
    reader = ISMRMRDReader(converted, read_navigators=True, navigator_type='mosar-mprage' if single else 'mosar', navigator_set=0 if single else 1)
    indices = (reader._mosar_mprage_navigator_indices(heads, limits, 0) if single else reader._mosar_navigator_indices(heads, limits, 1))
    directions = sorted({direction for _, direction in indices.values()})
    if directions not in ([0], [0, 1, 2]):
        raise ValueError(f'Unsupported navigator ordinals: {directions}')
    if not single:
        imaging_indices = reader._mosar_navigator_indices(heads, limits, 0)
        if sorted({direction for _, direction in imaging_indices.values()}) != directions:
            raise ValueError('MP2RAGE sets must have matching navigator group widths.')
    return directions


def reconstruction_settings(mode):
    if mode not in MODES:
        raise ValueError(f'Unknown reconstruction mode: {mode}')
    base_mode = mode.removesuffix('_without_navigators')
    config = 'config/reconstruction/nonrigid_3d_mosar.toml' if base_mode == 'non_rigid' else 'config/reconstruction/rigid_3d_mosar.toml'
    overrides = {'navigator_signal_source': 'navigator'}
    if base_mode != 'non_rigid':
        overrides.update(rigid_interpolation='fourier' if base_mode == 'rigid_fourier' else 'linear', warp_backend='sparse' if base_mode == 'rigid_fourier' else 'gather')
    return config, overrides


def is_gpu_failure(error):
    """Recognize GPU-specific exceptions without retrying invalid data/configuration."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        message = f'{type(error).__name__}: {error}'.lower()
        if any(name in message for name in ('cuda', 'cufft', 'cublas', 'cusparse', 'cudnn', 'insufficient gpu workspace')):
            return True
        error = error.__cause__ or error.__context__
    return False


def clear_previous_output(output_root):
    """Replace only this acquisition/method's fixed result, after checking its run lock."""
    folder = Path(output_root) / 'current'
    if folder.exists():
        with (folder / '.run.lock').open('a+b') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'Cannot replace active reconstruction output: {folder}') from error
            shutil.rmtree(folder)


def run_worker(job_path):
    job = json.loads(job_path.read_text())
    if job['kind'] == 'MPRAGE':
        from pipelines.siemens_MPRAGE_navigators import run_pipeline
    else:
        from pipelines.siemens_MP2RAGE_navigators import run_pipeline
    config, overrides = reconstruction_settings(job['mode'])
    if job.get('coil_sensitivity_config') is not None:
        overrides['coil_sensitivity_config'] = job['coil_sensitivity_config']
    if job.get('espirit_eigenvalue_crop') is not None:
        overrides['espirit_eigenvalue_crop'] = job['espirit_eigenvalue_crop']
    if job.get('coil_sensitivity_config') == 'espirit':
        print('[csm] ESPIRiT map saving disabled: calculating maps in memory for this reconstruction; maps are shared between MP2RAGE contrasts.', flush=True)
    overrides.update(navigator_directions=job['directions'], cache_root=job['cache_root'], remove_temporary_data_after_run=True, cache_preprocessed_data=False)
    from src.runtime.output_layout import fixed_run_directory

    result_file = Path(job['result_file'])
    try:
        clear_previous_output(job['output_root'])
        with fixed_run_directory('current'):
            result = run_pipeline(job['source'], output_root=job['output_root'], device=job['device'], reconstruction_config=config,
                                  overrides=overrides, no_motion_correction=job['mode'] == 'no_moco', coil_maps_file=None, without_navigators=job['mode'].endswith('_without_navigators'), dicom_file_index=job['dicom_file_index'])
    except Exception as error:
        result_file.write_text(json.dumps({'gpu_failure': job['device'] == 'gpu' and is_gpu_failure(error), 'error': f'{type(error).__name__}: {error}', 'device': job['device']}))
        raise
    device = next(iter(result['contrasts'].values()))['params'].runtime_device
    result_file.write_text(json.dumps({'manifest': str(result['manifest_file'].resolve()), 'run_folder': str(result['run_folder'].resolve()), 'device': device}))


def validate_export(result_file, kind):
    result = json.loads(result_file.read_text())
    manifest_file = Path(result['manifest'])
    manifest = json.loads(manifest_file.read_text())
    expected = {'mprage'} if kind == 'MPRAGE' else {'inv1', 'inv2', 'combined', 'inv1_phase', 'inv2_phase'}
    if set(manifest['dicom_series']) != expected:
        raise ValueError('Export manifest does not contain all expected DICOM series.')
    for series in manifest['dicom_series'].values():
        if not series['files'] or any(not Path(name).is_file() or Path(name).stat().st_size == 0 for name in series['files']):
            raise ValueError('DICOM export is missing or empty.')
    return str(manifest_file)


def run_reconstruction(command, **kwargs):
    # A separate session lets cancellation reach converters started by the worker too.
    with subprocess.Popen(command, start_new_session=True, **kwargs) as process:
        try:
            process.wait()
        except KeyboardInterrupt:
            print(f'[batch] Interrupted; stopping worker {process.pid} and its subprocesses.', flush=True)
            previous_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                for stop_signal in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(process.pid, stop_signal)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        print(f'[batch] Worker has not stopped after {stop_signal.name}; escalating cancellation.', flush=True)
                process.wait()
            finally:
                signal.signal(signal.SIGINT, previous_handler)
            raise
    return process


def run_batch(args):
    from src.preprocessing.real_data.RawDataCache import RawDataCache

    input_path = args.data_root.expanduser().resolve()
    input_file = input_path if input_path.is_file() else None
    if input_file is not None and input_file.suffix.lower() != '.dat':
        raise ValueError(f'Expected a Siemens .dat input: {input_file}')
    data_root = input_file.parent if input_file is not None else input_path
    if not data_root.is_dir():
        raise NotADirectoryError(data_root)
    output_root = args.output_root.expanduser().resolve()
    workbook = (args.workbook or output_root / 'progress.xlsx').expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    workbook.parent.mkdir(parents=True, exist_ok=True)
    with workbook.with_suffix('.xlsx.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = [input_file] if input_file is not None else sorted(path for path in data_root.rglob('*') if path.is_file() and path.suffix.lower() == '.dat')
        print(f'[batch] {"Loading" if workbook.exists() else "Creating"} progress workbook: {workbook}', flush=True)
        progress = ProgressWorkbook(workbook, data_root)
        progress.assign_file_indices(files)
        if not args.dry_run:
            progress.save()
        pending_files = []
        for path in files:
            try:
                if progress.pending(path, args.modes):
                    pending_files.append(path)
                else:
                    print(f'[batch] Already complete: {path}', flush=True)
            except OSError as error:
                print(f'[batch] Cannot stat {path}: {error}', flush=True)
        outcomes = Counter()
        for path in pending_files:
            cache = None
            try:
                stamp = source_stamp(path)
                kind = read_sequence_type(path)
                record = progress.record(path)
                record.update(acquisition_type=kind, size_bytes=stamp[0], mtime_ns=stamp[1])
                modes = progress.pending(path, args.modes)
                if args.dry_run:
                    print(f'[batch] PLAN {progress.identity(path)[0]}: {kind}; pending={modes}; navigator count will be checked after conversion.', flush=True)
                    continue
                cache_root = output_root / '.cache'
                cache = RawDataCache(cache_root, remove_on_release=True)
                directions = probe_navigators(path, kind, cache)
                record['navigators_per_group'] = len(directions)
                if source_stamp(path) != stamp:
                    raise ValueError('File changed while probing; deferred until the next launch.')
                progress.save()
                relative, subject = progress.identity(path)
                token = hashlib.sha256(relative.encode()).hexdigest()[:12]
                case_root = output_root / 'cases' / subject / f'{path.stem}_{token}'
                for mode in modes:
                    if source_stamp(path) != stamp:
                        raise ValueError('File changed before reconstruction; deferred until the next launch.')
                    job_root = case_root / mode
                    job_root.mkdir(parents=True, exist_ok=True)
                    result_file = job_root / 'batch_result.json'
                    job = dict(source=str(path), kind=kind, mode=mode, directions=directions, cache_root=str(cache_root), output_root=str(job_root / 'reconstruction'), device=args.device, result_file=str(result_file),
                               coil_sensitivity_config=args.coil_sensitivity_config, espirit_eigenvalue_crop=args.espirit_eigenvalue_crop, dicom_file_index=record['dicom_file_index'])
                    devices = [args.device]
                    for device in devices:
                        job['device'] = device
                        result_file.unlink(missing_ok=True)
                        job_file, log_file = job_root / f'batch_job_{device}.json', job_root / f'batch_{device}.log'
                        job_file.write_text(json.dumps(job))
                        print(f'[batch] START {relative}: {kind}, {len(directions)} navigator(s), {mode}, device={device}; log={log_file}', flush=True)
                        try:
                            with log_file.open('w') as log:
                                process = run_reconstruction([sys.executable, str(Path(__file__).resolve()), '--worker-job', str(job_file)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                            if process.returncode:
                                report = json.loads(result_file.read_text()) if result_file.exists() else {}
                                message = report.get('error', f'Reconstruction process exited with code {process.returncode}; see {log_file}')
                                if device == 'gpu' and report.get('gpu_failure') is True and source_stamp(path) == stamp:
                                    print(f'[batch] CPU FALLBACK {relative}, {mode}: {message}. Retrying this reconstruction on CPU in a fresh process; GPU log={log_file}', flush=True)
                                    progress.attempt(path, mode, 'retrying_cpu', f'device=gpu failed: {message}; retrying on CPU.', log_file)
                                    devices.append('cpu')
                                    continue
                                raise RuntimeError(message)
                            if source_stamp(path) != stamp:
                                raise ValueError('Source changed during reconstruction; outputs are not marked successful.')
                            manifest = validate_export(result_file, kind)
                            completed_device = json.loads(result_file.read_text())['device']
                        except KeyboardInterrupt:
                            progress.attempt(path, mode, 'interrupted', f'device={device}; cancelled by user; reconstruction remains pending.', log_file)
                            raise
                        except Exception as error:
                            print(f'[batch] FAILED {relative}, {mode}, device={device}: {error}', flush=True)
                            progress.attempt(path, mode, 'failed', f'device={device}: {error}', log_file)
                            outcomes['failed'] += 1
                            break
                        record[mode] = manifest
                        progress.attempt(path, mode, 'complete', f'device={completed_device}; {manifest}', log_file)
                        outcomes['complete'] += 1
                        print(f'[batch] COMPLETE {relative}: {mode}, device={completed_device}', flush=True)
                        break
            except Exception as error:
                print(f'[batch] SKIP {path}: {error}', flush=True)
                if not args.dry_run:
                    progress.attempt(path, 'preparation', 'skipped', str(error))
                outcomes['skipped'] += 1
            finally:
                if cache is not None:
                    cache.close()
        if not args.dry_run:
            progress.save()
        print(f'[batch] Finished: {dict(outcomes)}. Workbook: {workbook}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path, nargs='?', help='MOSAR directory scanned recursively, or one Siemens .dat file; required outside worker mode.')
    parser.add_argument('--output-root', type=Path, default=Path('runs/mosar_espirit_crop090_lambda05_comparison'), help='Batch outputs, logs, temporary conversion leases, and default workbook location.')
    parser.add_argument('--workbook', type=Path, help='Use the same .xlsx file on subsequent launches; default OUTPUT_ROOT/progress.xlsx.')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    parser.add_argument('--coil-sensitivity-config', choices=('odille-spline', 'espirit'), default='espirit', help='Override the reconstruction coil-map configuration. ESPIRiT maps are calculated in memory for each reconstruction method and are not saved; use a separate output root/workbook for a new comparison.')
    parser.add_argument('--espirit-eigenvalue-crop', type=float, help='Override the ESPIRiT support cutoff for this run only; finite value from 0 to 1. Use a separate output directory/workbook for each threshold.')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(DEFAULT_MODES), help='Default: non_rigid with measured navigators, then rigid_linear_without_navigators and rigid_fourier_without_navigators using the time ramp. Each case has a separate Excel column.')
    parser.add_argument('--dry-run', action='store_true', help='List pending files using only raw headers; do not convert, reconstruct, or update Excel.')
    parser.add_argument('--worker-job', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_job:
        run_worker(args.worker_job)
        return
    if args.data_root is None:
        parser.error('data_root is required')
    if args.espirit_eigenvalue_crop is not None and (not 0 <= args.espirit_eigenvalue_crop <= 1 or args.coil_sensitivity_config != 'espirit'):
        parser.error('--espirit-eigenvalue-crop requires ESPIRiT and a finite value between 0 and 1')
    if args.workbook and args.workbook.suffix.lower() != '.xlsx':
        parser.error('--workbook must use the .xlsx extension')
    run_batch(args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('[batch] Stopped by user. Completed Excel entries are preserved; unfinished reconstructions will be retried on the next launch.', flush=True)
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)

"""Run uncorrected cutoff trials sequentially, decoding each file's contrasts once."""
import argparse
import fcntl
import gc
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipelines.reconstruct_mosar_folder import ProgressWorkbook, clear_previous_output, probe_navigators, read_sequence_type, reconstruction_settings
from pipelines.utils.navigator_input_cache import NavigatorInputCache
from src.runtime.output_layout import fixed_run_directory


def default_sources():
    root = ROOT.parent / 'data/GRICS-torch/MOSAR'
    return [root / '20250407_jm250145_F13_p_Ch02/meas_MID56_ns_mp2rageD_pTx_slab_06iso_TR3400_FID50915.dat',
            root / '20250408_jm250145_F13_p_Ch02_day2/meas_MID153_ns_mp2rageD_pTx_nonsel_09iso_IPAT3_FID51201.dat']


def run_file(source, args, outcomes):
    kind = read_sequence_type(source)
    if kind == 'MP2RAGE':
        from pipelines.siemens_MP2RAGE_navigators import run_pipeline
    else:
        from pipelines.siemens_MPRAGE_navigators import run_pipeline
    config, settings = reconstruction_settings('no_moco')
    file_root = args.output_root / source.parent.name / source.stem
    directions = None
    # The outer loop finishes all cutoffs before releasing this file's RAM bank.
    with NavigatorInputCache(source, args.output_root / '.cache') as inputs:
        for threshold in args.thresholds:
            folder = file_root / ('crop_' + str(threshold).replace('.', 'p'))
            progress = ProgressWorkbook(folder / 'progress.xlsx', source.parent)
            if not progress.pending(source, ['no_moco']):
                print(f'[crop sweep] Already complete: {source.name}, cutoff {threshold}', flush=True)
                outcomes.append(dict(source=str(source), threshold=threshold, complete=True, output_root=str(folder)))
                continue
            print(f'[crop sweep] Starting {source.name}, cutoff {threshold}: {folder}', flush=True)
            complete = False
            result = None
            try:
                if directions is None:
                    directions = probe_navigators(source, kind, inputs.raw_data_cache)
                overrides = dict(settings, coil_sensitivity_config='espirit', espirit_eigenvalue_crop=threshold,
                                 navigator_directions=directions, cache_root=str(args.output_root / '.cache'),
                                 cache_preprocessed_data=False, remove_temporary_data_after_run=True, save_reconstruction_tensors=False)
                clear_previous_output(folder / 'reconstruction')
                with fixed_run_directory('current'):
                    result = run_pipeline(source, device=args.device, output_root=folder / 'reconstruction', reconstruction_config=ROOT / config,
                                          overrides=overrides, no_motion_correction=True, input_cache=inputs)
                manifest_file = result['manifest_file']
                manifest = json.loads(manifest_file.read_text())
                if not all(Path(p).is_file() for series in manifest['dicom_series'].values() for p in series['files']):
                    raise RuntimeError('DICOM export is incomplete; case is not marked successful.')
                record = progress.record(source)
                record.update(acquisition_type=kind, navigators_per_group=len(directions), no_moco=str(manifest_file))
                progress.attempt(source, 'no_moco', 'complete', f'ESPIRiT crop={threshold}; {manifest_file}')
                complete = True
            except Exception as error:
                traceback.print_exc()
                progress.attempt(source, 'no_moco', 'failed', f'ESPIRiT crop={threshold}; {type(error).__name__}: {error}')
                print('[crop sweep] This trial failed; continuing to the next cutoff. No automatic device fallback is used by this in-memory sweep.', flush=True)
            finally:
                result = None
                gc.collect()
            outcomes.append(dict(source=str(source), threshold=threshold, complete=complete, output_root=str(folder)))
            (args.output_root / 'sweep_results.json').write_text(json.dumps(outcomes, indent=2) + '\n')
            print(f'[crop sweep] {source.name}, cutoff {threshold}: {"complete" if complete else "failed/incomplete"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_data_files', nargs='*', type=Path, help='Siemens .dat files in processing order; default CH2 day-1 MID56, then day-2 MID153.')
    parser.add_argument('--output-root', type=Path, required=True, help='Comparison root; outputs/workbooks are separated by session, acquisition, and cutoff.')
    parser.add_argument('--thresholds', nargs='+', type=float, default=[.7, .6, .5], help='Distinct finite ESPIRiT support cutoffs in [0, 1]; default 0.7 0.6 0.5.')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    args = parser.parse_args()
    sources = [p.expanduser().resolve() for p in (args.raw_data_files or default_sources())]
    if any(not p.is_file() or p.suffix.lower() != '.dat' for p in sources) or len(set(sources)) != len(sources):
        parser.error('Inputs must be distinct existing Siemens .dat files.')
    if any(not 0 <= value <= 1 for value in args.thresholds) or len(set(args.thresholds)) != len(args.thresholds):
        parser.error('thresholds must be distinct finite numbers in [0, 1]')
    labels = [(p.parent.name, p.stem) for p in sources]
    if len(set(labels)) != len(labels):
        parser.error('Inputs must have distinct session/acquisition output names.')
    args.output_root = args.output_root.expanduser().resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    outcomes = []
    with (args.output_root / '.sweep.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for source in sources:
            run_file(source, args, outcomes)
        (args.output_root / 'sweep_results.json').write_text(json.dumps(outcomes, indent=2) + '\n')
    print(f'[crop sweep] Finished: {sum(item["complete"] for item in outcomes)}/{len(outcomes)} complete.', flush=True)


if __name__ == '__main__':
    main()

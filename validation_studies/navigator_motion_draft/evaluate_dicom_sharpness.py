"""Plot paired MP2RAGE DICOM sharpness for INV1, INV2, and combined images.

Reuse the Leclaire–Moisan sharpness index from the C++/PyTorch comparison.
Each plotted value is the mean across all slices of one acquisition/method.
DICOM rescale tags are applied; combined images retain signed real intensities.
MPRAGE entries are included in the first figure alongside MP2RAGE INV1.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pydicom
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from validation_studies.cpp_pytorch_comparison.sharpness_index import sharpness_index

MODES = ('no_moco', 'rigid_fourier', 'rigid_linear', 'non_rigid')
LABELS = ('Uncorrected', 'Rigid Fourier', 'Rigid linear', 'Non-rigid')


def evaluate_series(job):
    contrast, acquisition, mode, folder, pmode, threads = job
    torch.set_num_threads(threads)
    files = sorted(folder.glob('*.dcm'))
    datasets = sorted((pydicom.dcmread(path) for path in files), key=lambda ds: int(ds.InstanceNumber))
    if not datasets or len({str(ds.SeriesInstanceUID) for ds in datasets}) != 1:
        raise ValueError(f'Expected one nonempty DICOM series: {folder}')
    instances = [int(ds.InstanceNumber) for ds in datasets]
    if instances != list(range(1, len(datasets) + 1)):
        raise ValueError(f'Missing or repeated slice instance numbers: {folder}')
    scores, geometry = [], []
    for ds in datasets:
        pixels = ds.pixel_array.astype(np.float64) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        score = float(sharpness_index(torch.from_numpy(pixels), pmode=pmode))
        if not np.isfinite(score):
            raise ValueError(f'Non-finite sharpness: {folder}, instance {ds.InstanceNumber}')
        scores.append(score)
        geometry.append([int(ds.Rows), int(ds.Columns), *map(float, ds.PixelSpacing), *map(float, ds.ImageOrientationPatient), *map(float, ds.ImagePositionPatient)])
    return dict(contrast=contrast, acquisition=acquisition, mode=mode, mean_sharpness=float(np.mean(scores)),
                slice_count=len(scores), slice_scores=scores, geometry=geometry, folder=str(folder))


def save_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def plot_contrast(rows, contrast, output, highlight_acquisition):
    names = sorted({row['acquisition'] for row in rows if row['contrast'] == contrast})
    lookup = {(row['acquisition'], row['mode']): row['mean_sharpness'] for row in rows if row['contrast'] == contrast}
    values = np.asarray([[lookup[name, mode] for mode in MODES] for name in names])
    figure, axis = plt.subplots(figsize=(8, 6))
    positions = np.arange(1, len(MODES) + 1)
    boxes = axis.boxplot(values, positions=positions, patch_artist=True, widths=.5, showfliers=False)
    for box, color in zip(boxes['boxes'], ('#b9b9b9', '#eeaa66', '#77aadd', '#88bb99')):
        box.set_facecolor(color)
        box.set_alpha(.65)
    for name, scores in zip(names, values):
        highlighted = name == highlight_acquisition
        line, = axis.plot(positions, scores, 'o-', color='#c0392b' if highlighted else '0.4', alpha=1 if highlighted else .4,
                          linewidth=2 if highlighted else .8, markersize=5 if highlighted else 3, zorder=5 if highlighted else 2, label='P3' if highlighted else None)
        line.set_gid(name)
    if highlight_acquisition in names:
        axis.legend(loc='best')
    axis.set_xticks(positions, LABELS)
    axis.set_ylabel('Mean slice sharpness index (higher = sharper)')
    title = 'MPRAGE / MP2RAGE INV1' if contrast == 'inv1' else f'MP2RAGE {contrast.upper()}'
    axis.set_title(f'{title}: {len(names)} paired acquisitions')
    axis.grid(axis='y', alpha=.2)
    axis.spines[['top', 'right']].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / f'sharpness_{contrast}.png', dpi=200)
    figure.savefig(output / f'sharpness_{contrast}.svg')
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inv1-dir', type=Path, default=ROOT / 'runs/mosar_espirit_crop090_dicoms')
    parser.add_argument('--inv2-dir', type=Path, default=ROOT / 'runs/mosar_espirit_crop090_inv2_dicoms')
    parser.add_argument('--combined-dir', type=Path, default=ROOT / 'runs/mosar_espirit_crop090_combined_dicoms')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/mosar_espirit_crop090_sharpness')
    parser.add_argument('--highlight-acquisition', default='meas_MID192_ns_mprage_pTx_ShuffleLines_1mm_FID10169', help='Acquisition folder to highlight in red (default: P3).')
    parser.add_argument('--workers', type=int, default=1, help='Parallel CPU series workers; positive integer.')
    parser.add_argument('--threads', type=int, default=1, help='PyTorch CPU threads per worker; positive integer.')
    parser.add_argument('--pmode', type=int, choices=(0, 1, 2, 3), default=3, help='Sharpness preprocessing: 0 none, 1 periodic decomposition, 2 dequantization, 3 both (study default).')
    args = parser.parse_args(argv)
    if args.workers < 1 or args.threads < 1:
        parser.error('--workers and --threads must be positive.')
    roots = dict(inv1=args.inv1_dir, inv2=args.inv2_dir, combined=args.combined_dir)
    for root in roots.values():
        if not root.is_dir():
            raise FileNotFoundError(root)
    names = sorted(p.name for p in args.inv2_dir.iterdir() if p.is_dir())
    if not names:
        raise ValueError('No MP2RAGE acquisitions found in the INV2 folder.')
    for contrast in ('inv1', 'combined'):
        missing = [name for name in names if not (roots[contrast] / name).is_dir()]
        if missing:
            raise ValueError(f'Missing paired {contrast} acquisitions: {missing}')
    if {p.name for p in args.combined_dir.iterdir() if p.is_dir()} != set(names):
        raise ValueError('INV2 and combined acquisition lists must match.')
    extras = sorted(p.name for p in args.inv1_dir.iterdir() if p.is_dir() and p.name not in names)
    print(f'[sharpness] {len(names)} paired MP2RAGE acquisitions; including {len(extras)} additional MPRAGE acquisitions in the first figure.', flush=True)
    jobs = []
    for contrast, root in roots.items():
        for name in sorted(set(names) | set(extras)) if contrast == 'inv1' else names:
            for mode in MODES:
                folder = root / name / mode
                if not folder.is_dir() or not any(folder.glob('*.dcm')):
                    raise ValueError(f'Missing paired reconstruction: {folder}')
                jobs.append((contrast, name, mode, folder, args.pmode, args.threads))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, row in enumerate(executor.map(evaluate_series, jobs), 1):
            rows.append(row)
            print(f'[sharpness] {index}/{len(jobs)} {row["contrast"]} {row["acquisition"]} {row["mode"]}: {row["mean_sharpness"]:.5g}', flush=True)
    for contrast in roots:
        for name in sorted({row['acquisition'] for row in rows if row['contrast'] == contrast}):
            paired = [row for row in rows if row['contrast'] == contrast and row['acquisition'] == name]
            for row in paired[1:]:
                if np.shape(row['geometry']) != np.shape(paired[0]['geometry']) or not np.allclose(row['geometry'], paired[0]['geometry'], atol=1e-4, rtol=0):
                    raise ValueError(f'Paired reconstruction geometry mismatch: {contrast}, {name}')
    save_csv(args.output_dir / 'acquisition_sharpness.csv', rows, ('contrast', 'acquisition', 'mode', 'mean_sharpness', 'slice_count', 'folder'))
    slice_rows = (dict(contrast=row['contrast'], acquisition=row['acquisition'], mode=row['mode'], instance=instance, sharpness=score)
                  for row in rows for instance, score in enumerate(row['slice_scores'], 1))
    save_csv(args.output_dir / 'slice_sharpness.csv', slice_rows, ('contrast', 'acquisition', 'mode', 'instance', 'sharpness'))
    settings = dict(metric='Leclaire–Moisan sharpness index', pmode=args.pmode, aggregation='Mean of all DICOM slice scores; no ROI masking or intensity normalization.',
                    combined_component='Signed real intensities after DICOM rescaling; no absolute value.', paired_unit='Acquisition (not subject or slice)',
                    modes=list(MODES), acquisitions=names, additional_mprage_entries=extras, highlighted_acquisition=args.highlight_acquisition, inputs={k: str(v.resolve()) for k, v in roots.items()})
    (args.output_dir / 'analysis_settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    for contrast in roots:
        plot_contrast(rows, contrast, args.output_dir, args.highlight_acquisition)
    print(f'[sharpness] Finished: three paired figures (PNG/SVG), acquisition CSV, slice CSV, and analysis settings in {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()

"""Regenerate completed MP2RAGE combined DICOMs from complex tensors on CPU."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from openpyxl import load_workbook
import pydicom
from pydicom.uid import generate_uid
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipelines.utils.siemens_navigators import combine_mp2rage, _mp2rage_combination_settings


def regeneration_jobs(roots):
    jobs = []
    for root in roots:
        workbook = load_workbook(root / 'progress.xlsx', read_only=True, data_only=True)
        rows = iter(workbook['Acquisitions'].values)
        headers = next(rows)
        for values in rows:
            record = dict(zip(headers, values))
            for mode in ('no_moco', 'rigid_linear', 'rigid_fourier', 'non_rigid'):
                if not record[mode]:
                    continue
                manifest_file = Path(record[mode])
                manifest = json.loads(manifest_file.read_text())
                if manifest['acquisition_type'] != 'MP2RAGE':
                    continue
                run = manifest_file.parents[1]
                first = run / 'contrasts/inv1/current/results/image_reconstructed.pt'
                second = run / 'results/image_reconstructed.pt'
                files = list(map(Path, manifest['dicom_series']['combined']['files']))
                for path in (first, second, *files):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                jobs.append((manifest_file, manifest, first, second, files))
        workbook.close()
    return jobs


def regenerate(job):
    manifest_file, manifest, first_file, second_file, files = job
    first = torch.load(first_file, map_location='cpu', weights_only=True, mmap=True)
    second = torch.load(second_file, map_location='cpu', weights_only=True, mmap=True)
    combined = combine_mp2rage(first, second).real
    if len(files) != combined.shape[-1]:
        raise ValueError(f'Slice count mismatch: {manifest_file}')
    series_uid = generate_uid()
    now = datetime.now()
    threshold, percentile = _mp2rage_combination_settings()
    for z, path in enumerate(files):
        ds = pydicom.dcmread(path)
        pixels = np.flip(combined[..., z].numpy(), axis=(0, 1))
        if manifest.get('dicom_rows_reversed', False):
            pixels = pixels[::-1]
        if pixels.shape != (ds.Rows, ds.Columns) or int(ds.InstanceNumber) != z + 1:
            raise ValueError(f'Slice geometry/order mismatch: {path}')
        if not np.isfinite(pixels).all() or np.any(np.abs(pixels) > .5 + 1e-6):
            raise ValueError(f'Invalid signed MP2RAGE pixels: {path}')
        encoded = np.rint(np.clip(pixels + .5, 0, 1) * 4095).astype('<u2')
        ds.PixelData = encoded.tobytes()
        ds.RescaleIntercept, ds.RescaleSlope = -.5, 1 / 4095
        ds.WindowCenter, ds.WindowWidth = 0, 1
        ds.VOILUTFunction = 'LINEAR_EXACT'
        ds.ImageType = ['DERIVED', 'PRIMARY', 'R', 'ND']
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.DerivationDescription = f'Real component of conj(INV1)*INV2 / max(Den, {threshold}*percentile(Den,{percentile})); Den=abs(INV1)^2+abs(INV2)^2. Recombined on CPU from stored complex images.'
        ds.SeriesDate = ds.ContentDate = now.strftime('%Y%m%d')
        ds.SeriesTime = ds.ContentTime = now.strftime('%H%M%S.%f')
        temporary = path.with_suffix('.tmp')
        ds.save_as(temporary, enforce_file_format=True)
        check = pydicom.dcmread(temporary)
        np.testing.assert_array_equal(check.pixel_array, encoded)
        np.testing.assert_allclose(check.pixel_array * float(check.RescaleSlope) + float(check.RescaleIntercept), pixels, atol=.5 / 4095 + 1e-7, rtol=0)
        temporary.replace(path)
    manifest['dicom_series']['combined']['series_instance_uid'] = series_uid
    manifest.update(combination='conj(INV1)*INV2/max(abs(INV1)^2+abs(INV2)^2, denominator_floor_fraction*percentile(Den, denominator_reference_percentile)); all-zero inputs -> 0', denominator_floor_fraction=threshold, denominator_reference_percentile=percentile,
                    combined_dicom_component='real', combined_tensor=None, combination_regenerated_on='cpu', combination_regenerated_at=now.isoformat())
    temporary = manifest_file.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(manifest_file)
    print(f'[recombine CPU] {manifest_file}: {len(files)} slices verified.', flush=True)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path, help='Folder-runner output roots containing progress.xlsx.')
    args = parser.parse_args()
    jobs = regeneration_jobs(args.roots)
    print(f'[recombine CPU] Preflight passed: {len(jobs)} completed MP2RAGE series.', flush=True)
    count = sum(regenerate(job) for job in jobs)
    print(f'[recombine CPU] Finished: {len(jobs)} series, {count} DICOMs. No reconstruction tensors or maps written.', flush=True)


if __name__ == '__main__':
    main()

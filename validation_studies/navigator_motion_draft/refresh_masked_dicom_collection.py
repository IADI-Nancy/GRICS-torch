"""Refresh a volunteer/series DICOM collection using shared rigid INV2 head-support masks."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.dicom_labels import navigator_series_description
from preview_mp2rage_soft_mask import load_series, make_head_support, make_soft_mask

MODE_OFFSETS = {'no_moco': 0, 'non_rigid': 1, 'rigid_fourier_without_navigators': 2, 'rigid_fourier': 3}
CONTRAST_OFFSETS = {'mprage': 0, 'combined': 0, 'inv1': 100, 'inv2': 200, 'inv1_phase': 110, 'inv2_phase': 210}


def spacing_for_series(donors):
    normal = np.cross(np.asarray(donors[0].ImageOrientationPatient[:3]), np.asarray(donors[0].ImageOrientationPatient[3:]))
    positions = np.asarray([item.ImagePositionPatient for item in donors], dtype=float)
    distances = np.abs(np.diff(positions, axis=0) @ normal)
    spacing = (*map(float, donors[0].PixelSpacing), float(distances[0]))
    if not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError('Invalid DICOM voxel spacing.')
    np.testing.assert_allclose(distances, spacing[-1], atol=1e-4)
    return spacing


def export_series(files, output, number, subject, kind, contrast, mode, mask_source):
    description = navigator_series_description(kind, contrast, mode)
    temporary = output.with_name(f'.{output.name}.updating')
    previous = output.with_name(f'.{output.name}.previous')
    if temporary.exists() or previous.exists():
        raise RuntimeError(f'Unfinished previous collection update near {output}; inspect before retrying.')
    temporary.mkdir(parents=True)
    series_uid = generate_uid()
    masked = None
    if contrast == 'combined':
        volume, donors = load_series(files)
        mask, reference_donors = mask_source['mask'], mask_source['donors']
        if volume.shape != mask.shape:
            raise ValueError('Mask and combined volume shapes differ.')
        for donor, reference in zip(donors, reference_donors):
            for keyword in ('ImagePositionPatient', 'ImageOrientationPatient', 'PixelSpacing'):
                np.testing.assert_allclose(getattr(donor, keyword), getattr(reference, keyword), atol=1e-5)
        masked = volume * mask
    else:
        donors = (pydicom.dcmread(file) for file in files)
    count = 0
    for z, ds in enumerate(donors):
        original_pixels = ds.PixelData
        position, orientation = list(ds.ImagePositionPatient), list(ds.ImageOrientationPatient)
        source_uid = ds.SOPInstanceUID
        reference = Dataset()
        reference.ReferencedSOPClassUID, reference.ReferencedSOPInstanceUID = ds.SOPClassUID, source_uid
        ds.SourceImageSequence = Sequence([reference])
        ds.PatientName, ds.PatientID = subject, subject
        ds.SeriesNumber, ds.SeriesInstanceUID = number, series_uid
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.SeriesDescription = ds.ProtocolName = ds.ImageComments = description
        ds.StudyDescription = f'{kind} RESEARCH ONLY'
        if 'AcquisitionDeviceProcessingDescription' in ds:
            ds.AcquisitionDeviceProcessingDescription = description
        if 'PerformedProcedureStepDescription' in ds:
            ds.PerformedProcedureStepDescription = f'{kind} RESEARCH ONLY'
        if masked is not None:
            pixels = np.rint(np.clip(masked[..., z] + .5, 0, 1) * 4095).astype('<u2')
            ds.PixelData = pixels.tobytes()
            ds['PixelData'].VR = 'OW'
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
            ds.SmallestImagePixelValue, ds.LargestImagePixelValue = int(pixels.min()), int(pixels.max())
            ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = -.5, 1 / 4095, 'US'
            ds.WindowCenter, ds.WindowWidth, ds.VOILUTFunction = 0, 1, 'LINEAR_EXACT'
            ds.ImageType = ['DERIVED', 'PRIMARY', 'R', 'ND']
            for keyword in ('PixelPaddingValue', 'PixelPaddingRangeLimit', 'VOILUTSequence', 'ModalityLUTSequence', 'RealWorldValueMappingSequence'):
                if keyword in ds:
                    del ds[keyword]
            ds.DerivationDescription = mask_source['derivation'] + ' RESEARCH ONLY'
        else:
            ds.DerivationDescription = 'Repackaged existing reconstruction; pixel values unchanged. RESEARCH ONLY'
        path = temporary / f'slice_{int(ds.InstanceNumber):03d}.dcm'
        ds.save_as(path, enforce_file_format=True)
        check = pydicom.dcmread(path)
        assert check.SeriesDescription == check.ProtocolName == description and str(check.SeriesDescription).endswith('RESEARCH ONLY')
        assert int(check.SeriesNumber) == number and check.BitsAllocated == 16
        assert list(check.ImagePositionPatient) == position and list(check.ImageOrientationPatient) == orientation
        if masked is None:
            assert check.PixelData == original_pixels
        else:
            decoded = check.pixel_array * float(check.RescaleSlope) + float(check.RescaleIntercept)
            np.testing.assert_allclose(decoded, masked[..., z], atol=.51 / 4095, rtol=0)
        count += 1
    if count != len(files):
        raise ValueError('Output DICOM slice count differs from source.')
    if output.exists():
        output.rename(previous)
    try:
        temporary.rename(output)
    except BaseException:
        if previous.exists() and not output.exists():
            previous.rename(output)
        raise
    if previous.exists():
        shutil.rmtree(previous)
    return dict(folder=str(output), series_number=number, description=description, slices=count, masked=masked is not None, series_instance_uid=series_uid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--modes', choices=tuple(MODE_OFFSETS), nargs='+', required=True)
    parser.add_argument('--sigma-mm', type=float, required=True)
    parser.add_argument('--reference-percentile', type=float, required=True)
    parser.add_argument('--lower-fraction', type=float, required=True)
    parser.add_argument('--upper-fraction', type=float, required=True)
    parser.add_argument('--support-threshold-fraction', type=float, required=True)
    parser.add_argument('--support-margin-mm', type=float, required=True)
    parser.add_argument('--support-feather-mm', type=float, required=True)
    args = parser.parse_args()
    values = (args.sigma_mm, args.reference_percentile, args.lower_fraction, args.upper_fraction, args.support_threshold_fraction, args.support_margin_mm, args.support_feather_mm)
    if not np.isfinite(values).all() or args.sigma_mm <= 0 or not 0 < args.reference_percentile <= 100 or not 0 <= args.lower_fraction < args.upper_fraction <= 1 or not 0 < args.support_threshold_fraction <= 1 or args.support_margin_mm < 0 or args.support_feather_mm <= 0:
        parser.error('Invalid smoothing, percentile, transition, or support settings.')
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / '.collection.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        book = load_workbook(args.input_root / 'progress.xlsx', read_only=True, data_only=True)
        rows = book['Acquisitions'].iter_rows(values_only=True)
        headers = next(rows)
        records = [dict(zip(headers, row)) for row in rows]
        book.close()
        report = dict(settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, series=[], deferred=[])
        seen = set()
        for record in records:
            completed = [mode for mode in args.modes if record.get(mode)]
            if not completed:
                continue
            mask_source = None
            kind = record['acquisition_type']
            if kind == 'MP2RAGE' and record.get('rigid_fourier'):
                manifest = json.loads(Path(record['rigid_fourier']).read_text())
                inv2, donors = load_series(manifest['dicom_series']['inv2']['files'])
                spacing = spacing_for_series(donors)
                mask, reference, smoothed = make_soft_mask(inv2, spacing, args.sigma_mm, args.reference_percentile, args.lower_fraction, args.upper_fraction)
                support, stats = make_head_support(smoothed, spacing, reference, args.support_threshold_fraction, args.support_margin_mm, args.support_feather_mm)
                mask *= support
                derivation = f'Shared rigid-corrected INV2 mask; Gaussian sigma {args.sigma_mm:g} mm, smoothstep {args.lower_fraction:g}-{args.upper_fraction:g} of percentile {args.reference_percentile:g}; largest filled head component at {args.support_threshold_fraction:g}, margin {args.support_margin_mm:g} mm, taper {args.support_feather_mm:g} mm; background zero.'
                mask_source = dict(mask=mask, donors=donors, derivation=derivation)
                print(f'MASK READY {record["acquisition"]}: {stats}', flush=True)
                del inv2, smoothed, support
            for mode in completed:
                manifest_path = Path(record[mode])
                manifest = json.loads(manifest_path.read_text())
                subject = Path(manifest['source']).parent.name
                with (manifest_path.parent.parent / '.run.lock').open('a+b') as run_lock:
                    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    for contrast, series in manifest['dicom_series'].items():
                        number = 1000 * record['dicom_file_index'] + CONTRAST_OFFSETS[contrast] + MODE_OFFSETS[mode]
                        if (subject, number) in seen:
                            raise ValueError('Duplicate volunteer/series number in collection.')
                        seen.add((subject, number))
                        if contrast == 'combined' and mask_source is None:
                            message = dict(acquisition=record['acquisition'], mode=mode, reason='Rigid-corrected INV2 reference not yet complete; combined export deferred.')
                            report['deferred'].append(message)
                            print(f'DEFERRED {message}', flush=True)
                            continue
                        output = args.output_root / subject / f'S{number}'
                        item = export_series(series['files'], output, number, subject, kind, contrast, mode, mask_source)
                        item.update(acquisition=record['acquisition'], mode=mode, contrast=contrast, source_manifest=str(manifest_path))
                        report['series'].append(item)
                print(f'EXPORTED {record["acquisition"]} {mode}', flush=True)
            temporary = args.output_root / '.collection_manifest.tmp'
            temporary.write_text(json.dumps(report, indent=2) + '\n')
            temporary.replace(args.output_root / 'collection_manifest.json')
        print(json.dumps(dict(series=len(report['series']), dicoms=sum(item['slices'] for item in report['series']), masked_series=sum(item['masked'] for item in report['series']), deferred=report['deferred'])), flush=True)


if __name__ == '__main__':
    main()

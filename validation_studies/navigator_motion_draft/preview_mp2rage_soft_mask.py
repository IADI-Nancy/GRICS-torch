"""Preview INV2-derived soft background masks from existing MP2RAGE DICOMs on CPU."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, generate_binary_structure, label


def load_series(files):
    datasets = [pydicom.dcmread(file) for file in files]
    if not datasets:
        raise ValueError('DICOM series is empty.')
    datasets.sort(key=lambda item: int(item.InstanceNumber))
    if [int(item.InstanceNumber) for item in datasets] != list(range(1, len(datasets) + 1)):
        raise ValueError('DICOM instance numbers must be contiguous and unique.')
    volume = np.stack([item.pixel_array.astype(np.float32) * float(item.RescaleSlope) + float(item.RescaleIntercept) for item in datasets], axis=-1)
    if not np.isfinite(volume).all():
        raise ValueError('DICOM volume contains nonfinite intensities.')
    return volume, datasets


def make_soft_mask(volume, spacing, sigma_mm, reference_percentile, lower_fraction, upper_fraction):
    smoothed = gaussian_filter(volume, sigma=tuple(sigma_mm / value for value in spacing), mode='reflect')
    reference = float(np.percentile(smoothed, reference_percentile))
    if reference <= 0:
        raise ValueError('The smoothed INV2 reference intensity must be positive.')
    lower, upper = lower_fraction * reference, upper_fraction * reference
    transition = np.clip((smoothed - lower) / (upper - lower), 0, 1)
    return transition * transition * (3 - 2 * transition), reference, smoothed


def make_head_support(smoothed, spacing, reference, threshold_fraction, margin_mm, feather_mm):
    components, count = label(smoothed >= threshold_fraction * reference, structure=generate_binary_structure(3, 3))
    if count == 0:
        raise ValueError('Head-support threshold found no foreground region.')
    sizes = np.bincount(components.reshape(-1))
    sizes[0] = 0
    largest = int(np.argmax(sizes))
    head = binary_fill_holes(components == largest)
    distance = distance_transform_edt(~head, sampling=spacing)
    transition = np.clip((distance - margin_mm) / feather_mm, 0, 1).astype(np.float32)
    support = 1 - transition * transition * (3 - 2 * transition)
    stats = dict(seed_components=int(count), largest_seed_voxels=int(sizes[largest]), filled_head_voxels=int(head.sum()), support_one_fraction=float(np.mean(support == 1)), support_zero_fraction=float(np.mean(support == 0)))
    return support, stats


def write_series(volume, donors, output_dir, series_number, description, bounds, component, derivation):
    output_dir.mkdir(parents=True, exist_ok=False)
    series_uid = generate_uid()
    low, high = bounds
    for z, donor in enumerate(donors):
        ds = deepcopy(donor)
        reference = Dataset()
        reference.ReferencedSOPClassUID = donor.SOPClassUID
        reference.ReferencedSOPInstanceUID = donor.SOPInstanceUID
        ds.SourceImageSequence = Sequence([reference])
        ds.SeriesNumber, ds.SeriesInstanceUID = series_number, series_uid
        ds.SeriesDescription, ds.DerivationDescription = description, derivation
        ds.ProtocolName = description
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.ImageType = ['DERIVED', 'PRIMARY', component, 'ND']
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
        ds.RescaleIntercept, ds.RescaleSlope = low, (high - low) / 4095
        ds.RescaleType = 'US'
        ds.WindowCenter, ds.WindowWidth, ds.VOILUTFunction = (low + high) / 2, high - low, 'LINEAR_EXACT'
        for keyword in ('PixelPaddingValue', 'PixelPaddingRangeLimit', 'VOILUTSequence', 'ModalityLUTSequence', 'RealWorldValueMappingSequence'):
            if keyword in ds:
                del ds[keyword]
        pixels = np.rint(np.clip((volume[..., z] - low) / (high - low), 0, 1) * 4095).astype('<u2')
        ds.SmallestImagePixelValue, ds.LargestImagePixelValue = int(pixels.min()), int(pixels.max())
        ds.PixelData = pixels.tobytes()
        ds['PixelData'].VR = 'OW'
        path = output_dir / f'slice_{z + 1:03d}.dcm'
        ds.save_as(path, enforce_file_format=True)
        check = pydicom.dcmread(path)
        decoded = check.pixel_array * float(check.RescaleSlope) + float(check.RescaleIntercept)
        np.testing.assert_allclose(decoded, volume[..., z], atol=(high - low) / 4095 * .51, rtol=0)
        np.testing.assert_allclose(check.ImagePositionPatient, donor.ImagePositionPatient)
        np.testing.assert_allclose(check.ImageOrientationPatient, donor.ImageOrientationPatient)
    return series_uid


def preview(manifest_file, args, mask_source):
    manifest = json.loads(manifest_file.read_text())
    if manifest['acquisition_type'] != 'MP2RAGE':
        raise ValueError('Only MP2RAGE acquisitions are supported.')
    if manifest['source'] != mask_source['source']:
        raise ValueError('Every target must belong to the same acquisition as the mask source.')
    combined, donors = load_series(manifest['dicom_series']['combined']['files'])
    inv2, inv2_donors = mask_source['volume'], mask_source['donors']
    if inv2.shape != combined.shape or len(donors) < 2:
        raise ValueError('Combined and INV2 volumes must have matching 3D grids.')
    normal = np.cross(np.asarray(donors[0].ImageOrientationPatient[:3]), np.asarray(donors[0].ImageOrientationPatient[3:]))
    positions = np.asarray([item.ImagePositionPatient for item in donors], dtype=float)
    distances = np.abs(np.diff(positions, axis=0) @ normal)
    spacing = (*map(float, donors[0].PixelSpacing), float(distances[0]))
    if min(spacing) <= 0 or not np.isfinite(spacing).all():
        raise ValueError('DICOM voxel spacing must be finite and positive.')
    np.testing.assert_allclose(distances, spacing[-1], atol=1e-4)
    for combined_donor, inv2_donor in zip(donors, inv2_donors):
        for keyword in ('ImagePositionPatient', 'ImageOrientationPatient', 'PixelSpacing'):
            np.testing.assert_allclose(getattr(combined_donor, keyword), getattr(inv2_donor, keyword), atol=1e-5)
    if mask_source['mask'] is None:
        mask, reference, smoothed = make_soft_mask(inv2, spacing, args.sigma_mm, args.reference_percentile, args.lower_fraction, args.upper_fraction)
        if args.head_support:
            support, stats = make_head_support(smoothed, spacing, reference, args.support_threshold_fraction, args.support_margin_mm, args.support_feather_mm)
            stats.update(soft_mask_positive_voxels_removed=int(np.count_nonzero((mask > 0) & (support == 0))), soft_mask_positive_voxels_attenuated=int(np.count_nonzero((mask > 0) & (support < 1))))
            mask *= support
            mask_source['support_stats'] = stats
        mask_source['mask'], mask_source['reference'] = mask, reference
    mask, reference = mask_source['mask'], mask_source['reference']
    # A background value of zero retains the signed combination's grey background.
    masked = args.background_value + mask * (combined - args.background_value)
    subject = Path(manifest['source']).parent.name
    series_number = int(donors[0].SeriesNumber)
    derivation = f'CPU preview: shared INV2 S{int(inv2_donors[0].SeriesNumber)} mask, Gaussian sigma={args.sigma_mm:g} mm; smoothstep from {args.lower_fraction:g} to {args.upper_fraction:g} times percentile {args.reference_percentile:g}; combined background={args.background_value:g}.'
    if args.head_support:
        derivation += f' Largest 26-connected head region above {args.support_threshold_fraction:g}*reference, holes filled; margin={args.support_margin_mm:g} mm, outer taper={args.support_feather_mm:g} mm.'
    folder = args.output_root / subject
    output = folder / f'S{series_number}'
    mask_output = folder / f'S{series_number + args.mask_series_offset}'
    description = 'HEAD SUPPORT' if args.head_support else 'SOFT MASK'
    write_series(masked, donors, output, series_number, f'MP2RAGE {description} S{series_number}', (-.5, .5), 'R', derivation)
    write_series(mask, donors, mask_output, series_number + args.mask_series_offset, f'INV2 {description} MASK S{series_number}', (0., 1.), 'M', derivation)
    result = dict(source_manifest=str(manifest_file.resolve()), subject=subject, series_number=series_number, spacing_mm=spacing, sigma_mm=args.sigma_mm, reference_percentile=args.reference_percentile, reference_value=reference, lower_fraction=args.lower_fraction, upper_fraction=args.upper_fraction, background_value=args.background_value, mask_series_offset=args.mask_series_offset, mask_zero_fraction=float(np.mean(mask == 0)), mask_one_fraction=float(np.mean(mask == 1)), output=str(output.resolve()), mask_output=str(mask_output.resolve()), slices=len(donors))
    result.update(mask_source_manifest=str(args.mask_manifest.resolve()), mask_source_series_number=int(inv2_donors[0].SeriesNumber))
    result.update(head_support=args.head_support)
    if args.head_support:
        result.update(support_threshold_fraction=args.support_threshold_fraction, support_margin_mm=args.support_margin_mm, support_feather_mm=args.support_feather_mm, support_stats=mask_source['support_stats'])
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifests', type=Path, nargs='+')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--mask-manifest', type=Path, required=True, help='Use this reconstruction’s INV2 magnitude as the single shared mask source for all target reconstructions.')
    parser.add_argument('--sigma-mm', type=float, required=True)
    parser.add_argument('--reference-percentile', type=float, required=True)
    parser.add_argument('--lower-fraction', type=float, required=True)
    parser.add_argument('--upper-fraction', type=float, required=True)
    parser.add_argument('--background-value', type=float, required=True)
    parser.add_argument('--mask-series-offset', type=int, required=True)
    parser.add_argument('--head-support', action='store_true', help='Multiply the shared soft mask by the filled largest 3D head component with a physical margin and smooth outer taper.')
    parser.add_argument('--support-threshold-fraction', type=float, help='Head seed threshold as a fraction of the smoothed reference; required with --head-support, in (0,1].')
    parser.add_argument('--support-margin-mm', type=float, help='Preserved margin outside the filled head component, in mm; required with --head-support, nonnegative.')
    parser.add_argument('--support-feather-mm', type=float, help='Smooth taper width beyond the preserved margin, in mm; required with --head-support, positive.')
    args = parser.parse_args()
    if not np.isfinite([args.sigma_mm, args.reference_percentile, args.lower_fraction, args.upper_fraction, args.background_value]).all() or args.sigma_mm <= 0 or not 0 < args.reference_percentile <= 100 or not 0 <= args.lower_fraction < args.upper_fraction <= 1 or not -.5 <= args.background_value <= .5 or args.mask_series_offset <= 0:
        parser.error('Require sigma > 0, percentile in (0,100], 0 <= lower < upper <= 1, background in [-0.5,0.5], and a positive mask series offset.')
    support_settings = (args.support_threshold_fraction, args.support_margin_mm, args.support_feather_mm)
    if args.head_support:
        if any(value is None for value in support_settings) or not np.isfinite(support_settings).all() or not 0 < args.support_threshold_fraction <= 1 or args.support_margin_mm < 0 or args.support_feather_mm <= 0:
            parser.error('--head-support requires a finite threshold in (0,1], margin >= 0 mm, and feather width > 0 mm.')
    elif any(value is not None for value in support_settings):
        parser.error('Support settings require --head-support.')
    manifest = json.loads(args.mask_manifest.read_text())
    if manifest['acquisition_type'] != 'MP2RAGE':
        parser.error('The mask source must be MP2RAGE.')
    inv2, donors = load_series(manifest['dicom_series']['inv2']['files'])
    mask_source = dict(source=manifest['source'], volume=inv2, donors=donors, mask=None)
    args.output_root.mkdir(parents=True, exist_ok=False)
    results = [preview(manifest, args, mask_source) for manifest in args.manifests]
    (args.output_root / 'preview_settings.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()

"""Human-readable labels for Siemens navigator reconstruction DICOM series."""


def navigator_series_description(acquisition_type, contrast, mode):
    methods = {'no_moco': 'NO MOCO', 'non_rigid': 'NON-RIGID', 'rigid_fourier_without_navigators': 'NO NAVIG', 'rigid_fourier': 'RIGID', 'rigid_linear_without_navigators': 'NO NAVIG LINEAR', 'rigid_linear': 'RIGID LINEAR'}
    contrasts = {'mprage': '', 'inv1': 'INV1', 'inv2': 'INV2', 'combined': 'COMBINED', 'inv1_phase': 'INV1 PHASE', 'inv2_phase': 'INV2 PHASE'}
    if acquisition_type not in ('MPRAGE', 'MP2RAGE') or mode not in methods or contrast not in contrasts:
        raise ValueError('Unknown navigator DICOM acquisition type, contrast, or reconstruction method.')
    if (acquisition_type == 'MPRAGE') != (contrast == 'mprage'):
        raise ValueError('DICOM contrast does not match the acquisition type.')
    return ' '.join(part for part in (acquisition_type, contrasts[contrast], methods[mode], 'RESEARCH ONLY') if part)

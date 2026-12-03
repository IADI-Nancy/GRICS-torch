"""Synthetic scanner-time motion surrogate for navigator-independent runs."""
import numpy as np


class LinearTimeSignalReader:
    """Use imaging timestamps, while retaining sequence-specific navigator removal."""

    uses_mri_data = True
    supports_clock_correction = False
    already_synchronized = True

    def __init__(self, *, navigator_type, navigator_set, imaging_set):
        self.navigator_type = navigator_type
        self.navigator_set = navigator_set
        self.imaging_set = imaging_set
        self.metadata = {'motion_signal_source': 'linear_time'}
        self.reference = None

    @property
    def mri_reader_options(self):
        return dict(read_navigators=True, navigator_type=self.navigator_type, navigator_set=self.navigator_set, imaging_set=self.imaging_set)

    @property
    def cache_parameters(self):
        return {'format': 'linear-time', **self.mri_reader_options}

    @staticmethod
    def source_files(filename):
        return []

    @staticmethod
    def prepare_motion(interpolated):
        return interpolated

    def read_channels(self, raw):
        times = raw['time_seconds'].detach().cpu().numpy().astype(np.float64)
        if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) < 0) or times[-1] <= times[0]:
            raise ValueError('Linear-time surrogate requires finite chronological imaging timestamps spanning a positive duration.')
        print('[motion signal] Without navigators: using one linear scanner-time ramp; navigator registration and SVD are skipped.', flush=True)
        return [times.copy()], [times.copy()], 0.0, 'raise'

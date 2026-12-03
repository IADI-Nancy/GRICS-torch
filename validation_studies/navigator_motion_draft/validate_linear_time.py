"""Validate time-only binning and actual single/joint-contrast reconstructions."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing.MotionBinner import MotionBinner
from src.runtime.runtime_config import load_config
from validation_studies.navigator_motion_draft.validate_mosar_pipeline import run_validation as validate_mp2rage
from validation_studies.navigator_motion_draft.validate_mprage_pipeline import run_validation as validate_mprage


def main():
    torch.set_num_threads(2)
    params = SimpleNamespace(N_motion_states=3, motion_binning_mode='uniform_time')
    first = torch.tensor([[10.], [12.], [14.], [16.], [18.]])
    second = torch.tensor([[11.], [13.], [15.], [17.], [19.], [21.]])
    labels, centers = MotionBinner.assign_joint_states([first, second], [torch.ones(5), torch.ones(6)], params)
    features = torch.cat([first, second])
    ordered = torch.cat(labels)[torch.argsort(features[:, 0])]
    assert torch.bincount(ordered).tolist() == [4, 4, 3]
    assert torch.all(torch.diff(ordered) >= 0) and torch.all(torch.diff(centers[:, 0]) > 0)
    single, _ = MotionBinner.assign_states(first, None, None, None, 'cpu', params)
    assert torch.bincount(single).tolist() == [2, 2, 1]
    loaded = load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT / 'config/reconstruction/nonrigid_3d_mosar.toml',
                         overrides=dict(navigator_signal_source='linear_time', motion_binning_mode='uniform_time'))
    assert loaded.navigator_signal_source == 'linear_time'
    try:
        load_config(data_type='ismrmrd-navigators', reconstruction_config=ROOT / 'config/reconstruction/nonrigid_3d_mosar.toml', overrides=dict(navigator_signal_source='linear_time'))
    except ValueError as error:
        assert 'uniform_time' in str(error)
    else:
        raise AssertionError('Time ramp accepted with energy-based binning.')
    # Actual end-to-end readers and reconstruction, with navigator calculation forbidden.
    with patch('src.preprocessing.real_data.physiological_data.NavigatorEigenmodeCalculator.NavigatorEigenmodeCalculator.read_channels', side_effect=AssertionError('Measured navigator processing must not run')):
        validate_mp2rage(without_navigators=True)
        validate_mprage(without_navigators=True)
    print('PASS: equal-count chronological bins, shared interleaved-contrast time ordering, config validation, and actual MPRAGE/MP2RAGE CPU reconstructions with navigator registration/SVD disabled.')


if __name__ == '__main__':
    main()

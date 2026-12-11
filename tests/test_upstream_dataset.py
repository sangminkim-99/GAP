"""Integration regression: source indices must survive upstream compact indexing."""
import h5py
import numpy as np
import pytest

pytest.importorskip("robomimic")
from robomimic.utils.dataset import SequenceDataset
import robomimic.utils.obs_utils as ou
from gap.phases import allowed_frames, valid_window_starts
from gap.training import WindowSubset


def test_real_sequence_dataset_returns_only_selected_source_frames(tmp_path):
    source = tmp_path / "source.hdf5"
    with h5py.File(source, "w") as f:
        for i in range(2):
            d = f.create_group(f"data/demo_{i}")
            d.attrs["num_samples"] = 100
            d["actions"] = np.repeat((np.arange(100) / 100)[:, None], 7, axis=1)
            d["obs/robot0_eef_pos"] = np.repeat(np.arange(100)[:, None], 3, axis=1).astype(float)
    ou.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": ["robot0_eef_pos"], "rgb": []}})
    ds = SequenceDataset(str(source), obs_keys=["robot0_eef_pos"], action_keys=["actions"],
                         dataset_keys=["actions"], action_config={"actions": {"normalization": None}},
                         frame_stack=2, seq_length=16, pad_frame_stack=False, pad_seq_length=False,
                         load_next_obs=False, hdf5_cache_mode="low_dim")
    seg = {"a": [0, 20], "b": [20, 60], "c": [60, 100]}
    mask = allowed_frames(100, seg, ["b"])
    starts = valid_window_starts(mask).tolist()
    m = {"frame_stack": 2, "seq_length": 16, "starts": {"demo_1": starts}}
    subset = WindowSubset(ds, m)
    assert len(subset) == 24
    for i, t in enumerate(starts):
        sample = subset[i]
        # Upstream fetches 17 frames; DP consumes first 16 action targets.
        np.testing.assert_allclose(sample["actions"][:, 0], np.arange(t - 1, t + 16) / 100)
        np.testing.assert_allclose(sample["obs"]["robot0_eef_pos"][:, 0], np.arange(t - 1, t + 16))
        assert mask[np.arange(t - 1, t + 16)].all()

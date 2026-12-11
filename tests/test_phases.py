import numpy as np
import pytest
from gap.phases import annotate, allowed_frames, valid_window_starts
from gap.training import WindowSubset


def test_annotation_events():
    obj = np.zeros((100, 3)); obj[40:, 2] = 0.05
    obj[40:71, 0] = np.linspace(0, 0.3, 31); obj[71:, 0] = 0.3
    eef = obj.copy(); eef[:20, 0] += 0.2
    act = np.zeros((100, 7)); act[20:, -1] = 1
    seg = annotate(eef, obj, act)
    assert seg["reach"] == [0, 14]
    assert seg["grasp"] == [14, 46]
    assert 52 <= seg["place"][0] <= 62
    with pytest.raises(ValueError):
        annotate(eef, np.zeros_like(obj), act)


def test_window_never_crosses_excluded_phase():
    seg = {"reach": [0, 20], "grasp": [20, 60], "transport": [60, 100], "place": [100, 140]}
    mask = allowed_frames(140, seg, ["grasp", "place"])
    starts = valid_window_starts(mask)
    assert len(starts) == 48
    for t in starts:
        assert mask[t - 1:t + 16].all()
    assert 59 not in starts and 99 not in starts


def test_adjacent_phases_preserve_real_transition():
    mask = allowed_frames(60, {"a": [0, 30], "b": [30, 60]}, ["a", "b"])
    assert 29 in valid_window_starts(mask)
    np.testing.assert_array_equal(valid_window_starts(mask), np.arange(1, 45))


def test_upstream_compacted_index_mapping():
    class DS:
        n_frame_stack = 2
        seq_length = 16
        pad_frame_stack = pad_seq_length = False
        demos = ["demo_0", "demo_1"]
        _demo_id_to_start_indices = {"demo_0": 0, "demo_1": 84}
        def __len__(self): return 168
    class Meta:
        datasets = [DS()]
        def __getitem__(self, i): return i
        def __len__(self): return 168
    m = {"frame_stack": 2, "seq_length": 16, "starts": {"demo_1": [20, 21]}}
    subset = WindowSubset(Meta(), m)
    assert subset.indices == [103, 104]
    assert subset[1] == 104

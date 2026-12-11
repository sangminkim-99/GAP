"""Keep the official DP trainer; restrict admissible source sequence indices only."""
import json
from pathlib import Path


class WindowSubset:
    def __init__(self, dataset, manifest):
        self.dataset = dataset
        # All normalization must be data-independent in this first ablation.
        self.indices = []
        offset = 0
        for ds in getattr(dataset, "datasets", [dataset]):
            if ds.n_frame_stack != manifest["frame_stack"] or ds.seq_length != manifest["seq_length"]:
                raise ValueError("Manifest and trainer horizons differ")
            if ds.pad_frame_stack or ds.pad_seq_length:
                raise ValueError("Padding must be disabled")
            for demo in ds.demos:
                for t in manifest["starts"].get(demo, []):
                    i = ds._demo_id_to_start_indices[demo] + t - ds.n_frame_stack + 1
                    self.indices.append(offset + i)
            offset += len(ds)
        if not self.indices:
            raise ValueError("Empty phase-budget dataset")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def get_dataset_sampler(self):
        return None  # upstream DataLoader shuffles uniformly over admitted windows

    def get_action_normalization_stats(self):
        return self.dataset.get_action_normalization_stats()

    def __repr__(self):
        return f"GAP WindowSubset(admitted={len(self)}, original={len(self.dataset)})"


def train(config_path, manifest_path, resume=False, checkpoint_every=10):
    import robomimic.utils.train_utils as tu
    import robomimic.utils.torch_utils as torch_utils
    from robomimic.config import config_factory
    from robomimic.scripts.train import train as upstream_train
    raw = json.loads(Path(config_path).read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    if raw["train"]["hdf5_normalize_obs"]:
        raise ValueError("Observation normalization could leak excluded frames")
    if any(v.get("normalization") is not None for v in raw["train"]["action_config"].values()):
        raise ValueError("Use data-independent action normalization")
    paths = raw["train"]["data"]
    if len(paths) != 1 or Path(paths[0]["path"]).resolve() != Path(manifest["dataset"]).resolve():
        raise ValueError("Manifest must match the sole source dataset")
    config = config_factory(raw["algo_name"])
    with config.values_unlocked():
        config.update(raw)
    config.lock()
    original = tu.load_data_for_training

    def load(*args, **kwargs):
        ds, validation = original(*args, **kwargs)
        if validation is not None:
            raise ValueError("Use a disjoint held-out manifest for validation")
        subset = WindowSubset(ds, manifest)
        if len(subset) != manifest["windows"]:
            raise ValueError("Window count differs from manifest")
        return subset, None
    tu.load_data_for_training = load
    try:
        from gap.checkpointing import checkpoint_cadence
        with checkpoint_cadence(tu, every=checkpoint_every):
            upstream_train(config, torch_utils.get_torch_device(try_to_use_cuda=config.train.cuda), resume=resume)
    finally:
        tu.load_data_for_training = original

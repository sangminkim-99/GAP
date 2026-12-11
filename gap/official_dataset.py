"""Phase window filtering for the official absolute-action replay dataset."""
import copy
import json
from pathlib import Path

import numpy as np
from diffusion_policy.dataset.robomimic_replay_lowdim_dataset import RobomimicReplayLowdimDataset


class PhaseReplayDataset(RobomimicReplayLowdimDataset):
    def __init__(self, manifest_path, **kwargs):
        super().__init__(**kwargs)
        manifest = json.loads(Path(manifest_path).read_text())
        if Path(kwargs['dataset_path']).resolve() != Path(manifest['dataset']).resolve():
            raise ValueError('Manifest dataset mismatch')
        ends = self.replay_buffer.episode_ends
        allowed = np.zeros(int(ends[-1]), dtype=bool)
        start = 0
        for i, end in enumerate(ends):
            demo = f'demo_{i}'
            record = manifest['records'][demo]
            if int(end - start) != record['length']:
                raise ValueError(f'Episode length mismatch: {demo}')
            for phase in manifest['phase_order']:
                if demo in manifest['selected'][phase]:
                    a, b = record['segments'][phase]
                    allowed[start+a:start+b] = True
            start = int(end)
        indices = self.sampler.indices
        prefix = np.r_[0, np.cumsum(~allowed)]
        keep = prefix[indices[:, 1]] == prefix[indices[:, 0]]
        self.sampler.indices = indices[keep].copy()
        if not len(self.sampler):
            raise ValueError('No admissible official training windows')
        # Stats use only raw frames admitted to actual sampled windows. The
        # official normalization formula is retained; excluded data do not leak.
        active = np.zeros(len(allowed)+1, dtype=np.int64)
        np.add.at(active, self.sampler.indices[:, 0], 1)
        np.add.at(active, self.sampler.indices[:, 1], -1)
        self.normalizer_frames = np.cumsum(active[:-1]) > 0
        self.is_validation = False
        supported = dict.fromkeys(manifest['phase_order'], 0)
        targets = dict.fromkeys(manifest['phase_order'], 0)
        start = 0
        for i, end in enumerate(ends):
            for phase, (a, b) in manifest['records'][f'demo_{i}']['segments'].items():
                count = int(self.normalizer_frames[start+a:start+b].sum())
                targets[phase] += count
                supported[phase] += int(count > 0)
            start = int(end)
        self.audit = dict(budget=manifest['budget'], windows=len(self.sampler),
                          official_unfiltered_windows=len(indices), supported_demos=supported,
                          usable_frames=targets, normalizer_frames=int(self.normalizer_frames.sum()),
                          normalization='official formulas fitted on admitted frames only',
                          padding='official episode-end padding; never pad a phase boundary')

    def get_normalizer(self, **kwargs):
        view = copy.copy(self)
        view.replay_buffer = {key: self.replay_buffer[key][self.normalizer_frames]
                              for key in ['obs', 'action']}
        return RobomimicReplayLowdimDataset.get_normalizer(view, **kwargs)

    def get_validation_dataset(self):
        validation = super().get_validation_dataset()
        validation.is_validation = True
        return validation

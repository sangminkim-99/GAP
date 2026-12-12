"""Identical source-window filtering plus optional synthetic point bridges."""
import copy
import numpy as np
from diffusion_policy.common.sampler import SequenceSampler
from diffusion_policy.dataset.robomimic_replay_lowdim_dataset import RobomimicReplayLowdimDataset
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from gap.official_dataset import PhaseReplayDataset
from gap.point_geometry import encode_observation


class PointReplayDataset(PhaseReplayDataset):
    def __init__(self, manifest_path=None, synthetic_path=None, goal_position=(.23, .1, .85),
                 synthetic_fraction=.5, **kwargs):
        if manifest_path:
            super().__init__(manifest_path=manifest_path, **kwargs)
        else:
            RobomimicReplayLowdimDataset.__init__(self, **kwargs)
            self.normalizer_frames = np.ones(len(self.replay_buffer['obs']), dtype=bool)
            self.audit = dict(uncut=True, supported_demos=dict.fromkeys(['reach','grasp','transport','place'], 200),
                              official_unfiltered_windows=len(self.sampler), windows=len(self.sampler))
        self.is_validation = False
        self.epoch_samples = self.audit['official_unfiltered_windows']
        real_indices = self.sampler.indices.copy()
        # ReplayBuffer cannot replace an array with a different trailing shape.
        from diffusion_policy.common.replay_buffer import ReplayBuffer
        new = ReplayBuffer.create_empty_numpy()
        starts = np.r_[0, self.replay_buffer.episode_ends[:-1]]
        for a, b in zip(starts, self.replay_buffer.episode_ends):
            new.add_episode(dict(obs=encode_observation(self.replay_buffer['obs'][a:b], goal_position),
                                 action=self.replay_buffer['action'][a:b].copy()))
        self.replay_buffer = new
        synthetic_indices = []
        synthetic_frames = 0
        if synthetic_path:
            rotation = RotationTransformer('axis_angle', 'rotation_6d')
            with np.load(synthetic_path, allow_pickle=False) as f:
                for i in range(int(f['count'])):
                    obs, action = f[f'obs_{i}'], f[f'action_{i}']
                    offset = int(self.replay_buffer.episode_ends[-1])
                    act = np.concatenate([action[:, :3], rotation.forward(action[:, 3:6]), action[:, 6:]], axis=-1).astype(np.float32)
                    self.replay_buffer.add_episode(dict(obs=encode_observation(obs, goal_position), action=act))
                    # Every synthetic window must contain a generated action.
                    lo, hi = f[f'bridge_{i}']
                    for t in range(len(obs)-self.horizon+1):
                        if t < hi and t+self.horizon > lo:
                            synthetic_indices.append([offset+t, offset+t+self.horizon, 0, self.horizon])
                    synthetic_frames += len(obs)
            if not synthetic_indices:
                raise ValueError('No synthetic windows')
        self.train_mask = np.r_[self.train_mask, np.ones(self.replay_buffer.n_episodes-len(self.train_mask), dtype=bool)]
        self.sampler = SequenceSampler(self.replay_buffer, sequence_length=self.horizon,
                                       episode_mask=self.train_mask)
        self.sampler.indices = np.concatenate([real_indices, np.asarray(synthetic_indices, dtype=np.int64).reshape(-1,4)])
        self.real_window_count = len(real_indices)
        self.synthetic_fraction = synthetic_fraction if synthetic_indices else 0.
        self.normalizer_frames = np.r_[self.normalizer_frames, np.zeros(synthetic_frames, dtype=bool)]
        active = np.zeros(len(self.normalizer_frames)+1, dtype=np.int64)
        np.add.at(active, self.sampler.indices[:, 0], 1)
        np.add.at(active, self.sampler.indices[:, 1], -1)
        self.normalizer_frames = np.cumsum(active[:-1]) > 0
        self.audit.update(representation='12 oracle 3D anchor points + finger qpos2',
                          point_obs_dim=38, real_windows=len(real_indices),
                          synthetic_windows=len(synthetic_indices), synthetic_fraction=self.synthetic_fraction,
                          windows=len(self.sampler), synthetic_path=str(synthetic_path) if synthetic_path else None,
                          normalization='admitted real and synthetic frames only')

    def get_validation_dataset(self):
        view = copy.copy(self)
        view.sampler = SequenceSampler(self.replay_buffer, sequence_length=self.horizon,
                                      episode_mask=np.zeros(self.replay_buffer.n_episodes, dtype=bool))
        view.is_validation = True
        return view

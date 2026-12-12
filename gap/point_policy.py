"""Add only an ordered sparse-point encoder to the official Diffusion Policy.

ATK (arXiv:2506.13867), Sec. 3.2 motivates task-relevant ordered keypoints.
This is a 3D encoder adaptation, not ATK's learned mask/2D tracking pipeline.
Official loss, DDPM, action representation, U-Net and EMA are unchanged.
"""
import torch
from torch import nn
from diffusion_policy.policy.diffusion_unet_lowdim_policy import DiffusionUnetLowdimPolicy


class OrderedPointEncoder(nn.Module):
    def __init__(self, point_count=12, feature_dim=128):
        super().__init__()
        self.point_count = point_count
        self.point_mlp = nn.Sequential(nn.Linear(3, 64), nn.Mish(), nn.Linear(64, 64), nn.Mish())
        # Ordered concatenation preserves object/goal identity and orientation.
        self.fusion = nn.Sequential(nn.Linear(point_count*64+2, 256), nn.Mish(),
                                    nn.Linear(256, feature_dim), nn.LayerNorm(feature_dim))

    def forward(self, obs):
        points = obs[..., :-2].reshape(*obs.shape[:-1], self.point_count, 3)
        features = self.point_mlp(points).flatten(start_dim=-2)
        return self.fusion(torch.cat([features, obs[..., -2:]], dim=-1))


class PointConditionedDenoiser(nn.Module):
    def __init__(self, unet, n_obs_steps, point_count=12, feature_dim=128):
        super().__init__()
        self.unet = unet
        self.encoder = OrderedPointEncoder(point_count, feature_dim)
        self.n_obs_steps = n_obs_steps
        self.raw_dim = point_count*3+2
        self.feature_dim = feature_dim

    def encode(self, cond):
        obs = cond.reshape(cond.shape[0], self.n_obs_steps, self.raw_dim)
        return self.encoder(obs).flatten(start_dim=1)

    def forward(self, sample, timestep, local_cond=None, global_cond=None):
        if global_cond.shape[-1] == self.n_obs_steps*self.raw_dim:
            global_cond = self.encode(global_cond)
        return self.unet(sample, timestep, local_cond=local_cond, global_cond=global_cond)


class PointDiffusionPolicy(DiffusionUnetLowdimPolicy):
    def __init__(self, model, n_obs_steps, point_count=12, feature_dim=128, **kwargs):
        if not kwargs.get('obs_as_global_cond') or kwargs.get('obs_as_local_cond'):
            raise ValueError('Point pilot requires global observation conditioning')
        if kwargs['obs_dim'] != point_count*3+2 or feature_dim == kwargs['obs_dim']:
            raise ValueError('Incompatible point/feature dimensions')
        super().__init__(model=PointConditionedDenoiser(model, n_obs_steps, point_count, feature_dim),
                         n_obs_steps=n_obs_steps, **kwargs)

    def conditional_sample(self, condition_data, condition_mask, local_cond=None, global_cond=None, **kwargs):
        # Compute visual encoding once per action chunk, not at every DDPM step.
        encoded = self.model.encode(global_cond)
        return super().conditional_sample(condition_data, condition_mask, local_cond=local_cond,
                                          global_cond=encoded, **kwargs)

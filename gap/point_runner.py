"""Keep the official simulator runner; transform only the policy observations."""
import torch
from diffusion_policy.env_runner.robomimic_lowdim_runner import RobomimicLowdimRunner
from gap.point_geometry import encode_observation


class PointObservationAdapter:
    def __init__(self, policy, goal_position):
        self.policy, self.goal_position = policy, goal_position
        self.device, self.dtype = policy.device, policy.dtype

    def reset(self):
        self.policy.reset()

    def predict_action(self, obs_dict):
        raw = obs_dict['obs']
        points = encode_observation(raw.detach().cpu().numpy(), self.goal_position)
        return self.policy.predict_action({'obs': torch.as_tensor(points, device=raw.device, dtype=raw.dtype)})


class PointRobomimicRunner(RobomimicLowdimRunner):
    def __init__(self, goal_position=(.23, .1, .85), **kwargs):
        self.goal_position = goal_position
        super().__init__(**kwargs)

    def run(self, policy):
        return super().run(PointObservationAdapter(policy, self.goal_position))

"""Use the official workspace; fix update counts and defer rollout evaluation."""
import argparse
import json
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'vendor/diffusion_policy'))
    import hydra
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler
    from diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
    import diffusion_policy.workspace.train_diffusion_unet_lowdim_workspace as upstream
    from gap.official_dataset import PhaseReplayDataset
    import numpy as np
    cfg = OmegaConf.load(args.config)
    out = Path(args.out).resolve()
    if (out / 'logs.json.txt').exists():
        raise RuntimeError('Existing run: refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)

    def loader(dataset, **kwargs):
        if np.any(dataset.train_mask) and not getattr(dataset, 'is_validation', False):
            audit = dataset.audit if hasattr(dataset, 'audit') else dict(
                dataset_class=type(dataset).__module__ + '.' + type(dataset).__name__,
                windows=len(dataset), phase_filter=False, full_episodes=dataset.replay_buffer.n_episodes)
            (out / 'window_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
            if getattr(dataset, 'synthetic_fraction', 0):
                kwargs.pop('shuffle', None)
                nr = dataset.real_window_count
                ns = len(dataset)-nr
                fraction = dataset.synthetic_fraction
                weights = np.r_[np.full(nr, (1-fraction)/nr), np.full(ns, fraction/ns)]
                kwargs['sampler'] = WeightedRandomSampler(weights, dataset.epoch_samples, replacement=True)
            elif isinstance(dataset, PhaseReplayDataset) and not dataset.audit.get('uncut'):
                kwargs.pop('shuffle', None)
                kwargs['sampler'] = RandomSampler(dataset, replacement=True,
                                                  num_samples=dataset.audit['official_unfiltered_windows'])
        return DataLoader(dataset, **kwargs)

    class DeferredRunner(BaseLowdimRunner):
        def run(self, policy):
            return {}

    instantiate = hydra.utils.instantiate

    def instantiate_without_rollouts(config, *args, **kwargs):
        if config.get('_target_') in ['diffusion_policy.env_runner.robomimic_lowdim_runner.RobomimicLowdimRunner',
                                     'gap.point_runner.PointRobomimicRunner']:
            return DeferredRunner(kwargs['output_dir'])
        return instantiate(config, *args, **kwargs)

    upstream.DataLoader = loader
    hydra.utils.instantiate = instantiate_without_rollouts
    workspace = upstream.TrainDiffusionUnetLowdimWorkspace(cfg, output_dir=str(out))
    workspace.run()
    workspace.save_checkpoint(use_thread=False)
    if workspace._saving_thread is not None:
        workspace._saving_thread.join()
    (out / 'completed.json').write_text(json.dumps(dict(epoch=workspace.epoch, updates=workspace.global_step), indent=2))


if __name__ == '__main__':
    main()

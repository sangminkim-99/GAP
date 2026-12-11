from contextlib import nullcontext
from types import SimpleNamespace
import pytest
pytest.importorskip("diffusers")
import torch
from diffusers import DDPMScheduler, DDIMScheduler
from gap.sampling import configure_ddim


def test_ddim_preserves_training_noise_schedule():
    scheduler = DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2")
    original = scheduler.alphas_cumprod.clone()
    config = SimpleNamespace(ddpm=SimpleNamespace(enabled=True), ddim=SimpleNamespace(enabled=False, num_inference_timesteps=100), values_unlocked=nullcontext)
    algo = SimpleNamespace(noise_scheduler=scheduler, algo_config=config)
    meta = configure_ddim(algo, 10)
    assert isinstance(algo.noise_scheduler, DDIMScheduler)
    torch.testing.assert_close(algo.noise_scheduler.alphas_cumprod, original)
    assert len(algo.noise_scheduler.timesteps) == 10
    assert meta["num_inference_timesteps"] == 10 and meta["eta"] == 0
    assert not config.ddpm.enabled and config.ddim.enabled
    with pytest.raises(ValueError): configure_ddim(algo, 101)

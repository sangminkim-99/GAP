"""Inference-only DDIM override; keep the checkpoint's training noise schedule."""

def configure_ddim(algo, steps=10):
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    base = algo.noise_scheduler.config
    if not 1 <= steps <= base.num_train_timesteps:
        raise ValueError("DDIM steps must fit the trained diffusion schedule")
    scheduler = DDIMScheduler(
        num_train_timesteps=base.num_train_timesteps,
        beta_start=base.beta_start, beta_end=base.beta_end,
        beta_schedule=base.beta_schedule, trained_betas=base.trained_betas,
        clip_sample=base.clip_sample, prediction_type=base.prediction_type,
        set_alpha_to_one=True, steps_offset=0)
    scheduler.set_timesteps(steps)
    with algo.algo_config.values_unlocked():
        algo.algo_config.ddpm.enabled = False
        algo.algo_config.ddim.enabled = True
        algo.algo_config.ddim.num_inference_timesteps = steps
    algo.noise_scheduler = scheduler
    return {"type": "DDIM", "num_inference_timesteps": steps,
            "num_train_timesteps": base.num_train_timesteps,
            "beta_schedule": base.beta_schedule, "prediction_type": base.prediction_type,
            "eta": 0.0, "timesteps": scheduler.timesteps.tolist()}

import sys,json,numpy as np,hydra
from pathlib import Path
from omegaconf import OmegaConf
root=Path.cwd().resolve()
sys.path.insert(0,str(root/'vendor/diffusion_policy'))
from gap.official_dataset import PhaseReplayDataset
from diffusion_policy.dataset.robomimic_replay_lowdim_dataset import RobomimicReplayLowdimDataset
reports=[]
baselines={}
for i,job in enumerate(json.loads((root/'results/official500_plan.json').read_text())):
 cfg=OmegaConf.load(job['config']);ds=hydra.utils.instantiate(cfg.task.dataset)
 assert ds.replay_buffer.n_episodes==200
 assert int(ds.train_mask.sum())==200
 assert len(ds.get_validation_dataset())==0
 task=job.get("task",job["name"].split("_")[0])
 if min(job["budget"])==200:
  assert type(ds) is RobomimicReplayLowdimDataset
  baselines[task]=ds.sampler.indices.copy();audit=dict(name=job["name"],windows=len(ds),uncut=True)
 else:
  assert type(ds) is PhaseReplayDataset
  assert len(ds)<len(baselines[task])
  manifest=json.loads(Path(cfg.task.dataset.manifest_path).read_text())
  for row in ds.sampler.indices:
   a,b,s,e=map(int,row);episode=int(np.searchsorted(ds.replay_buffer.episode_ends,a,side='right'));offset=0 if episode==0 else int(ds.replay_buffer.episode_ends[episode-1]);demo=f'demo_{episode}'
   for phase,(p,q) in manifest['records'][demo]['segments'].items():
    if demo not in manifest['selected'][phase]:assert not (a<offset+q and b>offset+p)
  # Changing excluded raw frames must not change normalization statistics.
  before=ds.get_normalizer().get_input_stats()
  for key in ['action','obs']:ds.replay_buffer[key][~ds.normalizer_frames]=1e5
  after=ds.get_normalizer().get_input_stats()
  for key in before:
   for stat in before[key]:assert np.array_equal(before[key][stat].detach().numpy(),after[key][stat].detach().numpy())
  audit=dict(name=job['name'],**ds.audit)
 sample=ds[0];assert sample['action'].shape==(16,10) and sample['obs'].shape==(16,23)
 normalizer=ds.get_normalizer();assert all(np.isfinite(normalizer[k].params_dict['scale'].detach().numpy()).all() for k in ['action','obs'])
 reports.append(audit);print(json.dumps(audit),flush=True)
(root/'results/official500_validation.json').write_text(json.dumps(reports,indent=2)+'\n')

"""Audit phase cuts with source-frame plots and simulator replay clips."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
import h5py
import numpy as np
from gap.phases import PHASES

COLORS = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    m = json.loads(Path(args.manifest).read_text())
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    indices = list(dict.fromkeys([0, min(10, len(m["pool"]) - 1), len(m["pool"]) - 1]))
    demos = [m["pool"][i] for i in indices][:args.n]
    env = None
    if args.video:
        import robomimic.utils.obs_utils as ou
        import robomimic.utils.env_utils as eu
        import robomimic.utils.file_utils as fu
        ou.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": ["robot0_eef_pos"], "rgb": []}})
        env = eu.create_env_from_metadata(env_meta=fu.get_env_metadata_from_dataset(m["dataset"]), render=False, render_offscreen=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sections = []
    with h5py.File(m["dataset"], "r") as f:
        for demo in demos:
            r = m["records"][demo]; seg = r["segments"]; n = r["length"]
            d = f["data"][demo]; pos = d["obs/robot0_eef_pos"][:]
            fig, axes = plt.subplots(3, 1, figsize=(11, 7), constrained_layout=True)
            rows, bars = [], []
            for k, p in enumerate(PHASES):
                a, b = seg[p]; kept = demo in m["selected"][p]
                axes[0].plot(pos[a:b, 0], pos[a:b, 1], color=COLORS[k], label=p)
                axes[0].scatter(pos[a, 0], pos[a, 1], color=COLORS[k])
                for ax in axes[1:]:
                    ax.axvspan(a, b, color=COLORS[k], alpha=0.2 if kept else 0.05)
                rows.append(f"<tr><td>{p}</td><td>[{a}, {b})</td><td>{b-a}</td><td>{'KEEP' if kept else 'DROP'}</td></tr>")
                bars.append(f'<span style="width:{100*(b-a)/n}%;background:{COLORS[k]};opacity:{1 if kept else .25}">{p}</span>')
            axes[0].set(xlabel="eef X (m)", ylabel="eef Y (m)", title=f"{demo}: original source trajectory")
            axes[0].legend(); axes[0].axis("equal")
            axes[1].plot(pos[:, 2], label="eef Z"); axes[1].plot(d["obs/object"][:, m["annotation"]["object_pos_start"] + 2], label="object Z"); axes[1].legend()
            axes[2].plot(d["actions"][:, -1], label="gripper command")
            axes[2].scatter(m["starts"][demo], np.full(len(m["starts"][demo]), -1.15), s=2, label="admitted window starts")
            axes[2].set(xlabel="source timestep", ylabel="command"); axes[2].legend()
            fig.savefig(out / f"{demo}.png", dpi=140); plt.close(fig)
            videos = ""
            if env is not None:
                import imageio.v2 as iio
                from PIL import Image, ImageDraw
                initial = {"states": d["states"][0], "model": d.attrs["model_file"]}
                if "ep_meta" in d.attrs: initial["ep_meta"] = d.attrs["ep_meta"]
                env.reset(); env.reset_to(initial)
                with ExitStack() as stack:
                    full = stack.enter_context(iio.get_writer(str(out / f"{demo}_full.mp4"), fps=20))
                    clips = {p: stack.enter_context(iio.get_writer(str(out / f"{demo}_{p}.mp4"), fps=20)) for p in PHASES}
                    for t in range(n):
                        env.reset_to({"states": d["states"][t]})
                        frames = [env.render(mode="rgb_array", height=256, width=256, camera_name=c) for c in ["agentview", "robot0_eye_in_hand"]]
                        frame = Image.fromarray(np.concatenate(frames, axis=1))
                        p = next(p for p in PHASES if seg[p][0] <= t < seg[p][1])
                        draw = ImageDraw.Draw(frame); draw.rectangle([0, 0, 512, 25], fill="black")
                        kept = demo in m["selected"][p]
                        draw.text((8, 7), f"{demo} | t={t}/{n} | {p} | {'KEEP' if kept else 'DROP'}", fill=COLORS[PHASES.index(p)])
                        full.append_data(np.asarray(frame)); clips[p].append_data(np.asarray(frame))
                videos = f'<video controls width="720" src="{demo}_full.mp4"></video><p>Clips: ' + " | ".join(f'<a href="{demo}_{p}.mp4">{p}</a>' for p in PHASES) + "</p>"
            sections.append(f'<section><h2>{demo}</h2><div class="bar">{"".join(bars)}</div><table><tr><th>Phase</th><th>Source frames</th><th>Count</th><th>Selection</th></tr>{"".join(rows)}</table><img src="{demo}.png" width="900">{videos}</section>')
    page = f'''<!doctype html><meta charset="utf-8"><title>GAP phase cuts</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:40px auto;background:#fafafa;color:#222}}section{{margin:40px 0;padding:24px;background:white;border:1px solid #ddd}}td,th{{padding:8px 20px;text-align:left}}.bar{{display:flex;color:white;height:35px;margin:15px 0}}.bar span{{overflow:hidden;padding-top:6px;box-sizing:border-box}}img,video{{max-width:100%}}</style>
<h1>GAP: inspect phase cuts</h1><p>Budget (reach, grasp, transport, place): {m['budget']}. Selection seed: {m['selection_seed']}.</p>
<p>Solid = retained; faded = excluded. Clips show original source states, including excluded clips for audit. Only manifest-approved windows train the policy. Clips are never concatenated for training.</p>
<p>Placement boundaries use final object XY offline; this is not a policy input. Manually audit these heuristic labels before a full study.</p>{''.join(sections)}'''
    (out / "index.html").write_text(page)
    print(out / "index.html")


if __name__ == "__main__":
    main()

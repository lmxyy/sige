"""Dump which 16x16 tokens each policy selects (for figures; no plotting deps on the GPU machine).

    python dump_selection.py --output_dir outputs/token_select/a100 --prompts 0 1 2 --k 32

Writes selection_p<i>_r<ratio>.npz with the 16x16 edit mask, the attention score of every token toward the
edited tokens (both directions), and the selected token sets of attn / attnrev / random / near / tiletok4,
at the reference-pass timesteps of SDEdit's first, middle and last step.
"""

import argparse
import copy
import os

import numpy as np
import torch
from PIL import Image

from edits import make_stroke_edit
from sige_sdxl.patch import TokenPolicy
from sige_sdxl.pipeline import SIGESDXLEditor, compute_masks, pil_to_tensor
from token_select import PROMPTS


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--edit_ratios", type=float, nargs="+", default=[0.1])
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--output_dir", default="outputs/token_select/a100")
    p.add_argument("--model_id", default="stabilityai/stable-diffusion-xl-base-1.0")
    args = p.parse_args()
    ed = SIGESDXLEditor(args.model_id, "cuda", text_encoders_on_cpu=True)
    sched = copy.deepcopy(ed.pipe.scheduler)
    sched.set_timesteps(50)
    ts = sched.timesteps[10:]  # strength 0.8 -> 40 denoising steps
    steps = {"first": int(ts[0]), "middle": int(ts[len(ts) // 2]), "last": int(ts[-1])}
    for pi in args.prompts:
        init = Image.open(os.path.join(args.output_dir, "prompt%d_original.png" % pi)).convert("RGB")
        ctx, added = ed._conditioning(PROMPTS[pi], "", args.res, args.res)
        for ratio in args.edit_ratios:
            edited = make_stroke_edit(init, ratio, seed=0)
            masks, _ = compute_masks(pil_to_tensor(init).cuda(), pil_to_tensor(edited).cuda())
            z0 = ed.encode_image(pil_to_tensor(init).cuda())
            noise = torch.randn(z0.shape, generator=torch.Generator().manual_seed(1000)).cuda()
            out = {"mask16": masks[(16, 16)].cpu().numpy()}
            for sname, t in steps.items():
                tt = torch.tensor(t, device="cuda")
                z = ed.pipe.scheduler.add_noise(z0, noise, tt.reshape(1)).repeat(2, 1, 1, 1)
                z = sched.scale_model_input(z, tt)

                def call(zz):
                    return ed.pipe.unet(zz, tt, encoder_hidden_states=ctx, added_cond_kwargs=added, return_dict=False)[0]

                for name in ["attn", "attnrev", "random", "near", "tiletok"]:
                    pol = TokenPolicy(name, k=args.k, block=4, seed=1000 * pi + int(100 * ratio))
                    ed.sige.set_token_policy(pol)
                    ed._setup_sparse("sige_conv_attn", call, z, masks)
                    st = ed.sige.selection_stats[(16, 16)]
                    sel = np.zeros(256, bool)
                    sel[st["idx"].cpu().numpy()] = True
                    out["%s_%s" % (sname, name)] = sel.reshape(16, 16)
                    if name == "attn":
                        A = ed.sige.aggregated_attention((16, 16))
                        m = masks[(16, 16)].reshape(-1).float()
                        out["%s_score_attn" % sname] = (A @ m).reshape(16, 16).cpu().numpy()
                        out["%s_score_attnrev" % sname] = (m @ A).reshape(16, 16).cpu().numpy()
                    ed.sige.set_mode("dense")
                    ed.sige.clear_cache()
            path = os.path.join(args.output_dir, "selection_p%d_r%.2f.npz" % (pi, ratio))
            np.savez(path, **out)
            print("wrote", path)


if __name__ == "__main__":
    main()

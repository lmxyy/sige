"""Attention-guided token caching vs. tile / random / nearest token selection for SIGE-SDXL.

At the 16x16 transformer level (60 of SDXL's 70 transformer blocks at 512 px) SIGE recomputes the tokens
of the 4x4 tiles that overlap the edit mask. This script replaces that choice by a token policy:

    exact       only the edit-mask tokens
    attn_k      edit mask + the k tokens that attend most to the edited tokens in the reference pass
    attnrev_k   edit mask + the k tokens the edited tokens attend to most (reverse direction)
    random_k    edit mask + k random tokens (does attention-based picking matter?)
    near_k      edit mask + the k nearest tokens (nearness with the same token budget)
    tiletok_b   tokens of the b x b tiles that overlap the mask (nearness by tiles, token engine)
    sige_tile_b SIGE's own engine with transformer tile size b at every level (the earlier ablation)

Everything else (convs, 32x32 transformers with SIGE tiles of 4) is unchanged, so the methods differ only
in which 16x16 tokens are recomputed. For each (prompt, edit ratio, method) we record the U-Net MACs and
latency (one CFG call on the edited latent, as in benchmark.py), the number of recomputed tokens, and
PSNR / LPIPS of the full SDEdit output vs. dense SDXL (whole image and inside the edit region).

    python token_select.py --output_dir outputs/token_select/a100              # quality + speed sweep
    python token_select.py --breakdown --output_dir outputs/token_select/a100  # detailed cost breakdown
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from PIL import Image

from edits import make_stroke_edit
from metrics import lpips, psnr
from sige_sdxl.patch import TokenPolicy
from sige_sdxl.pipeline import SIGESDXLEditor

PROMPTS = [
    "a photograph of a cozy wooden cabin by a lake in the mountains, highly detailed",
    "a photograph of a city street at dusk with cars and storefronts, highly detailed",
    "a photograph of a bowl of fruit on a wooden kitchen table, natural light, highly detailed",
    "a photograph of a red vintage car parked in front of a brick building, highly detailed",
    "a photograph of a golden retriever sitting in a sunny park, highly detailed",
]


def methods(ks, tiles, policies):
    """(tag, config, TokenPolicy or None, transformer tile size)."""
    out = [("dense", "dense", None, 4), ("sige_conv", "sige_conv", None, 4)]
    for b in tiles:
        out.append(("sige_tile%d" % b, "sige_conv_attn", TokenPolicy("tile"), b))
    for b in tiles:
        out.append(("tiletok%d" % b, "sige_conv_attn", TokenPolicy("tiletok", block=b), 4))
    out.append(("exact", "sige_conv_attn", TokenPolicy("exact"), 4))
    for pol in policies:
        for k in ks:
            out.append(("%s_k%d" % (pol, k), "sige_conv_attn", TokenPolicy(pol, k=k), 4))
    return out


def region_metrics(out, ref, region, device):
    """PSNR / LPIPS inside the edit region's bounding box (the global numbers are diluted by the
    preserved background)."""
    ys, xs = np.nonzero(region)
    if len(ys) == 0:
        return None, None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # LPIPS (AlexNet) needs a reasonably sized crop
    pad = max(0, 64 - (y1 - y0)) // 2 + 1, max(0, 64 - (x1 - x0)) // 2 + 1
    H, W = region.shape
    y0, y1 = max(0, y0 - pad[0]), min(H, y1 + pad[0])
    x0, x1 = max(0, x0 - pad[1]), min(W, x1 + pad[1])
    a, b = out.crop((x0, y0, x1, y1)), ref.crop((x0, y0, x1, y1))
    return psnr(a, b), lpips(a, b, device)


def load_original(editor, prompt_idx, prompt, res, orig_dirs, out_dir):
    path = os.path.join(out_dir, "prompt%d_original.png" % prompt_idx)
    if os.path.exists(path):
        return Image.open(path).convert("RGB")
    for d in orig_dirs:
        cand = os.path.join(d, "prompt%d" % prompt_idx, str(res), "original.png")
        if os.path.exists(cand):
            img = Image.open(cand).convert("RGB")
            break
    else:
        print("Generating original image for prompt %d..." % prompt_idx)
        img = editor.generate(prompt, size=res, seed=0)
    img.save(path)
    return img


def done_keys(csv_path):
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path) as f:
        return {(int(r["prompt"]), float(r["target_ratio"]), r["method"]) for r in csv.DictReader(f)}


def append_row(csv_path, row, fields):
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


FIELDS = ["prompt", "target_ratio", "edit_ratio", "method", "policy", "k", "tile", "n_edit_tokens", "n_sel_tokens",
          "n_all_tokens", "gmacs", "latency_ms", "latency_std_ms", "macs_reduction", "speedup", "edit_step_ms",
          "ref_step_ms", "edit_wall_s", "psnr_vs_dense", "lpips_vs_dense", "psnr_region", "lpips_region"]


def sweep(editor, args):
    csv_path = os.path.join(args.output_dir, "results.csv")
    done = done_keys(csv_path)
    img_dir = os.path.join(args.output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    meths = methods(args.ks, args.tiles, args.policies)
    for ratio in args.edit_ratios:
        for pi in args.prompts:
            prompt = PROMPTS[pi]
            init = load_original(editor, pi, prompt, args.res, args.orig_dirs, args.output_dir)
            edited = make_stroke_edit(init, ratio, seed=0)
            tag = "p%d_r%.2f" % (pi, ratio)
            edited.save(os.path.join(img_dir, tag + "_edited.png"))
            diff = np.abs(np.asarray(init, np.float32) - np.asarray(edited, np.float32)).max(-1) > 0.02 * 255
            dense_prof = dense_img = None
            for name, cfg, pol, tile in meths:
                if (pi, ratio, name) in done and name != "dense":
                    continue
                editor.sige.set_attn_block_size(tile)
                editor.sige.set_token_policy(pol if pol is not None else TokenPolicy("tile"))
                if pol is not None and pol.name in ("random", "near"):
                    pol.seed = 1000 * pi + int(100 * ratio)
                prof = editor.profile_unet(init, edited, prompt, cfg, repeats=args.repeats)
                img_path = os.path.join(img_dir, "%s_%s.png" % (tag, name))
                t0 = time.perf_counter()
                if name == "dense" and os.path.exists(img_path) and (pi, ratio, name) in done:
                    out_img, r = Image.open(img_path).convert("RGB"), None
                else:
                    r = editor.edit(init, edited, prompt, config=cfg, strength=args.strength, steps=args.steps,
                                    guidance=args.guidance, seed=1000, preserve_unedited=True)
                    out_img = r.image
                    out_img.save(img_path)
                wall = time.perf_counter() - t0
                row = dict(prompt=pi, target_ratio=ratio, method=name, tile=tile, edit_wall_s=wall, **prof)
                row["policy"] = pol.name if pol is not None else cfg
                row["k"] = pol.k if pol is not None else ""
                if r is not None:
                    row["edit_step_ms"] = float(np.mean(r.unet_ms[2:]))
                    if r.full_ms:
                        row["ref_step_ms"] = float(np.mean(r.full_ms[2:]))
                if name == "dense":
                    dense_prof, dense_img = prof, out_img
                    if (pi, ratio, name) in done:
                        continue
                else:
                    row["macs_reduction"] = dense_prof["gmacs"] / prof["gmacs"]
                    row["speedup"] = dense_prof["latency_ms"] / prof["latency_ms"]
                    row["psnr_vs_dense"] = psnr(out_img, dense_img)
                    row["lpips_vs_dense"] = lpips(out_img, dense_img, args.device)
                    row["psnr_region"], row["lpips_region"] = region_metrics(out_img, dense_img, diff, args.device)
                append_row(csv_path, row, FIELDS)
                print(" | ".join("%s=%s" % (k, ("%.4g" % row[k]) if isinstance(row.get(k), float) else row.get(k))
                                 for k in ("prompt", "target_ratio", "method", "n_sel_tokens", "gmacs", "latency_ms",
                                           "speedup", "psnr_vs_dense", "lpips_vs_dense", "psnr_region")), flush=True)
    print("Wrote", csv_path)


def breakdown(editor, args):
    csv_path = os.path.join(args.output_dir, "breakdown.csv")
    pi = args.prompts[0]
    prompt = PROMPTS[pi]
    init = load_original(editor, pi, prompt, args.res, args.orig_dirs, args.output_dir)

    # Process cold start: the very first U-Net calls after loading the model (CUDA context, kernel module
    # loading, cuBLAS / cuDNN handle and heuristics, caching allocator growth).
    editor.sige.set_config("dense")
    editor.sige.set_mode("dense")
    from sige_sdxl.pipeline import pil_to_tensor
    z = editor.encode_image(pil_to_tensor(init).to(editor.device)).repeat(2, 1, 1, 1)
    ctx, added = editor._conditioning(prompt, "", args.res, args.res)
    tt = torch.tensor(500, device=editor.device)
    cold = []
    for _ in range(6):
        editor._sync()
        t0 = time.perf_counter()
        editor.pipe.unet(z, tt, encoder_hidden_states=ctx, added_cond_kwargs=added, return_dict=False)
        editor._sync()
        cold.append((time.perf_counter() - t0) * 1e3)
    with open(os.path.join(args.output_dir, "cold_start.csv"), "w") as f:
        f.write("call,dense_latency_ms\n" + "".join("%d,%.2f\n" % (i + 1, v) for i, v in enumerate(cold)))
    print("cold start (dense, ms):", ["%.1f" % v for v in cold])

    rows = []
    sel_methods = [m for m in methods(args.ks, args.tiles, args.policies)
                   if m[0] in args.breakdown_methods or not args.breakdown_methods]
    for ratio in args.edit_ratios:
        edited = make_stroke_edit(init, ratio, seed=0)
        for name, cfg, pol, tile in sel_methods:
            editor.sige.set_attn_block_size(tile)
            editor.sige.set_token_policy(pol if pol is not None else TokenPolicy("tile"))
            if pol is not None and pol.name in ("random", "near"):
                pol.seed = 1000 * pi + int(100 * ratio)
            row = editor.cost_breakdown(init, edited, prompt, cfg, repeats=args.repeats)
            row.update(target_ratio=ratio, method=name, prompt=pi)
            rows.append(row)
            print(name, ratio, {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Reference-pass (full) cost: plain vs. with attention capture at 16x16.
    edited = make_stroke_edit(init, 0.1, seed=0)
    ref_rows = []
    for name, pol in [("ref_plain", TokenPolicy("tile")), ("ref_capture_attn", TokenPolicy("attn", k=32))]:
        editor.sige.set_attn_block_size(4)
        editor.sige.set_token_policy(pol)
        editor.sige.set_config("sige_conv_attn")
        editor.sige.set_mode("full")
        ts = []
        for i in range(args.repeats + 3):
            editor.sige.reset_attention()
            editor._sync()
            t0 = time.perf_counter()
            editor.pipe.unet(z, tt, encoder_hidden_states=ctx, added_cond_kwargs=added, return_dict=False)
            editor._sync()
            ts.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        from sige_sdxl.pipeline import compute_masks
        masks, _ = compute_masks(pil_to_tensor(init).to(editor.device), pil_to_tensor(edited).to(editor.device))
        editor.sige.set_masks(masks)
        editor._sync()
        sel_ms = (time.perf_counter() - t0) * 1e3
        editor.sige.set_mode("dense")
        editor.sige.clear_cache()
        ref_rows.append((name, float(np.mean(ts[3:])), float(np.std(ts[3:])), sel_ms))
    with open(os.path.join(args.output_dir, "reference_pass.csv"), "w") as f:
        f.write("variant,full_pass_ms,full_pass_std_ms,set_masks_and_select_ms\n")
        f.write("".join("%s,%.2f,%.2f,%.2f\n" % r for r in ref_rows))
    print("reference pass:", ref_rows)
    print("Wrote", csv_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=int, nargs="+", default=list(range(len(PROMPTS))))
    p.add_argument("--edit_ratios", type=float, nargs="+", default=[0.1])
    p.add_argument("--ks", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    p.add_argument("--tiles", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--policies", nargs="+", default=["attn", "random", "near", "attnrev"])
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--strength", type=float, default=0.8)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--orig_dirs", nargs="*", default=[], help="dirs with prompt<i>/<res>/original.png to reuse")
    p.add_argument("--breakdown", action="store_true")
    p.add_argument("--breakdown_methods", nargs="*", default=[])
    p.add_argument("--output_dir", default="outputs/token_select")
    p.add_argument("--model_id", default="stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--device", default="cuda")
    p.add_argument("--text_encoders_on_cpu", action="store_true")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    editor = SIGESDXLEditor(args.model_id, args.device, text_encoders_on_cpu=args.text_encoders_on_cpu)
    if args.breakdown:
        breakdown(editor, args)
    else:
        sweep(editor, args)


if __name__ == "__main__":
    main()

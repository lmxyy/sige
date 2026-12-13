"""Correctness checks for the token-selection path (attention-guided token caching).

Uses the tiny SDXL-architecture U-Net from test_equivalence.py (transformers at 16x16 and 8x8 for a
32x32 latent) and applies the token policies at 16x16:

 1. exact policy, unedited input, all-active mask  -> equals dense
 2. exact policy, unedited input, partial mask     -> equals dense (unselected tokens come from the cache)
 3. tiletok b=4 (token engine) == tile b=4 (SIGE gather/scatter kernels) on an edited input: same token
    set through two different engines
 4. attn / attnrev / random / near select exactly n_edit + k tokens, attention rows sum to 1, and with
    k = all remaining tokens they equal the all-tokens result
"""

import argparse

import torch

from sige.utils import downsample_mask
from sige_sdxl import patch_unet
from sige_sdxl.patch import TokenPolicy
from test_equivalence import make_inputs, rel_err, tiny_sdxl_unet


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(0)
    dev = args.device
    res = 32
    unet = tiny_sdxl_unet().to(dev).eval()
    sige = patch_unet(unet, attn_block_size=4)
    sige.set_config("sige_conv_attn")
    x, t, kw = make_inputs(unet, 2, res, dev, 32)

    def run(mode, inp):
        sige.set_mode(mode)
        return unet(inp, t, **kw).sample

    x_edit = x.clone()
    s, e = res // 8, res // 8 + res // 6
    x_edit[:, :, s:e, s:e] += 1.5 * torch.randn_like(x_edit[:, :, s:e, s:e])
    edit_mask = torch.zeros(res, res, dtype=torch.bool, device=dev)
    edit_mask[s:e, s:e] = True
    full_mask = torch.ones(res, res, dtype=torch.bool, device=dev)

    def sparse(policy, inp, mask):
        sige.set_token_policy(policy)
        sige.set_mode("full")
        sige.reset_attention()
        run("full", x)
        sige.set_masks(downsample_mask(mask, min_res=(4, 4), dilation=1))
        out = run("sparse", inp)
        stats = dict(next(iter(sige.selection_stats.values()), {}))
        return out, stats

    dense_x = run("dense", x)
    ok = True

    def check(name, err, tol=1e-4):
        nonlocal ok
        flag = "ok" if err <= tol else "FAIL"
        ok &= err <= tol
        print("  %-55s %.2e  %s" % (name, err, flag))

    out, _ = sparse(TokenPolicy("exact", res=(16,)), x, full_mask)
    check("1 exact, unedited, all-active vs dense", rel_err(out, dense_x))
    out, st = sparse(TokenPolicy("exact", res=(16,)), x, edit_mask)
    check("2 exact, unedited, partial vs dense (%d/%d tokens)" % (st["n_sel"], st["n_all"]), rel_err(out, dense_x))

    out_tile, _ = sparse(TokenPolicy("tile"), x_edit, edit_mask)
    out_tt, st = sparse(TokenPolicy("tiletok", block=4, res=(16,)), x_edit, edit_mask)
    check("3 tiletok4 (token engine) vs tile4 (SIGE kernels), edited", rel_err(out_tt, out_tile))

    out_all, _ = sparse(TokenPolicy("tiletok", block=16, res=(16,)), x_edit, edit_mask)
    for name in ("attn", "attnrev", "random", "near"):
        out, st = sparse(TokenPolicy(name, k=7, res=(16,)), x_edit, edit_mask)
        good = st["n_sel"] == st["n_edit"] + 7
        ok &= good
        print("  4 %-8s k=7 selects n_edit + k = %d + 7 -> %d  %s" % (name, st["n_edit"], st["n_sel"], "ok" if good else "FAIL"))
        out, st = sparse(TokenPolicy(name, k=10_000, res=(16,)), x_edit, edit_mask)
        check("4 %s k=all vs all tokens" % name, rel_err(out, out_all))
    sige.set_token_policy(TokenPolicy("attn", k=7, res=(16,)))
    sige.set_mode("full")
    sige.reset_attention()
    run("full", x)
    A = sige.aggregated_attention((16, 16))
    check("4 attention map rows sum to 1", (A.sum(1) - 1).abs().max().item(), 1e-4)

    print("\nALL TOKEN CHECKS PASSED" if ok else "\nSOME TOKEN CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

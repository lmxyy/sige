# Attention-guided token selection

An extension of SIGE-SDXL that changes **which transformer tokens are recomputed** for an edit. SIGE picks them
with spatial tiles; this picks them with the attention map of the reference pass.

## Why

At 512 px, 62% of SDXL's MACs are spent in the 60 transformer blocks on the 16×16 grid (256 tokens), and the
attention tile size is what sets the speedup (2 / 4 / 8 → 2.02× / 1.67× / 1.07× on an A100). Tiles choose tokens
by nearness and in coarse steps: at a 10% edit they recompute 80, 128 or 256 of the 256 tokens. Nearness suits
convolutions, whose receptive field is local. In a transformer block an edit spreads through attention, which is
global.

## How it works

1. **Record attention in the reference pass.** During the dense (`full`) pass on the original latent, every
   transformer at the selection level records its self-attention probabilities, averaged over heads, both
   guidance branches and its blocks. `SIGEUNet.aggregated_attention((16, 16))` averages them over the layers into
   one 256×256 matrix `A`, where `A[i, j]` is how much token `i` attends to token `j`.
2. **Score the tokens.** With `E` the tokens inside the edit mask at 16×16, each token `i ∉ E` gets the score
   `s_i = Σ_{j∈E} A[i, j]`: the attention it pays to the edited tokens.
3. **Recompute `E` plus the top `k`.** In sparse mode, those tokens get new queries, keys and values. Their keys
   and values are written into the cached ones, and their outputs are scattered into the cached feature map,
   exactly like SIGE's active tokens. Since the set is not tile-aligned, tokens are gathered and scattered by
   index (`SIGETransformer2D._sparse_token_forward`).
4. **Refresh every step.** The selection is recomputed at every denoising step from that step's reference pass.

Everything else is unchanged from SIGE (conv+attn): convolutions (tile 6), the 32×32 transformers (tile 4), the
sampler, masks and metrics. For a tile-aligned token set, the index path reproduces SIGE's tile results.

Overhead (A100, 512 px): recording attention adds 6 ms to the reference pass (180 → 186 ms, +3.3%), and picking the
tokens adds about 1 ms when the masks are set. Neither is part of the sparse pass.

## Policies

`sige_sdxl.patch.TokenPolicy(name, k=..., res=(16,))` chooses how the transformers at grid size `res` select
tokens:

| Policy | Tokens recomputed | Role |
|---|---|---|
| `tile` | SIGE's tiles (default, unchanged behaviour) | baseline |
| `tiletok` | tokens of the `block`×`block` tiles that overlap the mask, via the index path | sanity check |
| `exact` | edit-mask tokens only (k = 0) | lower bound |
| `attn` | edit mask + `k` tokens that attend most to it | **the method** |
| `random` | edit mask + `k` random tokens | control: same cost as `attn` |
| `near` | edit mask + `k` tokens nearest to it | distance with an exact budget |
| `attnrev` | edit mask + `k` tokens it attends to most | reverse direction |

## Tutorial

Setup is the same as the main [README](README.md) (`pip install -e .` in the repo root, then work in `sdxl/`).

**1. Check correctness** (CPU, tiny random U-Net, seconds):

```bash
python test_token_select.py --device cpu
```

It checks that the index path equals dense SDXL when nothing is edited, that it reproduces SIGE's tile kernels
for a tile-aligned set, that each policy selects exactly `n_edit + k` tokens, and that every attention row sums
to 1.

**2. Edit one image:**

```bash
python run.py --init_img original.png --edited_img edited.png --size 512 --preserve_unedited \
  --prompt "a photograph of a cozy wooden cabin by a lake in the mountains, highly detailed" \
  --configs dense sige_conv_attn --token_policy attn --k 64
```

`--token_policy` and `--k` only affect `sige_conv_attn`. They apply to SDXL's lowest transformer level, 16×16 at
512 px and 32×32 at 1024 px. The output reports the latency, how many tokens were recomputed, and PSNR / LPIPS
against dense SDXL.

**3. From Python:**

```python
from sige_sdxl.patch import TokenPolicy
from sige_sdxl.pipeline import SIGESDXLEditor

editor = SIGESDXLEditor(text_encoders_on_cpu=True)
editor.sige.set_token_policy(TokenPolicy("attn", k=64))     # before edit(): the reference pass records attention
out = editor.edit(init, edited, prompt, config="sige_conv_attn", preserve_unedited=True)
out.image.save("edit.png")
print(out.n_edit_tokens, out.n_selected[0])                 # edit-mask tokens, tokens recomputed
```

**4. Reproduce the experiments** (~1.5 h on an A100; run it in tmux / nohup on a remote machine):

```bash
bash run_token_select.sh              # sweep + cost breakdown -> outputs/token_select/<gpu>/
python make_token_tables.py outputs/token_select/<gpu>    # tables.md / tables.tex
python make_token_figures.py outputs/token_select/<gpu>   # figures/
python make_token_report.py outputs/token_select/<gpu>    # the report's LaTeX tables
```

The sweep covers 3 prompts × edits of 5 / 10 / 20% × 29 methods: dense, SIGE (conv), SIGE tiles 2 / 4 / 8, tiles at
16×16 via the index path, edit mask only, and `attn` / `random` / `near` / `attnrev` with k = 8, 16, 32, 64, 128.
Each row records MACs, latency (one CFG U-Net call at t = 500, 3 warm-up + 10 timed runs), the number of
recomputed tokens, and PSNR / LPIPS of the full SDEdit output against dense SDXL. The breakdown profiles one U-Net
call per method: kernel time by category, GPU idle time, kernel count, warm-up, and time per module.
Finished rows are skipped on rerun.

## Results (A100, 512 px, 10% edit, mean over 3 prompts)

Raw data, tables and figures are in [`ablation_results/token_select/a100/`](ablation_results/token_select/a100/)
([`tables.md`](ablation_results/token_select/a100/tables.md)).

| Selection | Tokens | Speedup | PSNR ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Tiles, size 2 | 80 | 2.02× | 24.98 | 0.073 |
| Tiles, size 4 (SIGE default) | 128 | 1.67× | 28.34 | 0.049 |
| Tiles, size 8 | 256 | 1.07× | 27.90 | 0.054 |
| Edit mask only | 59 | 2.15× | 24.37 | 0.085 |
| **Attention, k = 64** | 123 | 1.69× | 28.84 | 0.045 |
| Random, k = 64 | 123 | 1.69× | 24.32 | 0.083 |

- **The attention map finds the useful tokens.** With the same budget, random selection is no better than the
  edit mask alone. Over all edits, prompts and k (45 pairs), attention beats random in 35, by 1.4 dB on average.
- **Attention matches tiles at equal cost.** The +0.5 dB at a 10% edit is within the spread across prompts
  (±2.5 dB).
- **The budget is continuous.** At a 22.3% edit, tiles of size 4 recompute 69% of the grid (1.28×); attention with
  k = 64 runs at 1.41× with nearly the same LPIPS (0.083 vs. 0.080). At a 5.9% edit all methods are within noise.
- **Distance is about as good.** Adding the k nearest tokens performs similarly (attention better in 29 of 45
  pairs), because the tokens that attend most to an edit are mostly next to it.
- **Where the time goes.** In the sparse pass, GEMMs take 73–78% of GPU time. Gather/scatter is 4–5% and GPU idle
  time from kernel launches is about 2 ms per call. The gap between MACs reduction and speedup comes mostly from
  GEMMs being less efficient on few tokens (7.2 vs. 9.1 GMACs/ms for dense).

PSNR / LPIPS measure agreement with dense SDXL, not image quality. When an edit is turned into a new object
(prompt 2), small changes in the recomputed tokens change its shape and shift the scores by a few dB.

## Files

| File | What it does |
|---|---|
| `sige_sdxl/modules.py` | `SIGETransformer2D`: attention capture in the full pass, index-based sparse path (`sel_idx`) |
| `sige_sdxl/patch.py` | `TokenPolicy`, selection (`SIGEUNet.set_token_policy`, `apply_token_policy`, `_select`), `set_attn_block_size` |
| `sige_sdxl/pipeline.py` | per-step refresh in `edit()`, token counts in `profile_unet()`, `cost_breakdown()` |
| `test_token_select.py` | correctness checks |
| `token_select.py` | sweep (`results.csv`) and cost breakdown (`breakdown.csv`, `reference_pass.csv`, `cold_start.csv`) |
| `dump_selection.py` | selected token sets and attention scores per policy (`selection_*.npz`) |
| `run_token_select.sh` | runs all of the above |
| `make_token_tables.py`, `make_token_figures.py`, `make_token_report.py` | tables, figures, report tables |

## Limitations

The selection only applies to the 16×16 level (at 512 px) with a fixed k, and was evaluated on one GPU (A100),
three prompts and synthetic strokes. Choosing k from the edit size and extending the selection to the 32×32
transformers are natural next steps.

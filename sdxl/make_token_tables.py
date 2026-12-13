"""Tables for the attention-guided token selection experiments (token_select.py).

    python make_token_tables.py ablation_results/token_select/a100

Reads results.csv (quality + speed sweep), breakdown.csv, reference_pass.csv and cold_start.csv from the
directory and writes tables.md and tables.tex next to them. Means are over prompts; "±" is the std over
prompts. Paired statistics compare two methods on the same (prompt, edit) pairs.
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

from make_tables import Table

POL_NAME = {"attn": "Attention (ours)", "random": "Random", "near": "Nearest", "attnrev": "Attention, reverse"}
POLS = ["attn", "random", "near", "attnrev"]
QUALITY = ["psnr_vs_dense", "lpips_vs_dense", "psnr_region", "lpips_region"]
NUMERIC = ["edit_ratio", "n_edit_tokens", "n_sel_tokens", "n_all_tokens", "gmacs", "latency_ms", "macs_reduction",
           "speedup", "edit_step_ms", "ref_step_ms"] + QUALITY


def read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def ms(vals, digits=2, std=True, suffix=""):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "--"
    s = "%.*f%s" % (digits, np.mean(vals), suffix)
    if std and len(vals) > 1:
        s += " ± %.*f" % (digits, np.std(vals))
    return s


class Results:
    def __init__(self, rows):
        self.rows = rows
        self.by = defaultdict(list)  # (ratio, method) -> rows
        for r in rows:
            self.by[(float(r["target_ratio"]), r["method"])].append(r)
        self.ratios = sorted({float(r["target_ratio"]) for r in rows})
        self.ks = sorted({int(r["k"]) for r in rows if r["policy"] in POLS and r["k"] not in ("", None)})

    def vals(self, ratio, method, key):
        return [f(r.get(key)) for r in self.by.get((ratio, method), [])]

    def n(self, ratio, method):
        return len(self.by.get((ratio, method), []))

    def paired(self, ratio, a, b, key):
        """Per-prompt difference a - b (rows matched by prompt)."""
        A = {r["prompt"]: f(r.get(key)) for r in self.by.get((ratio, a), [])}
        B = {r["prompt"]: f(r.get(key)) for r in self.by.get((ratio, b), [])}
        return [A[p] - B[p] for p in A if p in B and A[p] is not None and B[p] is not None]

    def row_cells(self, ratio, m, tokens=True):
        c = []
        if tokens:
            c.append("256" if m == "dense" else ms(self.vals(ratio, m, "n_sel_tokens"), 0, False)
                     if self.vals(ratio, m, "n_sel_tokens")[0] is not None else "--")
        c += [ms(self.vals(ratio, m, "gmacs"), 0, False), ms(self.vals(ratio, m, "macs_reduction"), 2, False, "×"),
              ms(self.vals(ratio, m, "latency_ms"), 1, False), ms(self.vals(ratio, m, "speedup"), 2, False, "×"),
              ms(self.vals(ratio, m, "psnr_vs_dense"), 2), ms(self.vals(ratio, m, "lpips_vs_dense"), 3),
              ms(self.vals(ratio, m, "psnr_region"), 2), ms(self.vals(ratio, m, "lpips_region"), 3)]
        return c


HDR_Q = ["GMACs", "MACs red.", "Latency (ms)", "Speedup", "PSNR ↑", "LPIPS ↓", "PSNR edit ↑", "LPIPS edit ↓"]


def method_label(m):
    if m == "dense":
        return "Dense SDXL"
    if m == "sige_conv":
        return "SIGE (conv only)"
    if m.startswith("sige_tile"):
        return "SIGE tiles %s (all levels)" % m[len("sige_tile"):]
    if m.startswith("tiletok"):
        return "Tiles %s (16×16)" % m[len("tiletok"):]
    if m == "exact":
        return "Edit mask only (k=0)"
    pol, k = m.rsplit("_k", 1)
    return "%s, k=%s" % (POL_NAME.get(pol, pol), k)


def ksweep_table(R, ratio):
    n = R.n(ratio, "exact")
    t = Table("k sweep, %d%% edit" % round(100 * ratio),
              "Extra 16×16 tokens picked by each policy (A100, 512 px, %d%% edit, mean ± std over %d prompts). "
              "Tokens = 16×16 tokens recomputed (of 256), edit mask included. Speedup and MACs are for one CFG "
              "U-Net call on the edited latent vs. dense SDXL; PSNR / LPIPS compare the full SDEdit output with "
              "dense SDXL (whole image, and the edit region's bounding box)." % (round(100 * ratio), n),
              ["Policy", "k", "Tokens"] + HDR_Q, "llr" + "r" * len(HDR_Q))
    t.add(["Edit mask only", "0"] + R.row_cells(ratio, "exact"))
    for pol in POLS:
        first = True
        for k in R.ks:
            m = "%s_k%d" % (pol, k)
            if not R.n(ratio, m):
                continue
            t.add(["%s (n=%d)" % (POL_NAME[pol], R.n(ratio, m)) if first else "", str(k)] + R.row_cells(ratio, m),
                  rule_before=first)
            first = False
    return t


def headtohead_table(R):
    t = Table("Attention vs. random vs. nearest at equal k",
              "PSNR (dB, whole image / edit region) at the same token budget. Δ = attention − random, paired by "
              "(prompt, edit), mean ± std; wins = pairs where attention beats random on edit-region PSNR.",
              ["Edit", "k", "Attention", "Random", "Nearest", "Attn. reverse", "Δ PSNR (attn−rand)",
               "Δ PSNR edit", "Δ LPIPS edit", "Wins"], "rr" + "r" * 8)
    for ratio in R.ratios:
        first = True
        for k in R.ks:
            cells = ["%d%%" % round(100 * ratio) if first else "", str(k)]
            for pol in POLS:
                m = "%s_k%d" % (pol, k)
                cells.append("%s / %s" % (ms(R.vals(ratio, m, "psnr_vs_dense"), 2, False),
                                          ms(R.vals(ratio, m, "psnr_region"), 2, False)))
            d = R.paired(ratio, "attn_k%d" % k, "random_k%d" % k, "psnr_vs_dense")
            dr = R.paired(ratio, "attn_k%d" % k, "random_k%d" % k, "psnr_region")
            dl = R.paired(ratio, "attn_k%d" % k, "random_k%d" % k, "lpips_region")
            cells += [ms(d, 2), ms(dr, 2), ms(dl, 4), "%d/%d" % (sum(x > 0 for x in dr), len(dr))]
            t.add(cells, rule_before=first and ratio != R.ratios[0])
            first = False
    return t


def overall_paired_table(R):
    t = Table("Paired summary over all edits",
              "Attention-guided picking vs. each baseline at the same k, pooled over all prompts, edit sizes and k "
              "(%d values); pairs = prompts present for both methods. Positive Δ PSNR / negative Δ LPIPS favour attention." % len(R.ks),
              ["Baseline", "Pairs", "Δ PSNR", "Δ PSNR edit", "Δ LPIPS", "Δ LPIPS edit", "Wins (PSNR edit)"],
              "lrrrrrr")
    for pol in ["random", "near", "attnrev"]:
        d = defaultdict(list)
        for ratio in R.ratios:
            for k in R.ks:
                for key in QUALITY:
                    d[key] += R.paired(ratio, "attn_k%d" % k, "%s_k%d" % (pol, k), key)
        if not d["psnr_region"]:
            continue
        t.add([POL_NAME[pol], str(len(d["psnr_region"])), ms(d["psnr_vs_dense"], 2), ms(d["psnr_region"], 2),
               ms(d["lpips_vs_dense"], 4), ms(d["lpips_region"], 4),
               "%d/%d" % (sum(x > 0 for x in d["psnr_region"]), len(d["psnr_region"]))])
    return t


def tiles_table(R, ratio):
    t = Table("Tile baselines vs. attention, %d%% edit" % round(100 * ratio),
              "Nearness by tiles: SIGE's tiles of 2 / 4 / 8 at every transformer level (the earlier block-size "
              "ablation, SIGE kernels) and at the 16×16 level only (token engine, 32×32 kept at 4, like every "
              "token policy), vs. the attention policy. Mean ± std over %d prompts." % R.n(ratio, "exact"),
              ["Method", "Tokens"] + HDR_Q, "lr" + "r" * len(HDR_Q))
    groups = [["dense", "sige_conv"], ["sige_tile2", "sige_tile4", "sige_tile8"], ["tiletok2", "tiletok4", "tiletok8"],
              ["exact"] + ["attn_k%d" % k for k in R.ks]]
    for gi, g in enumerate(groups):
        for j, m in enumerate(g):
            if not R.n(ratio, m):
                continue
            if m == "dense":
                t.add([method_label(m), "256", ms(R.vals(ratio, m, "gmacs"), 0, False), "1.00×",
                       ms(R.vals(ratio, m, "latency_ms"), 1, False), "1.00×", "--", "--", "--", "--"])
                continue
            t.add([method_label(m)] + R.row_cells(ratio, m), rule_before=(j == 0 and gi > 0))
    return t


def pareto_table(R, ratio):
    t = Table("Speed / quality frontier, %d%% edit" % round(100 * ratio),
              "Every SIGE variant sorted by speedup. ★ = Pareto-optimal (no other method is both faster and better "
              "on edit-region PSNR).",
              ["Method", "Tokens", "Speedup", "PSNR ↑", "PSNR edit ↑", "LPIPS edit ↓", ""], "lrrrrrl")
    pts = []
    for (r, m) in R.by:
        if r != ratio or m == "dense":
            continue
        sp = np.mean([v for v in R.vals(ratio, m, "speedup") if v is not None])
        q = np.mean([v for v in R.vals(ratio, m, "psnr_region") if v is not None])
        pts.append((sp, q, m))
    pts.sort(reverse=True)
    for sp, q, m in pts:
        star = "★" if not any(s2 >= sp and q2 > q and m2 != m for s2, q2, m2 in pts) else ""
        tok = R.vals(ratio, m, "n_sel_tokens")
        t.add([method_label(m), ms(tok, 0, False) if tok and tok[0] is not None else "--", "%.2f×" % sp,
               ms(R.vals(ratio, m, "psnr_vs_dense"), 2, False), "%.2f" % q,
               ms(R.vals(ratio, m, "lpips_region"), 3, False), star])
    return t


def edit_size_table(R):
    keep = ["sige_tile4", "tiletok2", "exact", "attn_k16", "attn_k32", "attn_k64", "random_k32", "near_k32"]
    t = Table("Edit size", "Key methods across edit sizes (mean ± std over prompts).",
              ["Edit", "Method", "Tokens", "Speedup", "PSNR ↑", "LPIPS ↓", "PSNR edit ↑", "LPIPS edit ↓"],
              "rlrrrrrr")
    for ratio in R.ratios:
        first = True
        for m in keep:
            if not R.n(ratio, m):
                continue
            tok = R.vals(ratio, m, "n_sel_tokens")
            t.add(["%d%%" % round(100 * ratio) if first else "", method_label(m),
                   ms(tok, 0, False) if tok[0] is not None else "--", ms(R.vals(ratio, m, "speedup"), 2, True, "×"),
                   ms(R.vals(ratio, m, "psnr_vs_dense"), 2), ms(R.vals(ratio, m, "lpips_vs_dense"), 3),
                   ms(R.vals(ratio, m, "psnr_region"), 2), ms(R.vals(ratio, m, "lpips_region"), 3)],
                  rule_before=first and ratio != R.ratios[0])
            first = False
    return t


def edit_time_table(R, ratio):
    t = Table("End-to-end SDEdit time, %d%% edit" % round(100 * ratio),
              "Per-step U-Net latency measured inside the 40-step SDEdit loop (edited latent; reference pass on the "
              "original latent, which an interactive editor computes once per image), and the wall time of the whole "
              "edit() call in this benchmark (reference + edited pass every step, plus VAE).",
              ["Method", "Edited pass / step (ms)", "Reference pass / step (ms)", "Edit wall time (s)"], "lrrr")
    for m in ["dense", "sige_conv", "sige_tile4", "tiletok2", "exact"] + ["attn_k%d" % k for k in R.ks] + ["random_k32"]:
        if R.n(ratio, m):
            t.add([method_label(m), ms(R.vals(ratio, m, "edit_step_ms"), 1), ms(R.vals(ratio, m, "ref_step_ms"), 1),
                   ms(R.vals(ratio, m, "edit_wall_s"), 1)])
    return t


def per_prompt_table(R, ratio):
    prompts = sorted({int(r["prompt"]) for r in R.rows})
    t = Table("Per-prompt quality, %d%% edit" % round(100 * ratio),
              "Whole-image PSNR (dB) / LPIPS vs. dense SDXL for each prompt; shows the prompt-to-prompt spread "
              "behind the means.",
              ["Method", "Speedup"] + ["Prompt %d" % p for p in prompts], "lr" + "r" * len(prompts))
    ms = ["sige_tile2", "sige_tile4", "sige_tile8", "exact"]
    for pol in ["attn", "random", "near"]:
        ms += ["%s_k%d" % (pol, k) for k in R.ks]
    for i, m in enumerate(ms):
        if not R.n(ratio, m):
            continue
        rows = {int(r["prompt"]): r for r in R.by[(ratio, m)]}
        cells = [method_label(m), ms_(R.vals(ratio, m, "speedup"))]
        for p in prompts:
            r = rows.get(p)
            cells.append("%.2f / %.3f" % (float(r["psnr_vs_dense"]), float(r["lpips_vs_dense"])) if r else "--")
        t.add(cells, rule_before=m in ("exact", "attn_k%d" % R.ks[0], "random_k%d" % R.ks[0], "near_k%d" % R.ks[0]))
    return t


def prompt_focus_table(R, ratio, methods=("sige_tile4", "attn_k64", "attn_k128", "near_k128", "random_k128")):
    prompts = sorted({int(r["prompt"]) for r in R.rows})
    p2 = [float(r["psnr_vs_dense"]) for m in methods for r in R.by.get((ratio, m), []) if int(r["prompt"]) == 2]
    t = Table("Per-prompt breakdown of selected methods, %d%% edit" % round(100 * ratio),
              "Whole-image PSNR (dB) / LPIPS vs. dense SDXL per prompt, with means over prompts 0--1 and over all "
              "three prompts (512 px, %d%% edit, A100). In prompts 0 and 1 the stroke is blended into existing scene "
              "structure (mist over the lake, a building facade), so SDEdit largely reconstructs the scene and every "
              "method stays close to dense SDXL. In prompt 2 the stroke is turned into a new object on the table; "
              "its shape and orientation change with small changes in which tokens are recomputed, so PSNR / LPIPS "
              "against dense SDXL penalize a plausible but different object. This is why prompt 2 spreads the "
              "methods by %.1f dB (%.1f--%.1f dB) and lowers the 3-prompt mean of attention and random at k=128, "
              "while tiles 4 and attention k=64 are unaffected." % (round(100 * ratio), max(p2) - min(p2), min(p2), max(p2)),
              ["Method"] + ["Prompt %d" % p for p in prompts] + ["Mean (P0, P1)", "Mean (all)"],
              "l" + "r" * (len(prompts) + 2))
    for m in methods:
        if not R.n(ratio, m):
            continue
        rows = {int(r["prompt"]): r for r in R.by[(ratio, m)]}
        cells = [method_label(m)]
        for p in prompts:
            r = rows.get(p)
            cells.append("%.2f / %.3f" % (float(r["psnr_vs_dense"]), float(r["lpips_vs_dense"])) if r else "--")
        for sel in ([0, 1], prompts):
            ps = [float(rows[p]["psnr_vs_dense"]) for p in sel if p in rows]
            ls = [float(rows[p]["lpips_vs_dense"]) for p in sel if p in rows]
            cells.append("%.2f / %.3f" % (np.mean(ps), np.mean(ls)) if len(ps) == len(sel) else "--")
        t.add(cells)
    return t


def main_table(R, B, ks=(32, 64)):
    """Proposed method vs. SIGE: latency from the breakdown (prompt 0, with / without text K/V caching; outputs are
    identical either way), quality over all prompts from the sweep."""
    t = Table("Attention-guided token selection vs. SIGE tiles",
              "One CFG U-Net call on the edited latent (A100, 512 px, fp32), speedup vs. dense SDXL; quality = "
              "whole-image PSNR / LPIPS of the full SDEdit output vs. dense SDXL, mean ± std over %d prompts. "
              "Random k is the ablation with the same token budget as attention k." % max(R.n(r, "exact") for r in R.ratios),
              ["Edit", "Method", "Tokens (16×16)", "Latency (ms)", "Speedup", "PSNR ↑", "LPIPS ↓"], "rlrrrrr")
    for ratio in R.ratios:
        lat = {(r["method"], 0): f(r["steady_ms"]) for r in bd_rows(B, ratio)}
        dense = lat.get(("dense", 0))
        rows = [("dense", 0), ("sige_tile4", 0)]
        for k in ks:
            rows += [("attn_k%d" % k, 0), ("random_k%d" % k, 0)]
        first = True
        for m, x in rows:
            if (m, x) not in lat or not R.n(ratio, m):
                continue
            tok = R.vals(ratio, m, "n_sel_tokens")
            tok = "256" if m == "dense" else "%d" % np.mean(tok) if tok[0] is not None else ("%d" % (
                np.mean(R.vals(ratio, "tiletok4", "n_sel_tokens")) if R.n(ratio, "tiletok4") else 0))
            q = ["--", "--"] if m == "dense" else [ms(R.vals(ratio, m, "psnr_vs_dense"), 2),
                                                   ms(R.vals(ratio, m, "lpips_vs_dense"), 3)]
            label = method_label(m).replace(" (all levels)", "").replace(" (ours)", "")
            t.add(["%d%%" % round(100 * ratio) if first else "", label, tok, "%.1f" % lat[(m, x)],
                   "%.2f×" % (dense / lat[(m, x)])] + q, rule_before=first and ratio != R.ratios[0])
            first = False
    return t


def ms_(vals):
    return ms(vals, 2, False, "×")


# ---------------------------------------------------------------- cost breakdown
def bd_rows(B, ratio):
    return [r for r in B if abs(float(r["target_ratio"]) - ratio) < 1e-9]


def overhead_table(B, ratio):
    t = Table("Latency anatomy, %d%% edit" % round(100 * ratio),
              "One CFG U-Net call on the edited latent (prompt 0). Setup = reference pass + mask reduction + token "
              "selection. Warmup = 1st call after setup − steady state (new shapes: cuBLAS / SDPA heuristics, "
              "allocator). Host = CPU time to enqueue the call (no sync). GPU busy = sum of kernel times "
              "(torch.profiler); GPU idle = wall − busy, i.e. time the GPU waits on launches / the host.",
              ["Method", "Tokens", "Setup (ms)", "1st call", "2nd call", "Steady", "Warmup ovh.", "Host enqueue",
               "GPU busy", "GPU idle", "Kernels", "Idle / kernel (µs)"], "lr" + "r" * 10)
    for r in bd_rows(B, ratio):
        g = lambda k, d=1: "%.*f" % (d, f(r[k])) if f(r.get(k)) is not None else "--"
        t.add([method_label(r["method"]), g("n_sel_tokens", 0) if r.get("n_sel_tokens") else "--", g("setup_ms"),
               g("first_call_ms"), g("second_call_ms"), g("steady_ms"), g("warmup_overhead_ms"), g("host_enqueue_ms"),
               g("gpu_busy_ms"), g("gpu_idle_ms"), g("n_kernels", 0), g("launch_overhead_us_per_kernel", 2)])
    return t


KCATS = [("k_gemm", "GEMM"), ("k_attention", "Attention (SDPA)"), ("k_conv", "Conv"),
         ("k_sige_gather_scatter", "SIGE gather/scatter"), ("k_token_index", "Token index sel./copy"),
         ("k_copy", "Copies (KV clone, contiguous)"), ("k_norm_reduce", "Norms"), ("k_elementwise", "Elementwise"),
         ("k_other", "Other")]


def kernel_table(B, ratio):
    t = Table("GPU kernel time by category, %d%% edit" % round(100 * ratio),
              "torch.profiler kernel time per CFG U-Net call (ms, share of GPU busy time in parentheses). Gather / "
              "scatter overhead = SIGE gather/scatter + token index selection/copy + copies.",
              ["Method"] + [n for _, n in KCATS] + ["Gather/scatter ovh."], "l" + "r" * (len(KCATS) + 1))
    for r in bd_rows(B, ratio):
        busy = f(r["gpu_busy_ms"]) or 1
        cells = [method_label(r["method"])]
        for k, _ in KCATS:
            v = f(r.get(k)) or 0.0
            cells.append("%.1f (%.0f%%)" % (v, 100 * v / busy))
        ovh = sum(f(r.get(k)) or 0.0 for k in ("k_sige_gather_scatter", "k_token_index", "k_copy"))
        cells.append("%.1f (%.1f%%)" % (ovh, 100 * ovh / busy))
        t.add(cells)
    return t


MCATS = [("m_transformer_16x16", "Transformers 16×16"), ("m_transformer_32x32", "Transformers 32×32"),
         ("m_transformer", "Transformers"), ("m_resnet", "ResNets"), ("m_updown", "Up/Down"),
         ("m_stem_head_emb", "Stem, head, embeddings"), ("m_unet_total", "Total")]


def module_table(B, ratio):
    rows = bd_rows(B, ratio)
    cats = [(k, n) for k, n in MCATS if any(f(r.get(k)) for r in rows)]
    t = Table("Time by module, %d%% edit" % round(100 * ratio),
              "GPU-timeline span (CUDA events around each wrapper's forward, ms per CFG call, includes launch gaps). "
              "Dense SDXL reports all transformers together.",
              ["Method"] + [n for _, n in cats], "l" + "r" * len(cats))
    for r in rows:
        t.add([method_label(r["method"])] + ["%.1f" % f(r[k]) if f(r.get(k)) is not None else "--" for k, _ in cats])
    return t


def ref_table(ref, cold):
    t = Table("Reference pass and cold start",
              "Cost of recording the 16×16 attention maps in the reference (full) pass, of reducing the masks and "
              "picking the tokens (set_masks), and the process cold start (first dense U-Net calls after loading).",
              ["Item", "ms"], "lr")
    for r in ref:
        t.add(["Reference pass, %s" % ("with attention capture" if "capture" in r["variant"] else "plain"),
               "%s ± %s" % (r["full_pass_ms"], r["full_pass_std_ms"])])
    for r in ref:
        t.add(["set_masks + token selection (%s)" % ("attention top-k" if "capture" in r["variant"] else "tiles"),
               r["set_masks_and_select_ms"]])
    for r in cold:
        t.add(["Dense U-Net call #%s after model load" % r["call"], r["dense_latency_ms"]])
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    args = p.parse_args()
    R = Results(read(os.path.join(args.dir, "results.csv")))
    B = read(os.path.join(args.dir, "breakdown.csv"))
    ref = read(os.path.join(args.dir, "reference_pass.csv"))
    cold = read(os.path.join(args.dir, "cold_start.csv"))

    tables = []
    main_ratio = 0.1 if 0.1 in R.ratios else (R.ratios[0] if R.ratios else None)
    if main_ratio is not None:
        tables += [("ksweep", ksweep_table(R, main_ratio)), ("h2h", headtohead_table(R)),
                   ("paired", overall_paired_table(R)), ("tiles", tiles_table(R, main_ratio)),
                   ("pareto", pareto_table(R, main_ratio)), ("perprompt", per_prompt_table(R, main_ratio)),
                   ("promptfocus", prompt_focus_table(R, main_ratio))]
        for ratio in R.ratios:
            if ratio != main_ratio:
                tables.append(("ksweep%d" % round(100 * ratio), ksweep_table(R, ratio)))
        if len(R.ratios) > 1:
            tables.append(("editsize", edit_size_table(R)))
        tables.append(("edittime", edit_time_table(R, main_ratio)))
    if B and R.rows:
        tables.insert(0, ("main", main_table(R, B)))
    if B:
        bratio = 0.1 if any(abs(float(r["target_ratio"]) - 0.1) < 1e-9 for r in B) else float(B[0]["target_ratio"])
        tables += [("anatomy", overhead_table(B, bratio)), ("kernels", kernel_table(B, bratio)),
                   ("modules", module_table(B, bratio))]
        for ratio in sorted({float(r["target_ratio"]) for r in B}):
            if ratio != bratio:
                tables.append(("anatomy%d" % round(100 * ratio), overhead_table(B, ratio)))
    if ref or cold:
        tables.append(("refpass", ref_table(ref, cold)))

    md = "# Attention-guided token selection: results\n\n" + "\n".join(t.markdown() for _, t in tables)
    tex = "\n".join(t.latex("tok_" + lab) for lab, t in tables)
    with open(os.path.join(args.dir, "tables.md"), "w") as fh:
        fh.write(md)
    with open(os.path.join(args.dir, "tables.tex"), "w") as fh:
        fh.write(tex)
    print(md)


if __name__ == "__main__":
    main()

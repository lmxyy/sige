"""Paste-ready LaTeX for the report's "Attention-Guided Token Selection" section (tables only; numbers from CSVs).

    python make_token_report.py ablation_results/token_select/a100 > ablation_results/token_select/report_tables.tex
"""
import csv
import sys
from collections import defaultdict

import numpy as np

d = sys.argv[1]
R = list(csv.DictReader(open(d + "/results.csv")))
B = list(csv.DictReader(open(d + "/breakdown.csv")))
by = defaultdict(list)
for r in R:
    by[(float(r["target_ratio"]), r["method"])].append(r)


def m(ratio, meth, key):
    return np.array([float(r[key]) for r in by[(ratio, meth)]])


def pm(ratio, meth, key, dig):
    v = m(ratio, meth, key)
    return "$%.*f \\pm %.*f$" % (dig, v.mean(), dig, v.std())


def tok(ratio, meth):
    if meth == "dense":
        return "256"
    v = [r["n_sel_tokens"] for r in by[(ratio, meth)]]
    if v[0]:
        return "%d" % np.mean([float(x) for x in v])
    b = meth[-1]
    return "%d" % np.mean([float(r["n_sel_tokens"]) for r in by[(ratio, "tiletok" + b)]])


def row(ratio, meth, label, bold=False):
    g = m(ratio, meth, "gmacs").mean()
    sp = m(ratio, meth, "speedup").mean()
    cells = [label, tok(ratio, meth), "%.0f" % g, "$%.2f\\times$" % sp, pm(ratio, meth, "psnr_vs_dense", 2),
             pm(ratio, meth, "lpips_vs_dense", 3)]
    if bold:
        cells[0] = "\\textbf{%s}" % label
    return "    " + " & ".join(cells) + " \\\\"


out = []
# ---------------- Table A: 10% k sweep
out.append(r"""\begin{table}[h]
  \centering
  \caption{Attention-guided token selection vs.\ SIGE attention tiles and a random control at $512\times512$ with a 10\% target edit (A100). Tokens is the number of the 256 tokens at the $16\times16$ level that are recomputed in each of its 60 transformer blocks; all other layers are identical to SIGE (conv+attn). Speedup is one U-Net call (both guidance branches) relative to dense SDXL. PSNR / LPIPS compare the final output with dense SDXL; $\pm$ is the standard deviation across the three prompts.}
  \label{tab:tokensel}
  \small
  \begin{tabular}{lrrrrr}
    \toprule
    Selection & Tokens & GMACs & Speedup & PSNR $\uparrow$ & LPIPS $\downarrow$ \\
    \midrule""")
out.append("    Dense SDXL & 256 & %.0f & $1.00\\times$ & -- & -- \\\\" % m(0.1, "dense", "gmacs").mean())
out.append("    \\midrule")
for b in (2, 4, 8):
    out.append(row(0.1, "sige_tile%d" % b, "Tiles, size %d" % b))
out.append("    \\midrule")
out.append(row(0.1, "exact", "Edit mask only ($k=0$)"))
for k in (8, 16, 32, 64, 128):
    out.append(row(0.1, "attn_k%d" % k, "Attention, $k=%d$" % k))
out.append("    \\midrule")
for k in (8, 16, 32, 64, 128):
    out.append(row(0.1, "random_k%d" % k, "Random, $k=%d$" % k))
out.append(r"""    \bottomrule
  \end{tabular}
\end{table}
""")

# ---------------- Table B: edit sizes
out.append(r"""\begin{table}[h]
  \centering
  \caption{Attention-guided selection across edit sizes ($512\times512$, A100). Tiles of size 4 is the SIGE (conv+attn) default. Random uses the same token budget as attention with the same $k$. Mean $\pm$ standard deviation across the three prompts.}
  \label{tab:tokensel-editsize}
  \small
  \begin{tabular}{rlrrrr}
    \toprule
    Edit & Selection & Tokens & Speedup & PSNR $\uparrow$ & LPIPS $\downarrow$ \\
    \midrule""")
for i, ratio in enumerate((0.05, 0.1, 0.2)):
    er = 100 * m(ratio, "exact", "edit_ratio").mean()
    for j, (meth, label) in enumerate([("sige_tile4", "Tiles, size 4"), ("attn_k32", "Attention, $k=32$"),
                                       ("attn_k64", "Attention, $k=64$"), ("random_k64", "Random, $k=64$")]):
        cells = ["%.1f\\%%" % er if j == 0 else "", label, tok(ratio, meth), "$%.2f\\times$" % m(ratio, meth, "speedup").mean(),
                 pm(ratio, meth, "psnr_vs_dense", 2), pm(ratio, meth, "lpips_vs_dense", 3)]
        out.append("    " + " & ".join(cells) + " \\\\")
    if i < 2:
        out.append("    \\midrule")
out.append(r"""    \bottomrule
  \end{tabular}
\end{table}
""")

# ---------------- Table C: per prompt
p2 = []
rows = []
for meth, label in [("sige_tile4", "Tiles, size 4"), ("attn_k64", "Attention, $k=64$"), ("attn_k128", "Attention, $k=128$"),
                    ("near_k128", "Nearest, $k=128$"), ("random_k128", "Random, $k=128$")]:
    rs = {int(r["prompt"]): r for r in by[(0.1, meth)]}
    cells = [label]
    for p in (0, 1, 2):
        cells.append("%.2f / %.3f" % (float(rs[p]["psnr_vs_dense"]), float(rs[p]["lpips_vs_dense"])))
    p2.append(float(rs[2]["psnr_vs_dense"]))
    for sel in ((0, 1), (0, 1, 2)):
        cells.append("%.2f / %.3f" % (np.mean([float(rs[p]["psnr_vs_dense"]) for p in sel]),
                                      np.mean([float(rs[p]["lpips_vs_dense"]) for p in sel])))
    rows.append("    " + " & ".join(cells) + " \\\\")
out.append(r"""\begin{table}[h]
  \centering
  \caption{PSNR (dB) / LPIPS vs.\ dense SDXL per prompt at a 10\%% target edit (A100). In prompts 0 and 1 the stroke is blended into existing scene structure (mist over the lake, a building facade), so all methods stay close to dense SDXL. In prompt 2 the stroke becomes a new object on the table whose shape and orientation change with small changes in which tokens are recomputed; PSNR and LPIPS against dense SDXL penalize such a plausible but different object. Prompt 2 therefore spreads the methods by %.1f\,dB (%.1f--%.1f\,dB) and lowers the three-prompt means at $k=128$, while tiles of size 4 and attention with $k=64$ are unaffected. ``Nearest'' adds the $k$ tokens closest to the edit.}
  \label{tab:tokensel-prompts}
  \small
  \begin{tabular}{lrrrrr}
    \toprule
    Selection & Prompt 0 & Prompt 1 & Prompt 2 & Mean (0, 1) & Mean (all) \\
    \midrule""" % (max(p2) - min(p2), min(p2), max(p2)))
out += rows
out.append(r"""    \bottomrule
  \end{tabular}
\end{table}
""")

# ---------------- Table D: kernel breakdown
bd = {r["method"]: r for r in B if r["target_ratio"] == "0.1"}
g = {r["method"]: float(r["gmacs"]) for r in R if r["prompt"] == "0" and r["target_ratio"] == "0.1"}
out.append(r"""\begin{table}[h]
  \centering
  \caption{GPU time of one U-Net call at a 10\% target edit (A100, prompt 0), from the PyTorch profiler. Gather/scatter includes SIGE's gather/scatter kernels, token index selection and copies, and the key/value cache copies. GPU idle is the wall time not covered by any kernel (kernel launch and host overhead). Throughput is GMACs divided by GPU busy time.}
  \label{tab:tokensel-kernels}
  \small
  \begin{tabular}{lrrrrrr}
    \toprule
    Method & Wall (ms) & GEMM (ms) & Gather/scatter (ms) & GPU idle (ms) & Kernels & GMACs/ms \\
    \midrule""")
for meth, label in [("dense", "Dense SDXL"), ("sige_tile4", "Tiles, size 4"), ("exact", "Edit mask only"),
                    ("attn_k64", "Attention, $k=64$")]:
    r = bd[meth]
    gs = sum(float(r.get(k) or 0) for k in ("k_sige_gather_scatter", "k_token_index", "k_copy"))
    out.append("    %s & %.1f & %.1f & %.1f (%.1f\\%%) & %.1f & %d & %.2f \\\\" % (
        label, float(r["steady_ms"]), float(r["k_gemm"]), gs, 100 * gs / float(r["gpu_busy_ms"]), float(r["gpu_idle_ms"]),
        round(float(r["n_kernels"])), g[meth] / float(r["gpu_busy_ms"])))
out.append(r"""    \bottomrule
  \end{tabular}
\end{table}
""")
print("\n".join(out))

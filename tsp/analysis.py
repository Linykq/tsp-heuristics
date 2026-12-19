"""Turn ``results/*.json`` into the tables and figures used in the report.

    python -m tsp.analysis

Writes LaTeX tables to ``report/tables``, PDF figures to ``figures`` and a
plain-text digest of every number to ``results/summary.txt``.
"""
from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

from . import algorithms as A
from .instance import INSTANCES, OPTIMA, load

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGS, TABLES = ROOT / "results", ROOT / "figures", ROOT / "report" / "tables"

# Fixed method -> (label, colour, marker, linestyle); colour follows the method everywhere.
STYLE = {
    "nn":           ("Nearest neighbor",  "#257de0", "o", "-"),
    "christofides": ("Christofides",      "#f47230", "s", "-"),
    "2opt":         ("2-opt (one run)",   "#00b894", "^", "-"),
    "rr2opt":       ("2-opt, restarts",   "#f2a600", "D", "--"),
    "ga":           ("Genetic alg.",      "#ee7fac", "v", "--"),
    "sa":           ("Sim. annealing",    "#008a17", "P", "-"),
    "ma":           ("Memetic alg.",      "#6a4ce2", "X", "-"),
}
ANYTIME = ["rr2opt", "ga", "sa", "ma"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "font.size": 9.5,
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def read(name: str) -> list[dict]:
    return json.loads((RESULTS / f"{name}.json").read_text())


def group(records, *keys):
    out = defaultdict(list)
    for r in records:
        out[tuple(r[k] if k in r else r["params"][k] for k in keys)].append(r)
    return out


def ms(x: float) -> str:
    """Format a duration given in seconds with a readable unit."""
    if x < 1e-3:
        return f"{x * 1e6:.0f}\\,$\\mu$s"
    if x < 1:
        return f"{x * 1e3:.1f}\\,ms"
    return f"{x:.1f}\\,s"


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def table_main(main, chris, log):
    g = group(main + chris, "inst", "method")
    cols = ["nn", "christofides", "2opt", "rr2opt", "ga", "sa", "ma"]
    lines = [
        r"\begin{tabular}{lrr" + "r" * len(cols) + "}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Single pass} & Hill climbing & \multicolumn{4}{c}{Anytime, 10\,ms per city} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(lr){7-10}",
        r"Instance & $n$ & Optimum & NN & Christofides & 2-opt & RR 2-opt & GA & SA & MA \\",
        r"\midrule",
    ]
    means = defaultdict(list)
    for name in INSTANCES:
        gaps = {m: np.array([r["gap"] for r in g[(name, m)]]) for m in cols}
        best = min(gaps[m].mean() for m in cols)
        p = mannwhitneyu(gaps["sa"], gaps["ma"], alternative="two-sided").pvalue if \
            len(set(gaps["sa"]) | set(gaps["ma"])) > 1 else 1.0
        cells = []
        for m in cols:
            mu, sd = gaps[m].mean(), gaps[m].std(ddof=1) if len(gaps[m]) > 1 else 0.0
            means[m].append(mu)
            body = f"{mu:.2f}"
            if abs(mu - best) < 5e-3:
                body = r"\textbf{" + body + "}"
            if m == "christofides":
                cells.append(body)
            else:
                cells.append(body + r" {\scriptsize(" + f"{sd:.2f}" + ")}")
            if m == "ma" and p < 0.05:
                cells[-1] += r"$^{*}$"
            log.append(f"main {name:9s} {m:13s} gap mean {mu:6.2f} sd {sd:5.2f} min {gaps[m].min():6.2f} "
                       f"max {gaps[m].max():6.2f} n={len(gaps[m])}")
        log.append(f"main {name:9s} SA-vs-MA Mann-Whitney p = {p:.4g}")
        n = g[(name, "nn")][0]["n"]
        lines.append(f"\\texttt{{{name}}} & {n} & {OPTIMA[name]:,} & ".replace(",", "{,}") + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"Mean & & & " + " & ".join(f"{np.mean(means[m]):.2f}" for m in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    for m in cols:
        log.append(f"main MEAN over instances {m:13s} {np.mean(means[m]):.2f}")
    (TABLES / "main.tex").write_text("\n".join(lines) + "\n")


def table_cost(main, chris, log):
    g = group(main + chris, "inst", "method")
    lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Running time} & \multicolumn{2}{c}{2-opt moves} & "
        r"\multicolumn{4}{c}{Search effort within the budget} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-10}",
        r"Instance & NN & Christof. & 2-opt & NN start & random & Budget & RR restarts & SA moves & MA offspring \\",
        r"\midrule",
    ]
    for name in INSTANCES:
        mean = lambda m, f: float(np.mean([f(r) for r in g[(name, m)]]))
        t_nn, t_ch, t_2 = (mean(m, lambda r: r["seconds"]) for m in ("nn", "christofides", "2opt"))
        mv, mvr = mean("2opt", lambda r: r["info"]["moves"]), mean("2opt_random", lambda r: r["info"]["moves"])
        bud = g[(name, "sa")][0]["budget"]
        rs = mean("rr2opt", lambda r: r["info"]["restarts"])
        sm = mean("sa", lambda r: r["info"]["moves"])
        gens = mean("ga", lambda r: r["info"]["generations"])
        off = mean("ma", lambda r: r["info"]["offspring"])
        gap_r = mean("2opt_random", lambda r: r["gap"])
        sd_r = float(np.std([r["gap"] for r in g[(name, "2opt_random")]], ddof=1))
        lines.append(
            f"\\texttt{{{name}}} & {ms(t_nn)} & {ms(t_ch)} & {ms(t_2)} & {mv:.0f} & {mvr:,.0f} & "
            f"{bud:.2f}\\,s & {rs:,.0f} & {sm / 1e6:.0f}\\,M & {off / 1e3:,.0f}\\,k \\\\".replace(",", "{,}").replace("\\{,}", "\\,")
        )
        log.append(f"cost {name:9s} t_nn {t_nn:.6f} t_chr {t_ch:.3f} t_2opt {t_2:.5f} moves_nn {mv:.1f} moves_rand {mvr:.1f} "
                   f"budget {bud:.2f} restarts {rs:.0f} sa_moves {sm:.3g} ga_gens {gens:.0f} ma_offspring {off:.0f} "
                   f"2opt_random gap {gap_r:.2f} sd {sd_r:.2f} t {mean('2opt_random', lambda r: r['seconds']):.4f}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "cost.tex").write_text("\n".join(lines) + "\n")


def table_tune(tune, log):
    g = defaultdict(lambda: defaultdict(list))
    for r in tune:
        g[(r["method"], json.dumps(r["params"], sort_keys=True))][r["inst"]].append(r["gap"])
    for (m, p), d in sorted(g.items()):
        log.append(f"tune {m:3s} {p:42s} a280 {np.mean(d['a280']):6.2f} pcb442 {np.mean(d['pcb442']):6.2f} "
                   f"mean {np.mean(d['a280'] + d['pcb442']):6.2f}")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_scaling(main, chris, log):
    g = group(main + chris, "inst", "method")
    ns = [g[(i, "nn")][0]["n"] for i in INSTANCES]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75))
    for ax, methods in zip(axes, (list(STYLE), ANYTIME)):
        for m in methods:
            label, color, marker, ls = STYLE[m]
            mu = [np.mean([r["gap"] for r in g[(i, m)]]) for i in INSTANCES]
            ax.plot(ns, mu, color=color, marker=marker, ls=ls, label=label, markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) if n not in (52,) else "" for n in ns], rotation=45)
        ax.minorticks_off()
        ax.set_xlabel("number of cities $n$")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("mean gap above optimum (%)")
    axes[0].set_title("(a) all methods")
    axes[1].set_title("(b) anytime methods only")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=2.2,
               columnspacing=1.2)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIGS / "scaling.pdf")
    plt.close(fig)


def fig_budget(budget, log):
    g = group(budget, "inst", "method", "scale")
    insts = ["kroA100", "pcb442", "pr1002"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0), sharey=True)
    for ax, name in zip(axes, insts):
        scales = sorted({k[2] for k in g if k[0] == name})
        for m in ANYTIME:
            label, color, marker, ls = STYLE[m]
            x = [g[(name, m, s)][0]["budget"] for s in scales]
            gaps = [np.array([r["gap"] for r in g[(name, m, s)]]) for s in scales]
            mu = np.array([v.mean() for v in gaps])
            sd = np.array([v.std(ddof=1) for v in gaps])
            ax.errorbar(x, mu, yerr=sd, color=color, marker=marker, ls=ls, label=label, capsize=2, elinewidth=0.8,
                        markeredgecolor="white", markeredgewidth=0.6)
            for s, xx, a, b in zip(scales, x, mu, sd):
                log.append(f"budget {name:8s} {m:7s} scale {s:8.4f} budget {xx:8.3f}s gap {a:6.2f} sd {b:5.2f}")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.1, linscale=0.5)
        ax.set_yticks([0, 0.1, 0.3, 1, 3, 10, 30])
        ax.set_yticklabels(["0", "0.1", "0.3", "1", "3", "10", "30"])
        ax.set_ylim(-0.02, 40)
        ax.minorticks_off()
        ax.set_title(f"{name} ($n={g[(name, 'sa', 1.0)][0]['n']}$)")
        ax.set_xlabel("time budget (s)")
    axes[0].set_ylabel("mean gap above optimum (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.10), handlelength=2.2)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIGS / "budget.pdf")
    plt.close(fig)


def fig_trace(main, log):
    g = group(main, "inst", "method")
    insts = ["a280", "pr1002"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.05))
    for ax, name in zip(axes, insts):
        inst = load(name)
        bud = g[(name, "sa")][0]["budget"]
        grid = np.geomspace(bud / 2000, bud, 200)
        for m in ANYTIME:
            label, color, _, ls = STYLE[m]
            curves = []
            for r in g[(name, m)]:
                t = np.array([p[0] for p in r["trace"]])
                v = np.array([inst.gap(p[1]) for p in r["trace"]])
                idx = np.searchsorted(t, grid, side="right") - 1
                curves.append(np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan))
            curves = np.array(curves)
            with warnings.catch_warnings():  # columns before the first trace point are all-NaN
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(curves, axis=0)
                lo, hi = np.nanmin(curves, axis=0), np.nanmax(curves, axis=0)
            ax.plot(grid, med, color=color, ls=ls, label=label)
            ax.fill_between(grid, lo, hi, color=color, alpha=0.12, lw=0)
            for frac in (0.01, 0.1, 0.5, 1.0):
                k = min(len(grid) - 1, int(np.searchsorted(grid, frac * bud)))
                log.append(f"trace {name:7s} {m:7s} at {frac:4.2f} of budget: median gap {med[k]:6.2f}")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.1, linscale=0.5)
        ax.set_yticks([0, 0.1, 0.3, 1, 3, 10, 30])
        ax.set_yticklabels(["0", "0.1", "0.3", "1", "3", "10", "30"])
        ax.set_ylim(-0.02, 40)
        ax.minorticks_off()
        ax.set_title(f"{name} ($n={inst.n}$, budget {bud:.1f} s)")
        ax.set_xlabel("elapsed time (s)")
    axes[0].set_ylabel("best gap so far (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.09), handlelength=2.2)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIGS / "trace.pdf")
    plt.close(fig)


def fig_sensitivity(sens, log):
    g = group(sens, "inst", "tau0", "alpha")
    insts = ["kroA100", "pcb442"]
    tau0s = sorted({k[1] for k in g})
    alphas = sorted({k[2] for k in g})
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#e6f1fe", "#84b9f3", "#257de0", "#0e3d7e"])
    for ax, name in zip(axes[:2], insts):
        M = np.array([[np.mean([r["gap"] for r in g[(name, t, a)]]) for a in alphas] for t in tau0s])
        T = np.array([[np.mean([r["seconds"] for r in g[(name, t, a)]]) for a in alphas] for t in tau0s])
        ax.imshow(M, cmap=cmap, norm=matplotlib.colors.LogNorm(vmin=max(M.min(), 0.3), vmax=M.max()),
                  aspect="auto", origin="lower")
        for i, t in enumerate(tau0s):
            for j, a in enumerate(alphas):
                dark = M[i, j] > np.sqrt(max(M.min(), 0.3) * M.max())
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if dark else INK)
                log.append(f"sens {name:8s} tau0 {t:5.2f} alpha {a:5.3f} gap {M[i, j]:6.2f} "
                           f"sd {np.std([r['gap'] for r in g[(name, t, a)]], ddof=1):5.2f} time {T[i, j]:.4f}s")
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas], rotation=45, fontsize=7.5)
        ax.set_yticks(range(len(tau0s)), [f"{t:g}" for t in tau0s])
        ax.set_xlabel(r"cooling rate $\alpha$")
        ax.set_title(f"{name}: mean gap (%)")
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel(r"initial temperature $\tau_0$")
    # quality/time trade-off on the larger instance
    ax = axes[2]
    name = "pcb442"
    shades = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]
    for t, c in zip(tau0s, shades):
        xs = [np.mean([r["seconds"] for r in g[(name, t, a)]]) for a in alphas]
        ys = [np.mean([r["gap"] for r in g[(name, t, a)]]) for a in alphas]
        ax.plot(xs, ys, color=c, marker="o", ms=4, lw=1.2, label=f"{t:g}", markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_ylim(0.12, 12)
    ax.minorticks_off()
    ax.set_xlabel("running time (s)")
    ax.set_title("pcb442: gap (%) vs. time")
    ax.legend(title=r"$\tau_0$", title_fontsize=8, ncol=2, loc="lower left", columnspacing=0.8, handlelength=1.2)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIGS / "sensitivity.pdf")
    plt.close(fig)


def fig_tours(log):
    """Example tours of four methods on one mid-sized instance (seed 0)."""
    name = "ch150"
    inst = load(name)
    A.warm_up()
    runs = [
        ("Nearest neighbor", A.nearest_neighbor(inst, 0), "nn"),
        ("Christofides", A.christofides(inst), "christofides"),
        ("2-opt from NN", A.hill_climb(inst, 0), "2opt"),
        ("Simulated annealing", A.simulated_annealing(inst, 0, 0.01 * inst.n), "sa"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.65))
    for ax, (title, r, m) in zip(axes, runs):
        xy = inst.coords[np.append(r.tour, r.tour[0])]
        ax.plot(xy[:, 0], xy[:, 1], color=STYLE[m][1], lw=0.9)
        ax.plot(inst.coords[:, 0], inst.coords[:, 1], ".", color=INK, ms=1.8)
        ax.set_title(f"{title}\n{r.length:,} (+{inst.gap(r.length):.1f}%)", fontsize=8.5)
        ax.set_aspect("equal")
        ax.axis("off")
        log.append(f"tours {name} {title}: {r.length} gap {inst.gap(r.length):.2f}")
    fig.tight_layout(w_pad=0.3)
    fig.savefig(FIGS / "tours.pdf")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    main_r, chris, budget, sens, tune = (read(n) for n in ("main", "christofides", "budget", "sensitivity", "tune"))
    table_main(main_r, chris, log)
    table_cost(main_r, chris, log)
    table_tune(tune, log)
    fig_scaling(main_r, chris, log)
    fig_budget(budget, log)
    fig_trace(main_r, log)
    fig_sensitivity(sens, log)
    fig_tours(log)
    (RESULTS / "summary.txt").write_text("\n".join(log) + "\n")
    print(f"wrote {len(log)} summary lines, tables to {TABLES}, figures to {FIGS}")


if __name__ == "__main__":
    main()

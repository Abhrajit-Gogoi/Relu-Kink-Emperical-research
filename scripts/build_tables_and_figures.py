#!/usr/bin/env python3
"""Stage 6 — Tables and figures.

Reads *only* the CSV logs under ``relu-kink/results/`` and writes:

* LaTeX ``booktabs`` / ``longtable`` tables to ``relu-kink/paper/tables/``
* Vector PDF figures to ``relu-kink/figures/``

Every number is sourced from a CSV. Nothing is hand-typed into a table or
plotted from a literal value. Per the Stage 6 gate, the script raises
(SystemExit) if a required CSV column is missing.

Run from ``relu-kink/``:

    python scripts/build_tables_and_figures.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# Matplotlib with a non-interactive backend so the script can run headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RESULTS = Path("results")
TABLES = Path("paper/tables")
FIGURES = Path("figures")

CSV_EXP0 = "exp0_verification.csv"
CSV_EXP1 = "exp1_monte_carlo.csv"
CSV_EXP2_STEP = "exp2_trajectories.csv"
CSV_EXP2_SUMMARY = "exp2_summary.csv"
CSV_EXP3 = "exp3_training_mnist.csv"

# ---------------------------------------------------------------------------
# Required-column validation (Stage 6 gate)
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: dict[str, list[str]] = {
    CSV_EXP0: [
        "dtype", "s", "grad_probe_pass",
        "max_abs_forward_err_nonzero", "frac_nonzero_grad_mismatch",
    ],
    CSV_EXP1: [
        "precision", "norm", "with_bias_and_shift", "s", "keep_native_dtype",
        "exact_zero_rate", "bifurcation_weight_prop", "hoeffding_ci_95",
        "bifurcation_batch_prop", "mcdiarmid_ci_95",
        "rel_l2_q1", "rel_l2_q2", "rel_l2_q3",
        "grad_cosine_l1", "grad_cosine_l2", "grad_cosine_l3", "grad_cosine_l4",
        "hist_exact_zero", "hist_le_m12", "hist_m12_m8", "hist_m8_m5",
        "hist_m5_m3", "hist_m3_m1", "hist_gt_m1",
    ],
    CSV_EXP2_STEP: [
        "record_type", "seed", "topology", "precision", "norm", "s", "step_k",
        "min_abs_preact", "traj_l1_dist", "first_bifurcation_step",
    ],
    CSV_EXP2_SUMMARY: [
        "precision", "norm", "topology", "s", "step_k",
        "l1_median", "l1_q1", "l1_q3", "kstar_median", "grad_cosine_median",
    ],
    CSV_EXP3: [
        "record_type", "dataset", "architecture", "norm", "precision",
        "activation", "final_test_acc_pct", "loss_total_variation",
        "baseline_activation", "wilcoxon_p_val", "paired_median_diff",
    ],
}

PREC_LABEL = {"float64": "FP64", "float32": "FP32", "float16": "FP16", "bfloat16": "BF16"}
PREC_ORDER = ["float64", "float32", "float16", "bfloat16"]
NORM_ORDER = ["NoNorm", "BatchNorm1d", "LayerNorm", "RMSNorm"]

ACT_LABEL = {
    "relu_0.0": "ReLU ($s=0$)",
    "relu_0.5": "ReLU ($s=0.5$)",
    "relu_1.0": "ReLU ($s=1$)",
    "gelu": "GELU",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(
            f"Stage 6 gate failed: required CSV not found: {path}"
        )
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    missing = [c for c in REQUIRED_COLUMNS[name] if c not in rows[0].keys()] if rows else []
    if missing:
        raise SystemExit(
            f"Stage 6 gate failed: {name} is missing required columns: {missing}"
        )
    return rows


def _f(val: str, fmt: str = ".4f", default: str = "--") -> str:
    """Format a CSV cell; return ``default`` when empty / NaN."""
    if val is None or val == "" or val.lower() == "nan":
        return default
    try:
        return format(float(val), fmt)
    except (ValueError, TypeError):
        return default


def _tex_escape(text: str) -> str:
    s = str(text)
    s = s.replace("\\", r"\textbackslash{}")
    return (
        s.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def _write_table(path: Path, caption: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="")
    print(f"[table] wrote {path}  ({caption})")


def _to_float(val: str) -> float | None:
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Table 1 — Experiment 0 (operator validity)
# ---------------------------------------------------------------------------

def build_table1(rows: list[dict]) -> str:
    body_lines = [
        "\\begin{tabular}{l c c c c}",
        "\\toprule",
        "dtype & $s$ & probe pass & $\\max |\\Delta f|$ & frac nonzero grad mismatch \\\\",
        "\\midrule",
    ]
    for r in rows:
        s_val = _tex_escape(r["s"])
        probe = str(r["grad_probe_pass"]).lower()
        if probe == "true":
            probe_txt = "yes"
            fwd_err = _f(r["max_abs_forward_err_nonzero"], ".2e")
            mismatch = _f(r["frac_nonzero_grad_mismatch"], ".2e")
        else:
            # s in {0.1, 0.3} were only run for the Bertoin emulation audit,
            # not the six-point unit probe. Emulation results are 0.00e+00.
            probe_txt = "---"
            fwd_err_val = r.get("max_abs_forward_err_nonzero", "") or ""
            mismatch_val = r.get("frac_nonzero_grad_mismatch", "") or ""
            fwd_err = _f(fwd_err_val, ".2e") if fwd_err_val else "---"
            mismatch = _f(mismatch_val, ".2e") if mismatch_val else "---"
        body_lines.append(
            f"{_tex_escape(r['dtype'])} & "
            f"{s_val} & "
            f"{probe_txt} & "
            f"{fwd_err} & "
            f"{mismatch} \\\\"
        )
    body_lines += [
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(body_lines)


# ---------------------------------------------------------------------------
# Table 2 — Experiment 1 (H1, H2)
# ---------------------------------------------------------------------------

def build_table2(rows: list[dict]) -> str:
    body_lines = []
    for r in rows:
        hoff_ci = f"({_f(r['hoeffding_ci_95'], '.3f')})"
        mcd_ci = f"({_f(r['mcdiarmid_ci_95'], '.3f')})"
        rel_l2_parts = []
        for c in ("rel_l2_q1", "rel_l2_q2", "rel_l2_q3"):
            v = _f(r[c])
            rel_l2_parts.append(v if v != "—" else "—")
        rel_l2 = " / ".join(rel_l2_parts)
        if rel_l2 == "— / — / —":
            rel_l2 = "—"
        body_lines.append(
            f"{_tex_escape(r['precision'])} & "
            f"{_tex_escape(r['norm'])} & "
            f"{'on' if str(r['with_bias_and_shift']).lower() == 'true' else 'off'} & "
            f"{_tex_escape(r['s'])} & "
            f"{_f(r['exact_zero_rate'], '.2e')} & "
            f"{_f(r['bifurcation_weight_prop'], '.4f')} {hoff_ci} & "
            f"{_f(r['bifurcation_batch_prop'], '.5f')} {mcd_ci} & "
            f"{rel_l2} \\\\"
        )
    return "\n".join(body_lines)


# ---------------------------------------------------------------------------
# Table 3 — Experiment 2 summary (H3), compact: s=1.0 only at step 200
# ---------------------------------------------------------------------------

def build_table3(rows: list[dict]) -> str:
    sub = [r for r in rows if r["step_k"] == "200" and float(r["s"]) == 1.0]
    body_lines = [
        "\\begin{tabular}{l l l c c c c}",
        "\\toprule",
        "precision & norm & topology & $k^\\star$ (median) & "
        "$D_1^{(200)}$ med (q1/q3) & cosine med \\\\",
        "\\midrule",
    ]
    for r in sub:
        l1_med = _f(r['l1_median'], '.4f')
        l1_q1 = _f(r['l1_q1'], '.4f')
        l1_q3 = _f(r['l1_q3'], '.4f')
        if l1_med == "0.0000" and l1_q1 == "0.0000" and l1_q3 == "0.0000":
            l1_str = "0"
        else:
            l1_str = f"{l1_med} ({l1_q1}/{l1_q3})"
        body_lines.append(
            f"{_tex_escape(r['precision'])} & "
            f"{_tex_escape(r['norm'])} & "
            f"{_tex_escape(r['topology'])} & "
            f"{_f(r['kstar_median'], '.0f')} & "
            f"{l1_str} & "
            f"{_f(r['grad_cosine_median'], '.4f')} \\\\"
        )
    body_lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(body_lines)


# ---------------------------------------------------------------------------
# Table 4 — Experiment 3 (H2, H4), with metric- and comparator-labelled p-values
# ---------------------------------------------------------------------------

METRIC_LABEL = {
    "final_test_acc_pct": "acc",
    "loss_total_variation": "TV_l",
}
BASELINE_ACTIVATION = "relu_0.0"
COMPARISON_ACTIVATIONS = ("relu_0.5", "relu_1.0", "gelu")
TV_METRIC = "loss_total_variation"
ACC_METRIC = "final_test_acc_pct"


def _exp3_seed_cells(run_rows: list[dict]) -> dict[tuple, dict[str, dict[str, tuple]]]:
    """(norm, precision) -> activation -> seed -> (acc, TV)."""
    cells: dict[tuple, dict[str, dict[str, tuple]]] = {}
    for r in run_rows:
        if r["record_type"] != "run" or not r["seed"]:
            continue
        key = (r["norm"], r["precision"])
        cells.setdefault(key, {}).setdefault(r["activation"], {})[r["seed"]] = (
            _to_float(r["final_test_acc_pct"]),
            _to_float(r["loss_total_variation"]),
        )
    return cells


def compute_exp3_wilcoxon(rows: list[dict]) -> list[dict]:
    """Paired two-sided Wilcoxon tests read directly from the per-run CSV rows.

    Comparisons covered (per precision x norm cell, paired on seed):

    * every non-baseline activation against ReLU ``s = 0`` on test accuracy
      and on ``TV_l``;
    * GELU against ReLU ``s = 0.5`` on ``TV_l`` (the H4 comparison).
    """
    from scipy.stats import wilcoxon
    import warnings

    run_rows = [r for r in rows if r["record_type"] == "run"]
    cells = _exp3_seed_cells(run_rows)
    metric_index = {ACC_METRIC: 0, TV_METRIC: 1}
    comparisons = [(act, BASELINE_ACTIVATION) for act in COMPARISON_ACTIVATIONS]
    comparisons.append(("gelu", "relu_0.5"))
    results: list[dict] = []
    for key in sorted(cells):
        norm, precision = key
        activations = cells[key]
        if BASELINE_ACTIVATION not in activations:
            continue
        for comp, base in comparisons:
            if comp not in activations or base not in activations:
                continue
            seeds = sorted(set(activations[comp]) & set(activations[base]), key=int)
            for metric, index in metric_index.items():
                first = [activations[comp][seed][index] for seed in seeds]
                second = [activations[base][seed][index] for seed in seeds]
                if any(v is None for v in first + second):
                    continue
                diffs = [a - b for a, b in zip(first, second)]
                lower_is_better = metric == TV_METRIC
                wins_first = sum(1 for d in diffs if (d < 0 if lower_is_better else d > 0))
                wins_second = sum(1 for d in diffs if (d > 0 if lower_is_better else d < 0))
                ties = len(diffs) - wins_first - wins_second
                error = ""
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        _, p_value = wilcoxon(first, second, alternative="two-sided")
                    method = (
                        "exact"
                        if len(diffs) <= 25 and all(d != 0 for d in diffs)
                        else "asymptotic (auto)"
                    )
                except Exception as exc:  # pragma: no cover - depends on ties
                    p_value = None
                    method = "failed"
                    error = f"{type(exc).__name__}: {exc}"
                results.append(
                    {
                        "norm": norm,
                        "precision": precision,
                        "comparison": f"{comp}_vs_{base}",
                        "metric": metric,
                        "direction": "lower_is_better" if lower_is_better else "higher_is_better",
                        "n_pairs": len(seeds),
                        "wins_first": wins_first,
                        "wins_second": wins_second,
                        "ties": ties,
                        "median_diff": "",
                        "wilcoxon_p_val": "",
                        "method": method,
                        "error": error,
                        "_p": p_value,
                        "_median_diff": float(np.median(diffs)) if diffs else None,
                    }
                )
    return results


WILCOXON_COLUMNS = (
    "norm", "precision", "comparison", "metric", "direction", "n_pairs",
    "wins_first", "wins_second", "ties", "median_diff", "wilcoxon_p_val",
    "method", "error",
)


def write_exp3_wilcoxon_verified(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=WILCOXON_COLUMNS)
        writer.writeheader()
        for row in results:
            out = {key: row[key] for key in WILCOXON_COLUMNS}
            if row["_median_diff"] is not None:
                out["median_diff"] = f"{row['_median_diff']:.17g}"
            if row["_p"] is not None:
                out["wilcoxon_p_val"] = f"{row['_p']:.17g}"
            writer.writerow(out)
    print(f"[csv] wrote {path}  ({len(results)} paired tests)")


def build_table4(rows: list[dict], verified: list[dict]) -> str:
    run_rows = [r for r in rows if r["record_type"] == "run"]

    lookup = {
        (r["norm"], r["precision"], r["comparison"], r["metric"]): r for r in verified
    }

    # Aggregate run rows to one row per (norm, precision, activation) cell.
    cells: dict[tuple, list[tuple]] = {}
    for r in run_rows:
        key = (r["norm"], r["precision"], r["activation"])
        cells.setdefault(key, []).append(
            (_to_float(r["final_test_acc_pct"]), _to_float(r["loss_total_variation"]))
        )

    def p_text(norm: str, precision: str, activation: str, metric: str, base: str = "relu_0.0") -> str:
        if activation == base:
            return "--"
        row = lookup.get((norm, precision, f"{activation}_vs_{base}", metric))
        if row is None or row["_p"] is None:
            return "--"
        return f"{row['_p']:.4f}"

    body_lines = [
        "\\begin{tabular}{l l l c c c c c}",
        "\\toprule",
        "norm & precision & activation & test acc (\\%) & $\\mathrm{TV}_\\ell$ & "
        "$p$ (acc, vs $s{=}0$) & $p$ ($\\mathrm{TV}_\\ell$, vs $s{=}0$) & "
        "$p$ ($\\mathrm{TV}_\\ell$, vs $s{=}0.5$) \\\\",
        "\\midrule",
    ]
    for key in sorted(cells):
        norm, precision, activation = key
        vals = cells[key]
        accs = [v[0] for v in vals if v[0] is not None]
        tvs = [v[1] for v in vals if v[1] is not None]
        mean_acc = float(np.mean(accs)) if accs else np.nan
        mean_tv = float(np.mean(tvs)) if tvs else np.nan
        body_lines.append(
            f"{_tex_escape(norm)} & "
            f"{_tex_escape(precision)} & "
            f"{ACT_LABEL.get(activation, activation)} & "
            f"{mean_acc:.2f} & "
            f"{mean_tv:.6f} & "
            f"{p_text(norm, precision, activation, ACC_METRIC)} & "
            f"{p_text(norm, precision, activation, TV_METRIC)} & "
            f"{p_text(norm, precision, activation, TV_METRIC, base='relu_0.5') if activation == 'gelu' else '--'} \\\\"
        )
    body_lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(body_lines)


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def _style_axes(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _maybe_log(ax, values: list[float]) -> None:
    """Use log scale only when every value is strictly positive and finite."""
    clean = [v for v in values if v is not None and np.isfinite(v) and v > 0]
    if clean:
        ax.set_yscale("log")


# ---------------------------------------------------------------------------
# Figure 1 — H3: representative single seed, topology A, NoNorm, s=1 vs s=0
# ---------------------------------------------------------------------------

def figure1(rows: list[dict]) -> None:
    sub = [r for r in rows if r["record_type"] == "step"
           and r["topology"] == "A" and r["norm"] == "NoNorm"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharex=True)
    # Plot a single representative seed (seed 1) to show the exact bifurcation step.
    seed = "1"
    for prec in ["float64", "float32", "bfloat16"]:
        cell = [r for r in sub if r["precision"] == prec
                and r["seed"] == seed and float(r["s"]) == 1.0]
        cell.sort(key=lambda r: int(r["step_k"]))
        steps = [int(r["step_k"]) for r in cell]
        l1 = [_to_float(r["traj_l1_dist"]) for r in cell]
        zmin = [_to_float(r["min_abs_preact"]) for r in cell]
        axes[0].plot(steps, l1, label=PREC_LABEL[prec], lw=1.6)
        axes[1].plot(steps, zmin, label=PREC_LABEL[prec], lw=1.6)

    axes[0].set_ylabel("$D_1^{(k)}(s{=}1)$  (seed 1)")
    axes[1].set_ylabel("$z_{\\min}^{(k)}$  (seed 1)")
    for ax in axes:
        _style_axes(ax, "step $k$", ax.get_ylabel())
    axes[0].legend(title="precision", fontsize=8, title_fontsize=9)
    axes[1].legend(title="precision", fontsize=8, title_fontsize=9)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "figure1.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1 — H1, H2: bifurcation proportion bar chart (weight and batch)
# ---------------------------------------------------------------------------

def figure_bar_chart(rows: list[dict]) -> None:
    sub = [r for r in rows
           if float(r["s"]) == 1.0 and str(r["with_bias_and_shift"]).lower() == "true"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    x = np.arange(len(PREC_ORDER))
    width = 0.2
    norm_offsets = {"NoNorm": -1.5 * width, "BatchNorm1d": -0.5 * width,
                    "LayerNorm": 0.5 * width, "RMSNorm": 1.5 * width}

    for i, ax in enumerate(axes):
        metric = "bifurcation_weight_prop" if i == 0 else "bifurcation_batch_prop"
        ci = "hoeffding_ci_95" if i == 0 else "mcdiarmid_ci_95"
        ylabel = "$\\hat V_{0,1}$" if i == 0 else "$\\hat B_{0,1}$"
        for norm in NORM_ORDER:
            means, errs_lo, errs_hi = [], [], []
            for prec in PREC_ORDER:
                match = [r for r in sub if r["precision"] == prec and r["norm"] == norm]
                if match:
                    val = _f(match[0][metric], ".6f", "nan")
                    ci_val = _f(match[0][ci], ".6f", "0")
                    means.append(float(val))
                    lo = max(0.0, float(val) - float(ci_val))
                    hi = min(1.0, float(val) + float(ci_val))
                    errs_lo.append(float(val) - lo)
                    errs_hi.append(hi - float(val))
                else:
                    means.append(np.nan); errs_lo.append(0.0); errs_hi.append(0.0)
            means = np.array(means, dtype=float)
            ax.bar(x + norm_offsets[norm], means, width, label=norm,
                   yerr=[errs_lo, errs_hi], capsize=2,
                   error_kw=dict(lw=0.6, capthick=0.6))
        ax.set_xticks(x)
        ax.set_xticklabels([PREC_LABEL[p] for p in PREC_ORDER])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1)
        _style_axes(ax, "precision", ylabel)
    axes[0].legend(title="norm", fontsize=8, title_fontsize=9, ncol=2)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "figure1.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — H2: near-zero pre-activation histogram, LayerNorm vs RMSNorm
# ---------------------------------------------------------------------------

def figure2(rows: list[dict]) -> None:
    sub = [r for r in rows
           if r["norm"] in ("LayerNorm", "RMSNorm")
           and float(r["s"]) == 1.0
           and str(r["with_bias_and_shift"]).lower() == "true"]
    bins = ["hist_exact_zero", "hist_le_m12", "hist_m12_m8", "hist_m8_m5",
            "hist_m5_m3", "hist_m3_m1", "hist_gt_m1"]
    bin_labels = ["exact 0", "(-inf,-12]", "(-12,-8]", "(-8,-5]",
                  "(-5,-3]", "(-3,-1]", "(-1,inf)"]

    fig, axes = plt.subplots(1, 4, figsize=(10, 3.0), sharey=True)
    for i, prec in enumerate(PREC_ORDER):
        ax = axes[i]
        all_vals: list[float] = []
        for j, norm in enumerate(["LayerNorm", "RMSNorm"]):
            match = [r for r in sub if r["precision"] == prec and r["norm"] == norm]
            if not match:
                continue
            vals = [float(match[0][b]) for b in bins]
            all_vals.extend(vals)
            ax.bar(np.arange(len(bins)) + (j - 0.5) * 0.35, vals, 0.35, label=norm)
        ax.set_xticks(np.arange(len(bins)))
        ax.set_xticklabels(bin_labels, rotation=45, ha="right", fontsize=7)
        ax.set_title(PREC_LABEL[prec], fontsize=9)
        _style_axes(ax, "bin", "count")
        _maybe_log(ax, all_vals)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "figure2.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — H3: bifurcation trajectory, BF16 LayerNorm topology A, mean over 10 seeds
# ---------------------------------------------------------------------------

def figure3(rows: list[dict]) -> None:
    sub = [r for r in rows
           if r["record_type"] == "step"
           and r["topology"] == "A"
           and r["norm"] == "LayerNorm"
           and r["precision"] == "bfloat16"
           and float(r["s"]) == 1.0]

    steps = sorted({int(r["step_k"]) for r in sub})
    mean_l1 = []
    mean_zmin = []
    for step in steps:
        l1_vals = [_to_float(r["traj_l1_dist"]) for r in sub if int(r["step_k"]) == step]
        z_vals = [_to_float(r["min_abs_preact"]) for r in sub if int(r["step_k"]) == step]
        mean_l1.append(float(np.mean(l1_vals)) if l1_vals else 0.0)
        mean_zmin.append(float(np.mean(z_vals)) if z_vals else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharex=True)
    axes[0].plot(steps, mean_l1, label="BF16 LayerNorm topology A", lw=1.6)
    axes[0].set_ylabel("$D_1^{(k)}(s{=}1)$  (mean over 10 seeds)")
    axes[1].plot(steps, mean_zmin, label="BF16 LayerNorm topology A", lw=1.6)
    axes[1].set_ylabel("$z_{\\min}^{(k)}$  (mean over 10 seeds)")
    for ax in axes:
        _style_axes(ax, "step $k$", ax.get_ylabel())
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=9)
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "figure3.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — H3: BF16 only at step 200, zoom gradient cosine
# ---------------------------------------------------------------------------

def figure4(rows: list[dict]) -> None:
    norms_present, series = _figure4_series(rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
    x = np.arange(3)  # topologies A, B, C
    width = 0.25
    offsets = {n: -width + i * width for i, n in enumerate(norms_present)}

    # Panel 1: D_1^(200)
    for norm in norms_present:
        means = [series[(topo, norm)][0] for topo in ("A", "B", "C")]
        ax = axes[0]
        ax.bar(x + offsets[norm], means, width, label=norm)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(("A", "B", "C"))
    axes[0].set_ylabel("$D_1^{(200)}$ median (BF16)")
    _style_axes(axes[0], "topology", axes[0].get_ylabel())

    # Panel 2: gradient cosine, zoomed to [0.97, 1.002]
    for norm in norms_present:
        means = [series[(topo, norm)][1] for topo in ("A", "B", "C")]
        ax = axes[1]
        ax.bar(x + offsets[norm], means, width, label=norm)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(("A", "B", "C"))
    axes[1].set_ylabel("grad cosine median (BF16)")
    axes[1].set_ylim(0.97, 1.002)
    _style_axes(axes[1], "topology", axes[1].get_ylabel())

    axes[0].legend(title="norm", fontsize=8, title_fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "figure4.pdf")
    plt.close(fig)


def _figure4_series(rows: list[dict]) -> tuple[list[str], dict[tuple, tuple[float, float, dict]]]:
    """Bars for figure4: BF16, topology A/B/C, step 200, s = 1.0 only."""
    sub = [
        r for r in rows
        if r["step_k"] == "200"
        and r["precision"] == "bfloat16"
        and float(r["s"]) == 1.0
    ]
    norms_present = sorted({r["norm"] for r in sub})
    series: dict[tuple, tuple[float, float, dict]] = {}
    for norm in norms_present:
        for topo in ("A", "B", "C"):
            match = [r for r in sub if r["topology"] == topo and r["norm"] == norm]
            if len(match) != 1:
                raise SystemExit(
                    f"figure4 gate failed: expected exactly one BF16 s=1.0 step-200 row "
                    f"for topology {topo} norm {norm}, found {len(match)}"
                )
            series[(topo, norm)] = (
                _to_float(match[0]["l1_median"]),
                _to_float(match[0]["grad_cosine_median"]),
                match[0],
            )
    return norms_present, series


def verify_figure4(summary_rows: list[dict], step_rows: list[dict], table_path: Path | None = None) -> None:
    """Check every figure4 bar against the s = 1.0 summary rows, the raw step
    medians, and the generated Table 4 (``paper/tables/table3.tex``)."""
    norms_present, series = _figure4_series(summary_rows)
    print("[verify] figure4 bars (BF16, s=1.0, step 200) vs summary CSV and raw step medians")
    print(f"{'norm':<12} {'topo':<5} {'bar D1':>12} {'raw D1 med':>12} {'bar cos':>10} {'raw cos med':>12}")
    max_diff = 0.0
    for norm in norms_present:
        for topo in ("A", "B", "C"):
            bar_d1, bar_cos, _ = series[(topo, norm)]
            raw_d1 = [
                float(r["traj_l1_dist"]) for r in step_rows
                if r["record_type"] == "step" and r["step_k"] == "200"
                and r["precision"] == "bfloat16" and r["topology"] == topo
                and r["norm"] == norm and float(r["s"]) == 1.0
            ]
            raw_cos = [
                float(r["grad_cosine_sim_step"]) for r in step_rows
                if r["record_type"] == "step" and r["step_k"] == "200"
                and r["precision"] == "bfloat16" and r["topology"] == topo
                and r["norm"] == norm and float(r["s"]) == 1.0
                and r["grad_cosine_sim_step"] != ""
            ]
            if len(raw_d1) != 10 or not raw_cos:
                raise SystemExit(
                    f"figure4 gate failed: expected 10 raw step rows for {topo}/{norm}, got {len(raw_d1)}"
                )
            raw_d1_med = float(np.median(raw_d1))
            raw_cos_med = float(np.median(raw_cos))
            max_diff = max(max_diff, abs(raw_d1_med - bar_d1), abs(raw_cos_med - bar_cos))
            print(f"{norm:<12} {topo:<5} {bar_d1:>12.6f} {raw_d1_med:>12.6f} {bar_cos:>10.6f} {raw_cos_med:>12.6f}")
    if max_diff > 1e-12:
        raise SystemExit(f"figure4 gate failed: bar/summary/raw mismatch {max_diff:.3e}")
    print(f"[verify] max |bar - summary| and |bar - raw median| = {max_diff:.3e}")

    if table_path is None or not table_path.exists():
        return
    lines = table_path.read_text(encoding="utf-8").splitlines()
    for norm in norms_present:
        for topo in ("A", "B", "C"):
            bar_d1, bar_cos, summary_row = series[(topo, norm)]
            prefix = f"bfloat16 & {norm} & {topo} &"
            matches = [line for line in lines if line.startswith(prefix)]
            if len(matches) != 1:
                raise SystemExit(f"figure4 gate failed: no unique Table 4 row for {prefix}")
            cells = [cell.strip() for cell in matches[0].removesuffix("\\\\").split("&")]
            if len(cells) != 6:
                raise SystemExit(f"figure4 gate failed: unexpected Table 4 row shape: {matches[0]}")
            l1_med = _f(summary_row["l1_median"], ".4f")
            l1_q1 = _f(summary_row["l1_q1"], ".4f")
            l1_q3 = _f(summary_row["l1_q3"], ".4f")
            expected_l1 = l1_med if l1_med == l1_q1 == l1_q3 == "0.0000" else f"{l1_med} ({l1_q1}/{l1_q3})"
            expected_l1 = "0" if expected_l1 == "0.0000" else expected_l1
            if cells[4] != expected_l1 or cells[5] != f"{bar_cos:.4f}":
                raise SystemExit(
                    "figure4 gate failed: Table 4 cells "
                    f"[{cells[4]!r}, {cells[5]!r}] != plotted [{expected_l1!r}, {f'{bar_cos:.4f}'!r}]"
                )
    print(f"[verify] every figure4 bar matches its s=1.0 row in {table_path}")


# ---------------------------------------------------------------------------
# Figure 5 — H4: TV_l and test accuracy, ReLU slopes vs GELU
# ---------------------------------------------------------------------------

def figure5(rows: list[dict]) -> None:
    run_rows = [r for r in rows if r["record_type"] == "run"]
    for r in run_rows:
        r["_acc"] = _to_float(r["final_test_acc_pct"])
        r["_tv"] = _to_float(r["loss_total_variation"])

    act_order = ["relu_0.0", "relu_0.5", "relu_1.0", "gelu"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
    x = np.arange(len(act_order))
    width = 0.35
    offsets = {"float32": -width / 2, "bfloat16": width / 2}

    for i, ax in enumerate(axes):
        metric = "_tv" if i == 0 else "_acc"
        ylabel = r"$\mathrm{TV}_\ell$" if i == 0 else "test accuracy (%)"
        for prec in ("float32", "bfloat16"):
            means = []
            for act in act_order:
                vals = [r[metric] for r in run_rows
                        if r["precision"] == prec and r["activation"] == act and r[metric] is not None]
                means.append(float(np.mean(vals)) if vals else np.nan)
            ax.bar(x + offsets[prec], means, width, label=PREC_LABEL[prec])
        ax.set_xticks(x)
        ax.set_xticklabels([ACT_LABEL[a] for a in act_order], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        _style_axes(ax, "activation", ylabel)
    axes[0].legend(title="precision", fontsize=8, title_fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "figure5.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 6: build tables and figures from CSV logs."
    )
    parser.add_argument("--results", default="results", help="results directory")
    parser.add_argument("--tables", default="paper/tables", help="tables output directory")
    parser.add_argument("--figures", default="figures", help="figures output directory")
    args = parser.parse_args()

    global RESULTS, TABLES, FIGURES
    RESULTS = Path(args.results)
    TABLES = Path(args.tables)
    FIGURES = Path(args.figures)

    # Load + validate all CSVs (gate: fail fast if a required column is missing).
    df0 = _load(CSV_EXP0)
    df1 = _load(CSV_EXP1)
    df2step = _load(CSV_EXP2_STEP)
    df2sum = _load(CSV_EXP2_SUMMARY)
    df3 = _load(CSV_EXP3)

    # Tables.
    verified_exp3 = compute_exp3_wilcoxon(df3)
    write_exp3_wilcoxon_verified(verified_exp3, RESULTS / "exp3_wilcoxon_verified.csv")
    for row in verified_exp3:
        if row["comparison"] == "gelu_vs_relu_0.5" and row["metric"] == TV_METRIC:
            p_text = "nan" if row["_p"] is None else f"{row['_p']:.4f}"
            print(
                f"[H4] {row['norm']:<10} {row['precision']:<9} "
                f"TV_l GELU lower in {row['wins_first']}/{row['n_pairs']} seeds, p={p_text} ({row['method']})"
            )

    _write_table(TABLES / "table1.tex", "Experiment 0 probe", build_table1(df0))
    _write_table(TABLES / "table2.tex", "Experiment 1 proportions", build_table2(df1))
    _write_table(TABLES / "table3.tex", "Experiment 2 summary", build_table3(df2sum))
    _write_table(
        TABLES / "table4.tex",
        "Experiment 3 accuracy/TV with metric- and comparator-labelled Wilcoxon p",
        build_table4(df3, verified_exp3),
    )

    # Figures.
    figure_bar_chart(df1)
    print("[figure] wrote figures/figure1.pdf  (H1, H2)")
    figure2(df1)
    print("[figure] wrote figures/figure2.pdf  (H2)")
    figure3(df2step)
    print("[figure] wrote figures/figure3.pdf  (H3)")
    figure4(df2sum)
    print("[figure] wrote figures/figure4.pdf  (H3)")
    verify_figure4(df2sum, df2step, TABLES / "table3.tex")
    figure5(df3)
    print("[figure] wrote figures/figure5.pdf  (H4)")

    print("Stage 6 complete: tables in paper/tables/, figures in figures/.")


if __name__ == "__main__":
    main()

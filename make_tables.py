"""Aggregate results/*.json into LaTeX tables and PDF figures for the conference paper.

Usage: python make_tables.py   (set PAPER_DIR to choose the output folder)
Writes tables/{datasets,main,ablation,efficiency}.tex and figures/{sparsity,lambda}.pdf into the paper
folder (default: the local conference-paper folder if present, else ./paper_out) and prints a plain-text summary.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
_LOCAL_PAPER = (ROOT.parents[1] / "Conference Paper" / "conference-latex-template - Copy"
                / "IEEE-conference-template-062824")
PAPER = Path(os.environ.get("PAPER_DIR", _LOCAL_PAPER if _LOCAL_PAPER.exists() else ROOT / "paper_out"))
TABLES, FIGURES = PAPER / "tables", PAPER / "figures"
DATASETS = [("gowalla", "Gowalla"), ("nyc", "Foursquare-NYC")]
MAIN = [("mostpop", "MostPop"), ("mf", "MF-BPR"), ("lightgcn", "LightGCN"), ("sgl", "SGL"),
        ("simgcl", "SimGCL"), ("st_adagcl", "ST-AdaGCL-lite (ours)")]
ABLATION = [("st_adagcl", "Full model"), ("st_adagcl_nocl", "w/o contrastive loss"),
            ("st_adagcl_nodenoise", "w/o denoising view"), ("st_adagcl_notime", "w/o time-slot embedding")]
METRICS = ["Acc@10", "Acc@20", "NDCG@10", "NDCG@20"]


def load():
    runs = defaultdict(list)  # (dataset, tag) -> list of result dicts
    for f in (ROOT / "results").glob("*/*.json"):
        r = json.loads(f.read_text())
        runs[(r["dataset"], r["tag"])].append(r)
    return runs


def agg(rs, metric, key="test_event"):
    v = np.array([r[key][metric] for r in rs])
    return v.mean(), v.std()


def fmt(m, s, best=False, second=False):
    txt = f"{m:.4f}" + (f"$\\pm${s:.4f}" if s > 0 else "")
    if best:
        return f"\\textbf{{{txt}}}"
    if second:
        return f"\\underline{{{txt}}}"
    return txt


def main_table(runs):
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Next-POI recommendation results (mean$\\pm$std over 3 seeds, ranking over all unvisited POIs). "
             "Best in bold, second best underlined.}", "\\label{tab:main}",
             "\\resizebox{\\textwidth}{!}{%",
             "\\begin{tabular}{l" + "c" * (len(METRICS) * len(DATASETS)) + "}", "\\hline",
             " & " + " & ".join(f"\\multicolumn{{{len(METRICS)}}}{{c}}{{{n}}}" for _, n in DATASETS) + " \\\\",
             "Model & " + " & ".join(METRICS * len(DATASETS)) + " \\\\", "\\hline"]
    ranks = {}
    for ds, _ in DATASETS:
        for met in METRICS:
            vals = sorted({round(agg(runs[(ds, t)], met)[0], 6) for t, _ in MAIN if runs.get((ds, t))}, reverse=True)
            ranks[(ds, met)] = vals
    for tag, name in MAIN:
        cells = []
        for ds, _ in DATASETS:
            for met in METRICS:
                rs = runs.get((ds, tag))
                if not rs:
                    cells.append("--")
                    continue
                m, s = agg(rs, met)
                order = ranks[(ds, met)]
                cells.append(fmt(m, s, best=round(m, 6) == order[0], second=len(order) > 1 and round(m, 6) == order[1]))
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if tag == "simgcl":
            lines.append("\\hline")
    # relative improvement of ours over the best baseline
    cells = []
    for ds, _ in DATASETS:
        for met in METRICS:
            ours = runs.get((ds, "st_adagcl"))
            base = [agg(runs[(ds, t)], met)[0] for t, _ in MAIN[:-1] if runs.get((ds, t))]
            cells.append(f"{(agg(ours, met)[0] / max(base) - 1) * 100:+.1f}\\%" if ours and base else "--")
    lines += ["\\hline", "Improv. vs best baseline & " + " & ".join(cells) + " \\\\", "\\hline",
              "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(lines)


def ablation_table(runs):
    mets = ["Acc@20", "NDCG@20"]
    lines = ["\\begin{table}[t]", "\\centering", "\\caption{Ablation study (NYC: mean over 3 seeds; Gowalla: seed 0).}",
             "\\label{tab:ablation}", "\\resizebox{\\columnwidth}{!}{%",
             "\\begin{tabular}{l" + "c" * (len(mets) * len(DATASETS)) + "}", "\\hline",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in DATASETS) + " \\\\",
             "Variant & " + " & ".join(mets * len(DATASETS)) + " \\\\", "\\hline"]
    for tag, name in ABLATION:
        cells = []
        for ds, _ in DATASETS:
            for met in mets:
                rs = runs.get((ds, tag))
                cells.append(f"{agg(rs, met)[0]:.4f}" if rs else "--")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


def dataset_table():
    rows = [("Users", "users"), ("POIs", "pois"), ("Interactions", "interactions"),
            ("Train / Val / Test", None), ("Density", "density")]
    stats = {ds: json.loads((ROOT / "data" / ds / "stats.json").read_text()) for ds, _ in DATASETS}
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Dataset statistics after 10-core filtering and first-visit deduplication.}",
             "\\label{tab:datasets}", "\\resizebox{\\columnwidth}{!}{%",
             "\\begin{tabular}{l" + "r" * len(DATASETS) + "}", "\\hline",
             "Statistic & " + " & ".join(n for _, n in DATASETS) + " \\\\", "\\hline"]
    for name, key in rows:
        cells = []
        for ds, _ in DATASETS:
            s = stats[ds]
            if key is None:
                cells.append(f"{s['train']:,} / {s['val']:,} / {s['test']:,}")
            elif key == "density":
                cells.append(f"{s[key] * 100:.3f}\\%")
            else:
                cells.append(f"{s[key]:,}")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


def logged_epoch_time(ds, tag, seed=0):
    """Median of the per-epoch times printed in a run's log (every eval epoch).

    Seed 0 is used because later Gowalla seeds ran with the GPU throttled (and one across a
    machine sleep), which inflates their wall-clock times about five-fold for every model alike.
    """
    log = ROOT / "logs" / f"{ds}_{tag}_seed{seed}.log"
    if not log.exists():
        return None
    ts = [float(line.split()[2].rstrip("s")) for line in log.read_text().splitlines() if line.startswith("epoch")]
    return float(np.median(ts)) if ts else None


def efficiency_table(runs):
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Training cost on Gowalla (GTX 1660 Ti, seed 0): median seconds per epoch, "
             "mean epochs until early stopping over 3 seeds, and median top-20 latency of a single request.}",
             "\\label{tab:efficiency}", "\\begin{tabular}{lrrr}", "\\hline",
             "Model & s/epoch & epochs & latency (ms) \\\\", "\\hline"]
    for tag, name in MAIN[1:]:
        rs = runs.get(("gowalla", tag))
        sec = logged_epoch_time("gowalla", tag)
        if rs and sec is not None:
            lines.append(f"{name} & {sec:.1f} & {np.mean([r['epochs_run'] for r in rs]):.0f} & "
                         f"{np.median([r['latency_ms'] for r in rs]):.2f} \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def sparsity_figure(runs):
    shown = [("lightgcn", "LightGCN"), ("sgl", "SGL"), ("st_adagcl", "ST-AdaGCL-lite")]
    groups = ["sparse", "medium", "dense"]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7, 2.4))
    for ax, (ds, dname) in zip(axes, DATASETS):
        width = 0.8 / len(shown)
        for j, (tag, name) in enumerate(shown):
            rs = runs.get((ds, tag))
            if not rs:
                continue
            vals = [np.mean([r["test_event"]["groups"][g]["Acc@20"] for r in rs]) for g in groups]
            ax.bar(np.arange(3) + (j - 1) * width, vals, width, label=name)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Sparse", "Medium", "Dense"])
        ax.set_title(dname, fontsize=9)
        ax.set_ylabel("Acc@20", fontsize=8)
        ax.tick_params(labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(shown), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGURES / "sparsity.pdf")
    plt.close(fig)


def lambda_figure(runs):
    """Validation NDCG@20 vs lambda_cl for each contrastive model (the sweep is run on NYC only)."""
    lams = [0.05, 0.1, 0.2]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    plotted = False
    for tag, name in [("sgl", "SGL"), ("simgcl", "SimGCL"), ("st_adagcl", "ST-AdaGCL-lite")]:
        xs, ys = [], []
        for lam in lams:
            rs = runs.get(("nyc", f"{tag}_lam{lam}"))
            if rs:
                xs.append(lam)
                ys.append(np.mean([r["best_val_NDCG@20"] for r in rs]))
        if xs:
            ax.plot(xs, ys, marker="o", label=name)
            plotted = True
    if plotted:
        ax.set_xlabel("$\\lambda_{cl}$", fontsize=8)
        ax.set_ylabel("Val NDCG@20 (NYC)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURES / "lambda.pdf")
    plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = load()
    (TABLES / "datasets.tex").write_text(dataset_table())
    (TABLES / "main.tex").write_text(main_table(runs))
    (TABLES / "ablation.tex").write_text(ablation_table(runs))
    (TABLES / "efficiency.tex").write_text(efficiency_table(runs))
    sparsity_figure(runs)
    lambda_figure(runs)
    for (ds, tag), rs in sorted(runs.items()):
        means = {m: round(agg(rs, m)[0], 4) for m in METRICS}
        print(f"{ds:8s} {tag:22s} seeds={len(rs)} {means}")
    print(f"wrote tables and figures to {PAPER}")


if __name__ == "__main__":
    main()

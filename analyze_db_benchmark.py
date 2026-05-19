"""
Simple DB benchmark analysis — time + memory trends.
Usage: python simple_analysis.py results.json meta.jsonl
Plots saved to: plots/

Trendlines use median (robust against occasional slow outlier runs, CV 5-35%).
Min/max bands show the real spread across circuits at each x value.
"""
import json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ── Load & flatten ────────────────────────────────────────────────────────────
def load(results_path, meta_path):
    with open(results_path) as f:
        data = json.load(f)
    meta = {}
    with open(meta_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                meta[r["hash"]] = r

    rows = []
    for circuit, sizes in data.items():
        m = meta.get(circuit, {})
        sparsity = m.get("statevector_saved_sparsity", np.nan)
        for size, dbs in sizes.items():
            for db, res in dbs.items():
                if not res or res.get("time") is None:
                    continue
                times = [t for t in res["time"]   if t is not None]
                mems  = [v for v in res.get("memory", []) if v is not None]
                if not times:
                    continue
                rows.append({
                    "circuit_full": circuit,
                    "db":          db,
                    "med_time":    np.median(times),
                    "med_mem":     np.median(mems) if mems else np.nan,
                    "num_qubits":  m.get("num_qubits", np.nan),
                    "num_gates":   m.get("num_gates",  np.nan),
                    "sparsity":    sparsity,
                    "sparsity_band": (
                        "sparse\n(0-0.33)"    if sparsity <= 0.33 else
                        "mixed\n(0.33-0.67)"  if sparsity <= 0.67 else
                        "dense\n(0.67-1.0)"
                    ) if not np.isnan(sparsity) else "unknown",
                })
    return pd.DataFrame(rows)

# ── Panel helpers ─────────────────────────────────────────────────────────────
BANDS = ["sparse\n(0-0.33)", "mixed\n(0.33-0.67)", "dense\n(0.67-1.0)"]

def panel_line(ax, df, metric, x_col, xlabel, title, palette):
    """Trendline = median across circuits; band = min/max."""
    dbs = sorted(df["db"].unique())
    for db in dbs:
        sub = df[df["db"] == db].dropna(subset=[metric, x_col])
        grp = sub.groupby(x_col)[metric]
        med = grp.median()
        mn  = grp.min()
        mx  = grp.max()
        ax.plot(med.index, med.values, marker="o", label=db,
                color=palette[db], linewidth=1.8)
        ax.fill_between(med.index, mn.values, mx.values,
                        color=palette[db], alpha=0.12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7, ncol=2)

def panel_bar(ax, df, metric, title, palette):
    dbs = sorted(df["db"].unique())
    x   = np.arange(len(BANDS))
    w   = 0.8 / len(dbs)
    for i, db in enumerate(dbs):
        sub  = df[df["db"] == db].dropna(subset=[metric])
        grp  = sub.groupby("sparsity_band")[metric]
        vals = [grp.median().get(b, np.nan) for b in BANDS]
        lo   = [grp.min().get(b, np.nan)    for b in BANDS]
        hi   = [grp.max().get(b, np.nan)    for b in BANDS]
        xpos = x + i * w
        ax.bar(xpos, vals, width=w * 0.9, label=db,
               color=palette[db], alpha=0.85)
        # error bars showing min/max
        yerr_lo = [v - l if not np.isnan(v) and not np.isnan(l) else 0
                   for v, l in zip(vals, lo)]
        yerr_hi = [h - v if not np.isnan(v) and not np.isnan(h) else 0
                   for v, h in zip(vals, hi)]
        ax.errorbar(xpos + w * 0.45 / 2, vals,
                    yerr=[yerr_lo, yerr_hi],
                    fmt="none", color="black", capsize=2, linewidth=0.8)
    ax.set_xticks(x + w * (len(dbs) - 1) / 2)
    ax.set_xticklabels(BANDS, fontsize=8)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7, ncol=2)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: python simple_analysis.py results.json meta.jsonl")

    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)

    print(f"\nLoading {sys.argv[1]} ...")
    df = load(sys.argv[1], sys.argv[2])
    print(f"  {len(df)} valid (circuit, db) records\n")

    # df      = df[~df["db"].str.startswith("np-")]
    dbs     = sorted(df["db"].unique())
    palette = dict(zip(dbs, plt.cm.tab10.colors))

    # ── Win counts ────────────────────────────────────────────────────────────
    for metric, label in [("med_time", "time"), ("med_mem", "memory")]:
        sub  = df.dropna(subset=[metric])
        idx  = sub.groupby("circuit_full")[metric].idxmin()
        wins = sub.loc[idx, "db"].value_counts()
        print(f"=== Win counts -- best {label} per circuit (n={sub['circuit_full'].nunique()}) ===")
        for db in dbs:
            print(f"  {db:<18} {wins.get(db, 0):>3}")
        print()

    # ── 2x3 figure ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        "DB performance trends  —  median +/- min/max band across circuits\n"
        "top: time (s)   |   bottom: memory (KB)",
        fontsize=12, fontweight="bold"
    )

    panel_line(axes[0][0], df, "med_time", "num_qubits", "num_qubits", "Time vs qubits",   palette)
    panel_bar (axes[0][1], df, "med_time",                              "Time vs sparsity",  palette)
    panel_line(axes[0][2], df, "med_time", "num_gates",  "num_gates",  "Time vs gates",     palette)

    panel_line(axes[1][0], df, "med_mem",  "num_qubits", "num_qubits", "Memory vs qubits",  palette)
    panel_bar (axes[1][1], df, "med_mem",                              "Memory vs sparsity", palette)
    panel_line(axes[1][2], df, "med_mem",  "num_gates",  "num_gates",  "Memory vs gates",   palette)

    plt.tight_layout()
    out = out_dir / "trends.pdf"
    plt.savefig(out, dpi=150)
    print(f"Plot saved: {out}")

if __name__ == "__main__":
    main()
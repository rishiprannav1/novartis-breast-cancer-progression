"""
Generate publication-quality summary plots for the README from verified,
recorded experiment results only (no synthetic or interpolated values).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# Clean, modern styling
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.8,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
})


def plot_cv_by_version():
    # Exact 10x5 Repeated Stratified CV (50 folds, seed=42) from experiment log
    labels = [
        "Baseline\n(28f RidgeCox)",
        "V1\n(123f Ens)",
        "V3\n(209f Ens)",
        "V4\n(223f TI Ens)",
        "V5\n(Non-PH AFT)",
        "V6\n(Dual-View*)",
        "V7 ST1\n(229f 60L/40T)",
        "V7 ST2\n(G137 70L/30T)",
    ]
    means = np.array([0.62067, 0.64182, 0.64315, 0.64392, 0.64634, 0.64986, 0.64662, 0.65086])
    stds = np.array([0.02186, 0.02157, 0.02122, 0.02112, 0.02095, 0.02275, 0.02106, 0.02278])
    # Exact unseen seed=2026 (50 folds) only where actually measured
    unseen_idx = [5, 6, 7]
    unseen_vals = [0.65019, 0.64763, 0.65122]

    colors = [
        "#94A3B8", "#64748B", "#475569", "#3B82F6",
        "#0EA5E9", "#6366F1", "#14B8A6", "#10B981",
    ]

    fig, ax = plt.subplots(figsize=(10.6, 5.4), dpi=180)
    x = np.arange(len(labels))
    bars = ax.bar(
        x, means, yerr=stds, capsize=4, width=0.66, color=colors,
        edgecolor="#FFFFFF", linewidth=0.9,
        error_kw={"ecolor": "#475569", "elinewidth": 1.1, "capthick": 1.1},
        zorder=3, label="Primary CV (10x5 = 50 folds, seed=42) ± 1 SD",
    )
    ax.scatter(
        unseen_idx, unseen_vals, marker="D", s=62, color="#F59E0B",
        edgecolor="#78350F", linewidth=0.9, zorder=5,
        label="Unseen-seed CV (10x5 = 50 folds, seed=2026)",
    )

    for i, (m, sd) in enumerate(zip(means, stds)):
        ax.text(
            i, m + sd + 0.0022, f"{m:.5f}",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A",
        )

    ax.axhline(means[0], color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0.585, 0.684)
    ax.set_ylabel("Harrell's C-index (higher is better)")
    ax.set_title("Cross-Validation Progression by Version (STUDYTYPE = 2 Registry)", pad=14)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9)

    fig.text(
        0.015, 0.01,
        "*V6 recorded CV (0.64986 / 0.65019) included DeepAFT (0.6145), which was removed in the final notebook. "
        "Error bars show fold SD (n = 50).",
        fontsize=7.6, color="#64748B",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    out = ASSETS / "cv_by_version.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


def plot_cv_vs_public_lb():
    # Exact verified (CV, Public LB) pairs — Kaggle rounds Public LB to 2 decimal places!
    entries = [
        ("V1", 0.64182, 0.70, "#64748B", (-26, -28), "Rank 2589"),
        ("V3", 0.64315, 0.70, "#475569", (-10, 14),  "Rank 2433"),
        ("V4", 0.64392, 0.70, "#3B82F6", (10, -16),  "ST1 Trial-Inv"),
        ("V5 (Best LB)", 0.64634, 0.71, "#0EA5E9", (-46, 13), "Non-PH AFT"),
        ("V6", 0.64986, 0.70, "#6366F1", (10, 13),   "Pruned GOLD-137f"),
    ]
    # V7 has two per-study branches measured on ST2 CV (no single combined CV without ST1 labels)
    v7_st1_cv, v7_st2_cv, v7_lb = 0.64662, 0.65086, 0.70

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=180)
    # Shaded 2-decimal rounding bands for displayed 0.70 and 0.71
    ax.axhspan(0.695, 0.705, color="#E2E8F0", alpha=0.55, zorder=1, label="Displayed 0.70 band [0.695, 0.705)")
    ax.axhspan(0.705, 0.715, color="#BAE6FD", alpha=0.40, zorder=1, label="Displayed 0.71 band [0.705, 0.715)")
    ax.axhline(0.705, color="#0284C7", linestyle="--", linewidth=1.0, zorder=2)

    for name, cv, lb, col, offset, note in entries:
        ax.scatter(cv, lb, s=115, color=col, edgecolor="#FFFFFF", linewidth=1.4, zorder=4)
        ax.annotate(
            f"{name}\n({cv:.5f}, {lb:.2f})",
            xy=(cv, lb), xytext=offset, textcoords="offset points",
            fontsize=8.3, fontweight="bold" if "V5" in name else "normal",
            color="#0F172A",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.8},
            zorder=5,
        )

    # Plot V7's two exact branch CVs connected horizontally at displayed LB = 0.70
    ax.plot([v7_st1_cv, v7_st2_cv], [v7_lb, v7_lb], color="#10B981", linewidth=2.2, linestyle=":", zorder=3)
    ax.scatter([v7_st1_cv, v7_st2_cv], [v7_lb, v7_lb], s=95, marker="s", color="#10B981", edgecolor="#FFFFFF", linewidth=1.2, zorder=4, label="V7 branches (ST1: 0.64662, ST2: 0.65086)")
    ax.annotate("V7 ST1\n(0.64662)", xy=(v7_st1_cv, v7_lb), xytext=(-22, -30), textcoords="offset points", fontsize=7.8, color="#065F46", arrowprops={"arrowstyle": "-", "color": "#10B981", "lw": 0.8})
    ax.annotate("V7 ST2\n(0.65086)", xy=(v7_st2_cv, v7_lb), xytext=(-14, -30), textcoords="offset points", fontsize=7.8, color="#065F46", arrowprops={"arrowstyle": "-", "color": "#10B981", "lw": 0.8})

    ax.set_xlim(0.6400, 0.6530)
    ax.set_ylim(0.692, 0.717)
    ax.set_yticks([0.695, 0.70, 0.705, 0.71, 0.715])
    ax.set_xlabel("Local 50-Fold CV — Harrell's C-index (STUDYTYPE = 2 only)")
    ax.set_ylabel("Public Leaderboard Score (rounded to 2 decimals)")
    ax.set_title("Local CV vs. Public Leaderboard (Highlighting 2-Decimal Rounding)", pad=14)
    ax.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4)

    fig.text(
        0.015, 0.01,
        "Public LB = 35% of test (~120 ST1 + ~200 ST2), equally weighted across STUDYTYPE 1 & 2, displayed rounded to 0.01.",
        fontsize=7.6, color="#64748B",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    out = ASSETS / "cv_vs_public_lb.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


def plot_event_fraction_by_time():
    # Exact 200-day bin counts from Phase 1 PROGRESSDAY audit (606 events, 539 censored in [100, 2500);
    # 1 additional censored observation at Day 2515 brings total to 1,146 patients).
    bin_labels = [
        "100–\n300", "300–\n500", "500–\n700", "700–\n900",
        "900–\n1100", "1100–\n1300", "1300–\n1500", "1500–\n1700",
        "1700–\n1900", "1900–\n2100", "2100–\n2300", "2300–\n2500",
    ]
    events = np.array([154, 119, 100, 75, 53, 52, 24, 15, 10, 4, 0, 0], dtype=float)
    censored = np.array([81, 42, 35, 30, 27, 19, 72, 76, 59, 61, 25, 12], dtype=float)
    totals = events + censored
    ev_frac = events / totals

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.2, 6.4), dpi=180, sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
    )
    x = np.arange(len(bin_labels))

    # Top: event fraction by follow-up interval
    ax1.bar(x, ev_frac, width=0.68, color=["#0EA5E9" if i < 6 else "#F97316" for i in range(len(x))], edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax1.axvline(5.5, color="#DC2626", linestyle="--", linewidth=1.3, zorder=4)
    ax1.text(5.65, 0.80, "Administrative censoring\nwave starts (~Day 1300)", color="#B91C1C", fontsize=8.6, fontweight="bold", va="top")
    for i, f in enumerate(ev_frac):
        ax1.text(i, f + 0.025, f"{f:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax1.set_ylim(0, 0.90)
    ax1.set_ylabel("Event Fraction\n(events / bin total)")
    ax1.set_title("Event Fraction & Censoring Distribution by Follow-Up Time (Train, n = 1,146)", pad=12)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Bottom: stacked event vs censored patient counts
    ax2.bar(x, events, width=0.68, color="#1D4ED8", edgecolor="#FFFFFF", linewidth=0.6, label="Progressed (PROGRESS = 1, n = 606)", zorder=3)
    ax2.bar(x, censored, width=0.68, bottom=events, color="#CBD5E1", edgecolor="#FFFFFF", linewidth=0.6, label="Censored (PROGRESS = 0, n = 539 shown*)", zorder=3)
    ax2.axvline(5.5, color="#DC2626", linestyle="--", linewidth=1.3, zorder=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_labels, fontsize=8.8)
    ax2.set_xlabel("PROGRESSDAY Interval (days)")
    ax2.set_ylabel("Patients per Bin")
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8)

    fig.text(
        0.015, 0.01,
        "*One additional censored record at Day 2515 lies beyond the [100, 2500) histogram bins (606 + 539 + 1 = 1,146 total).",
        fontsize=7.6, color="#64748B",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = ASSETS / "event_fraction_by_time.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    plot_cv_by_version()
    plot_cv_vs_public_lb()
    plot_event_fraction_by_time()

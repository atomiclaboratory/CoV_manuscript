from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import ENDEMIC_HCOVS, PALETTE, setup_plotting_theme


def save_publication_figure(fig: plt.Figure, base_path: Path) -> None:
    setup_plotting_theme()
    fig.savefig(f"{base_path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{base_path}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_figure1_n_vs_s_trajectories(df_log: pd.DataFrame, output_base: Path) -> None:
    setup_plotting_theme()
    visits = ["baseline", "v2plus28", "v2plus180"]
    visit_labels = ["Baseline", "Day 28 Post-V2", "Day 180 Post-V2"]

    sub_visits = df_log[df_log["visit_reason"].isin(visits)].drop_duplicates(
        subset=["pubid", "visit_reason"]
    )
    piv_s = sub_visits.pivot(index="pubid", columns="visit_reason", values="cov_2s")
    piv_n = sub_visits.pivot(index="pubid", columns="visit_reason", values="cov_2n")
    complete_ids = set(piv_s.dropna(subset=visits).index) & set(piv_n.dropna(subset=visits).index)
    df_paired = sub_visits[sub_visits["pubid"].isin(complete_ids)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for ax, (group, title) in zip(
        axes, (("convalescent", "Previously Infected"), ("naive", "Infection-Naive"))
    ):
        sub = df_paired[df_paired["exposure"] == group].copy()
        n_paired = int(sub["pubid"].nunique())
        sub["visit_reason"] = pd.Categorical(sub["visit_reason"], categories=visits, ordered=True)

        sns.lineplot(
            data=sub,
            x="visit_reason",
            y="cov_2n",
            label="Nucleocapsid (N) IgG",
            marker="o",
            color=PALETTE[3],
            errorbar=("ci", 95),
            err_style="bars",
            ax=ax,
        )
        sns.lineplot(
            data=sub,
            x="visit_reason",
            y="cov_2s",
            label="Spike (S) IgG",
            marker="s",
            color=PALETTE[0],
            errorbar=("ci", 95),
            err_style="bars",
            ax=ax,
        )

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(visit_labels)
        ax.set_title(f"{title} (Paired n={n_paired})")
        ax.set_xlabel("Visit")
        ax.legend(frameon=True, loc="lower right")
        sns.despine(ax=ax)

    axes[0].set_ylabel("Antibody Titer (log10 AU/mL)")
    fig.suptitle("Paired SARS-CoV-2 Spike and Nucleocapsid IgG Trajectories (Mean, 95% CI)", y=1.02)
    fig.tight_layout()
    save_publication_figure(fig, output_base)


def plot_figure2_model_ablation_and_weights(
    ablation_results: Dict[str, Dict], output_base: Path
) -> None:
    setup_plotting_theme()
    fig, (ax_roc, ax_coef) = plt.subplots(1, 2, figsize=(11.6, 4.8))

    plot_models = [
        ("clinical_demographics", "Clinical/Demographic Only", PALETTE[0]),
        ("clinical_plus_raw_composite", "Clinical + Raw Composite", PALETTE[2]),
        ("clinical_plus_corrected_composite", "Clinical + Residualized Composite", PALETTE[1]),
        ("hcov_only_corrected_composite", "hCoV Composite Only (Residualized)", PALETTE[3]),
    ]
    for key, label, color in plot_models:
        res = ablation_results[key]
        ax_roc.plot(
            res["fpr"],
            res["tpr"],
            color=color,
            lw=2.0,
            label=f"{label} (CV AUC = {res['mean_auc']:.2f} +/- {res['std_auc']:.2f})",
        )

    ax_roc.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Chance (AUC = 0.50)")
    ax_roc.set_title("A. Nested CV ROC Comparison (Top vs Bottom 25%)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", frameon=True, fontsize=8)
    sns.despine(ax=ax_roc)

    feat_df = ablation_results["clinical_plus_corrected_composite"]["feature_summary"].copy()
    feat_df = feat_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(feat_df))
    colors = [PALETTE[0] if c >= 0 else PALETTE[3] for c in feat_df["mean_coef"]]

    ax_coef.axvline(0.0, color="gray", linestyle="--", lw=1.0)
    ax_coef.barh(
        y_pos,
        feat_df["mean_coef"],
        xerr=feat_df["sd_coef"],
        color=colors,
        alpha=0.85,
        capsize=3,
    )
    labels = [
        f"{row['feature']} ({row['selection_freq'] * 100:.0f}%)" for _, row in feat_df.iterrows()
    ]
    ax_coef.set_yticks(y_pos)
    ax_coef.set_yticklabels(labels)
    ax_coef.set_xlabel("Standardized L1 Coefficient (Mean +/- SD)")
    ax_coef.set_title("B. Full-Rank Composite Model Weights")
    sns.despine(ax=ax_coef)

    fig.tight_layout()
    save_publication_figure(fig, output_base)


def plot_figure3_permutation_test(
    observed_auc: float, null_aucs: np.ndarray, p_val: float, output_base: Path
) -> None:
    setup_plotting_theme()
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    sns.histplot(
        null_aucs, bins=35, kde=True, color="dimgray", label="Permuted Null Distribution", ax=ax
    )
    ax.axvline(
        observed_auc,
        color=PALETTE[3],
        linestyle="--",
        lw=2.2,
        label=f"Observed AUC = {observed_auc:.3f} (P = {p_val:.4f})",
    )
    ax.set_title(f"Full-Pipeline Permutation Test ({len(null_aucs)} Iterations)")
    ax.set_xlabel("Cross-Validated ROC AUC")
    ax.set_ylabel("Frequency")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1.25)
    ax.legend(loc="upper left", frameon=True)
    sns.despine(ax=ax)
    save_publication_figure(fig, output_base)


def _format_p_value(p_val: float) -> str:
    if p_val < 1e-4:
        return f"P = {p_val:.1e}"
    return f"P = {p_val:.4f}"


def plot_figure4_hcov_recall(
    df_log: pd.DataFrame, recall_df: pd.DataFrame, output_base: Path
) -> None:
    setup_plotting_theme()
    base_df = df_log[df_log["visit_reason"] == "baseline"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2_df = df_log[df_log["visit_reason"] == "v2plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v3_df = df_log[df_log["visit_reason"] == "v3plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")

    antigen_titles = {
        "oc43_s": "HCoV-OC43 (Beta)",
        "hku1_s": "HCoV-HKU1 (Beta)",
        "229e_s": "HCoV-229E (Alpha)",
        "nl63_s": "HCoV-NL63 (Alpha)",
    }
    ordered_antigens = ("oc43_s", "hku1_s", "229e_s", "nl63_s")
    comparisons = ["v2plus28", "v3plus28"]
    all_stats = recall_df[recall_df["stratum"] == "all"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.0))
    for ax, antigen in zip(axes.ravel(), ordered_antigens):
        if antigen not in ENDEMIC_HCOVS:
            continue

        records = []
        for comp_visit, comp_df in (("v2plus28", v2_df), ("v3plus28", v3_df)):
            paired = pd.DataFrame(
                {"base": base_df[antigen], "follow": comp_df[antigen].reindex(base_df.index)}
            ).dropna()
            delta = paired["follow"] - paired["base"]
            for val in delta.to_numpy(dtype=float):
                records.append({"comparison": comp_visit, "delta_log10": val})

        delta_df = pd.DataFrame(records)
        ax.axhline(0.0, color="gray", linestyle="--", lw=1.1, zorder=1)
        sns.boxplot(
            data=delta_df,
            x="comparison",
            y="delta_log10",
            hue="comparison",
            order=comparisons,
            palette="Blues" if antigen in ("oc43_s", "hku1_s") else "Greys",
            width=0.45,
            showfliers=False,
            boxprops={"alpha": 0.85},
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=delta_df,
            x="comparison",
            y="delta_log10",
            order=comparisons,
            color="black",
            alpha=0.16,
            size=3.0,
            jitter=0.18,
            ax=ax,
        )

        row_v2 = all_stats[
            (all_stats["antigen"] == antigen) & (all_stats["comparison"] == "baseline_vs_v2plus28")
        ].iloc[0]
        row_v3 = all_stats[
            (all_stats["antigen"] == antigen) & (all_stats["comparison"] == "baseline_vs_v3plus28")
        ].iloc[0]

        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - 0.20 * (ymax - ymin), ymax)

        annotation = (
            f"v2+28 (paired n={row_v2['n_paired']}): {row_v2['median_fold_change']:.2f}x, "
            f"Holm {_format_p_value(row_v2['holm_p'])}\n"
            f"v3+28 (paired n={row_v3['n_paired']}): {row_v3['median_fold_change']:.2f}x, "
            f"Holm {_format_p_value(row_v3['holm_p'])}"
        )
        ax.text(
            0.03,
            0.03,
            annotation,
            transform=ax.transAxes,
            fontsize=8,
            va="bottom",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "lightgray"},
        )
        ax.set_title(antigen_titles[antigen])
        ax.set_xlabel("")
        ax.set_ylabel("Paired Change from Baseline (delta log10 AU/mL)")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(
            [
                f"Post-Dose 2 (v2+28)\n(paired n={row_v2['n_paired']})",
                f"Post-Dose 3 (v3+28)\n(paired n={row_v3['n_paired']})",
            ]
        )
        sns.despine(ax=ax)

    fig.suptitle("Paired Within-Participant Endemic Coronavirus Spike IgG Change", y=1.01)
    fig.tight_layout()
    save_publication_figure(fig, output_base)

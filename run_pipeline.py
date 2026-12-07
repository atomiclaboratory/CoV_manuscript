import os
import sys
import time
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

sys.dont_write_bytecode = True

import joblib
import pandas as pd

current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir))

from src.config import (
    CHECKPOINT_DIR,
    CV_FOLDS,
    CV_REPEATS,
    INVENTORY_FILE,
    N_PERMUTATIONS,
    PLOTS_DIR,
    RANDOM_STATE,
    RAW_DATA_FILE,
    SUMMARY_FILE,
    make_output_dirs,
)
from src.data_loader import generate_data_inventory, load_data
from src.extended_analyses import (
    run_adjusted_regimen_and_hybrid_ols,
    run_baseline_exposure_confounding,
    run_binding_neutralization_correlations,
    run_dose3_booster_rescue,
    run_dosing_interval_comparisons,
    run_first_dose_and_functional_ols,
    run_full_paired_decline_ols,
    run_hybrid_functional_comparisons,
    run_score_formulation_audit,
    run_subset_characteristics,
)
from src.feature_engineering import (
    add_descriptive_baseline_features,
    build_longitudinal_matrix,
    extract_extreme_phenotypes,
)
from src.models import (
    build_classification_pipeline,
    run_continuous_magnitude_ols,
    run_full_pipeline_permutation_test,
    run_longitudinal_decline_ols,
    run_model_ablations,
    run_paired_recall_tests,
    run_univariate_screening,
)
from src.plotting import (
    plot_figure1_n_vs_s_trajectories,
    plot_figure2_model_ablation_and_weights,
    plot_figure3_permutation_test,
    plot_figure4_hcov_recall,
)
from src.preprocessing import fit_baseline_cross_reactivity_summary, floor_and_log10


def log_summary(text: str, mode: str = "a") -> None:
    with open(SUMMARY_FILE, mode, encoding="utf-8") as fh:
        fh.write(text + "\n")


def _fmt_float(value: float) -> str:
    if pd.isna(value):
        return "NaN"
    if 0.0 < abs(value) < 1e-3:
        return f"{value:.4e}"
    return f"{value:.4f}"


def format_ols_table(model) -> str:
    ci = model.conf_int()
    df = pd.DataFrame(
        {
            "coef": model.params,
            "se_hc3": model.bse,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_value": model.pvalues,
        }
    )
    return df.to_string(float_format=_fmt_float)


def main() -> None:
    start_time = time.time()
    make_output_dirs()

    log_summary("SARS-CoV-2 VACCINE RESPONSE SEROLOGY ANALYSIS SUMMARY", mode="w")
    log_summary("=" * 72 + "\n")

    print("[1/8] Loading data and writing inventory...")
    df_raw = load_data(RAW_DATA_FILE)
    generate_data_inventory(df_raw, INVENTORY_FILE)
    print(f"      Loaded {len(df_raw)} records ({df_raw['pubid'].nunique()} unique participants).")

    print("[2/8] Applying log10 transformation and baseline cross-reactivity audit...")
    df_log = floor_and_log10(df_raw)
    bg_summary = fit_baseline_cross_reactivity_summary(df_log)

    log_summary("1. BASELINE CROSS-REACTIVITY REGRESSION (log10(hCoV) ~ mers_s + cov_1s, HC3)")
    for subset_label, subset_dict in bg_summary.items():
        log_summary(f"   [{subset_label}]")
        for hcov, stats_dict in subset_dict.items():
            log_summary(
                f"   - {hcov:<8}: N={stats_dict['n']}, R2={stats_dict['r2']:.4f}, "
                f"beta_mers={stats_dict['beta_mers']:.4f} (P={stats_dict['p_mers']:.2e}), "
                f"beta_cov1={stats_dict['beta_cov1']:.4f} (P={stats_dict['p_cov1']:.2e})"
            )
    log_summary("")

    print("[3/8] Building paired longitudinal cohorts...")
    df_mag, df_decay = build_longitudinal_matrix(df_raw, df_log)
    df_mag_desc = add_descriptive_baseline_features(df_mag)
    df_decay_desc = add_descriptive_baseline_features(df_decay)

    df_ext, y_ext, q_low, q_high = extract_extreme_phenotypes(df_mag, quantile=0.25)
    df_ext_desc = df_mag_desc.loc[df_ext.index].copy()
    df_ext_desc["target_class"] = y_ext

    n_sero_v2 = int(df_mag["n_seroconv_v2p28"].sum())
    n_sero_v2_naive = int((df_mag["n_seroconv_v2p28"] & (df_mag["prior_inf"] == 0.0)).sum())
    n_sero_decay = int(df_decay["n_seroconv_followup"].sum())

    log_summary("2. COHORT ATTRITION AND SEROCONVERSION AUDIT")
    log_summary(f"   - Paired baseline + v2plus28 magnitude cohort: N = {len(df_mag)}")
    log_summary(
        f"     Exposure breakdown: convalescent = {int((df_mag['prior_inf'] == 1.0).sum())}, "
        f"naive = {int((df_mag['prior_inf'] == 0.0).sum())}"
    )
    log_summary(
        f"     v2plus28 log10 Spike IgG median = {df_mag['mag_v2p28'].median():.4f}, "
        f"Q1 <= {q_low:.4f}, Q4 >= {q_high:.4f}"
    )
    log_summary(
        f"   - Extreme-quartile subset: N = {len(df_ext)} "
        f"(Q1 = {int((y_ext == 0).sum())}, Q4 = {int((y_ext == 1).sum())})"
    )
    log_summary(
        f"     Q1 convalescent = {int(df_ext.loc[y_ext == 0, 'prior_inf'].sum())}/{int((y_ext == 0).sum())}, "
        f"Q4 convalescent = {int(df_ext.loc[y_ext == 1, 'prior_inf'].sum())}/{int((y_ext == 1).sum())}"
    )
    log_summary(
        f"   - Paired v2plus28 -> v2plus180 decline cohort: N = {len(df_decay)}, "
        f"median log10 decline = {df_decay['log10_decline'].median():.4f}"
    )
    log_summary(
        f"   - Detected N-seroconversion (>3874 AU/mL and >=2x baseline): "
        f"v2plus28 = {n_sero_v2} ({n_sero_v2_naive} baseline-naive), "
        f"decline cohort any followup = {n_sero_decay}\n"
    )

    df_mag_desc.to_csv(CHECKPOINT_DIR / "magnitude_cohort.csv")
    df_decay_desc.to_csv(CHECKPOINT_DIR / "decay_cohort.csv")
    df_ext_desc.to_csv(CHECKPOINT_DIR / "extreme_phenotypes.csv")

    subset_chars_df = run_subset_characteristics(df_log, df_mag_desc, df_ext_desc, df_decay_desc)
    subset_chars_df.to_csv(CHECKPOINT_DIR / "subset_characteristics.csv", index=False)
    log_summary("2B. ANALYZED SUBSET DEMOGRAPHIC AND BASELINE CHARACTERISTICS")
    log_summary(subset_chars_df.to_string(index=False, float_format=_fmt_float))
    log_summary("")

    score_audit_df = run_score_formulation_audit(df_mag_desc, df_ext_desc)
    score_audit_df.to_csv(CHECKPOINT_DIR / "score_formulation_audit.csv", index=False)
    log_summary("2C. SCORE FORMULATION AND RESIDUAL DENOMINATOR DIAGNOSTICS")
    log_summary(score_audit_df.to_string(index=False, float_format=_fmt_float))
    log_summary("")

    print("[4/8] Running univariate screening and nested CV model ablations...")
    univariate_df = run_univariate_screening(df_ext_desc, y_ext)
    univariate_df.to_csv(CHECKPOINT_DIR / "univariate_screening.csv", index=False)

    ablation_df, ablation_results = run_model_ablations(
        df_ext, y_ext, df_mag, random_state=RANDOM_STATE
    )
    ablation_df.to_csv(CHECKPOINT_DIR / "model_ablations.csv", index=False)

    comp_res = ablation_results["clinical_plus_corrected_composite"]
    ind_res = ablation_results["clinical_plus_corrected_individual"]
    comp_res["feature_summary"].to_csv(CHECKPOINT_DIR / "feature_weights_composite.csv", index=False)
    ind_res["feature_summary"].to_csv(CHECKPOINT_DIR / "feature_weights_individual.csv", index=False)
    joblib.dump(comp_res["fitted_pipeline"], CHECKPOINT_DIR / "corrected_composite_l1_pipeline.joblib")

    log_summary("3. UNIVARIATE SCREENING (EXTREME QUARTILES, N = 146)")
    log_summary(univariate_df.to_string(index=False, float_format=_fmt_float))
    log_summary("")

    log_summary(f"4. NESTED CROSS-VALIDATION MODEL ABLATIONS ({CV_REPEATS}x{CV_FOLDS}-FOLD CV, NADEAU-BENGIO CIs)")
    log_summary(ablation_df.to_string(index=False, float_format=_fmt_float))
    log_summary("")

    log_summary("5A. FEATURE WEIGHTS AND SELECTION STABILITY (clinical_plus_corrected_composite)")
    log_summary(comp_res["feature_summary"].to_string(index=False, float_format=_fmt_float))
    log_summary("")

    log_summary("5B. FEATURE WEIGHTS AND SELECTION STABILITY (clinical_plus_corrected_individual)")
    log_summary(ind_res["feature_summary"].to_string(index=False, float_format=_fmt_float))
    log_summary("")

    print(f"[5/8] Running {N_PERMUTATIONS}-iteration full-pipeline permutation test...")
    perm_pipeline = build_classification_pipeline(
        covariates=("age", "sex_f", "prior_inf", "vaccine_interval_days"),
        hcov_mode="composite",
        residualize=True,
        use_rfecv=False,
        random_state=RANDOM_STATE,
    )
    obs_auc, perm_scores, p_val = run_full_pipeline_permutation_test(
        perm_pipeline,
        df_ext,
        y_ext,
        cv_splits=CV_FOLDS,
        n_permutations=N_PERMUTATIONS,
        random_state=RANDOM_STATE,
    )
    log_summary("6. FULL-PIPELINE PERMUTATION TEST (clinical_plus_corrected_composite)")
    log_summary(f"   - Iterations: {N_PERMUTATIONS}")
    log_summary(f"   - Observed 5-fold CV AUC: {obs_auc:.4f}")
    log_summary(f"   - Null distribution: mean = {perm_scores.mean():.4f}, SD = {perm_scores.std(ddof=1):.4f}")
    log_summary(f"   - Empirical P-value = (1 + k) / (1 + {N_PERMUTATIONS}): {p_val:.4f}\n")

    print("[6/8] Fitting continuous magnitude, longitudinal decline, and paired recall models...")
    mag_ols = run_continuous_magnitude_ols(df_mag_desc)
    decay_ols = run_longitudinal_decline_ols(df_decay_desc)
    recall_df = run_paired_recall_tests(df_log)
    recall_df.to_csv(CHECKPOINT_DIR / "paired_recall_tests.csv", index=False)

    log_summary("7. CONTINUOUS MAGNITUDE OLS MODELS (v2plus28 log10 Spike IgG, HC3)")
    for name, model in mag_ols.items():
        log_summary(
            f"\n   [{name}] N = {int(model.nobs)}, R2 = {model.rsquared:.4f}, "
            f"Adj R2 = {model.rsquared_adj:.4f}, Wald F-test P = {model.f_pvalue:.4e}"
        )
        log_summary(format_ols_table(model))
    log_summary("")

    log_summary("8. LONGITUDINAL ANTIBODY DECLINE OLS MODELS (log10(v2+28) - log10(v2+180), HC3)")
    for name, model in decay_ols.items():
        log_summary(
            f"\n   [{name}] N = {int(model.nobs)}, R2 = {model.rsquared:.4f}, "
            f"Adj R2 = {model.rsquared_adj:.4f}, Wald F-test P = {model.f_pvalue:.4e}"
        )
        log_summary(format_ols_table(model))
    log_summary("")

    log_summary("9. PAIRED ENDEMIC hCoV RECALL TESTS (WILCOXON SIGNED-RANK, HOLM-ADJUSTED)")
    log_summary(recall_df.to_string(index=False, float_format=_fmt_float))
    log_summary("")

    print("[7/8] Running extended cohort and functional serology statistics...")
    extended_outputs = [
        (
            "10. BASELINE EXPOSURE CONFOUNDING (CONVALESCENT VS NAIVE, HOLM-ADJUSTED)",
            "baseline_exposure_confounding.csv",
            run_baseline_exposure_confounding(df_log),
        ),
        (
            "11. FIRST-DOSE (v1plus28) AND FUNCTIONAL ACE2 (v2plus28) OLS MODELS (HC3)",
            "first_dose_and_functional_ols.csv",
            run_first_dose_and_functional_ols(df_log),
        ),
        (
            "12. FULL PAIRED v2plus28 -> v2plus180 DECLINE OLS (NO BASELINE REQUIREMENT, HC3)",
            "full_paired_decline_ols.csv",
            run_full_paired_decline_ols(df_raw, df_log),
        ),
        (
            "13. MULTIVARIABLE-ADJUSTED REGIMEN AND HYBRID IMMUNITY OLS (HC3, FDR-ADJUSTED)",
            "adjusted_regimen_and_hybrid_ols.csv",
            run_adjusted_regimen_and_hybrid_ols(df_log),
        ),
        (
            "14. HYBRID IMMUNITY MARGINAL COMPARISONS ACROSS ASSAYS (FDR-ADJUSTED)",
            "hybrid_functional_comparisons.csv",
            run_hybrid_functional_comparisons(df_log),
        ),
        (
            "15. DOSING INTERVAL MARGINAL COMPARISONS BY STRATUM (LONG VS SHORT, FDR-ADJUSTED)",
            "dosing_interval_comparisons.csv",
            run_dosing_interval_comparisons(df_log),
        ),
        (
            "16. DOSE 3 BOOSTER RESCUE (PAIRED v2plus180 -> v3plus28, HOLM-ADJUSTED)",
            "dose3_booster_rescue.csv",
            run_dose3_booster_rescue(df_log),
        ),
        (
            "17. BINDING VS FUNCTIONAL NEUTRALIZATION CORRELATIONS (SPEARMAN, FDR-ADJUSTED)",
            "binding_neutralization_correlations.csv",
            run_binding_neutralization_correlations(df_log),
        ),
    ]
    for title, filename, table in extended_outputs:
        table.to_csv(CHECKPOINT_DIR / filename, index=False)
        log_summary(title)
        log_summary(table.to_string(index=False, float_format=_fmt_float))
        log_summary("")

    print("[8/8] Generating figures...")
    plot_figure1_n_vs_s_trajectories(df_log, PLOTS_DIR / "figure1_n_vs_s_trajectories")
    plot_figure2_model_ablation_and_weights(ablation_results, PLOTS_DIR / "figure2_model_ablation_and_weights")
    plot_figure3_permutation_test(obs_auc, perm_scores, p_val, PLOTS_DIR / "figure3_permutation_test")
    plot_figure4_hcov_recall(df_log, recall_df, PLOTS_DIR / "figure4_hcov_recall")

    elapsed = time.time() - start_time
    log_summary("=" * 72)
    log_summary(f"Completed in {elapsed:.2f}s.")
    print(f"Pipeline completed in {elapsed:.2f}s.")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()

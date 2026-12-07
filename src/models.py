from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.feature_selection import RFECV
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from .config import CV_FOLDS, CV_REPEATS, ENDEMIC_HCOVS, L1_C_GRID, N_BOOTSTRAP, N_JOBS, RANDOM_STATE
from .feature_engineering import FoldSafeSerologyTransformer, extract_extreme_phenotypes


def build_classification_pipeline(
    covariates: Tuple[str, ...] = ("age", "sex_f", "prior_inf", "vaccine_interval_days"),
    hcov_mode: str = "composite",
    residualize: bool = True,
    use_rfecv: bool = False,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    inner_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    if use_rfecv:
        base_clf = LogisticRegression(
            penalty="l1",
            C=1.0,
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
        estimator = RFECV(estimator=base_clf, step=1, cv=inner_cv, scoring="roc_auc")
    else:
        estimator = LogisticRegressionCV(
            Cs=list(L1_C_GRID),
            cv=inner_cv,
            penalty="l1",
            solver="liblinear",
            scoring="roc_auc",
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )

    return Pipeline(
        [
            (
                "serology",
                FoldSafeSerologyTransformer(
                    covariates=covariates,
                    hcov_mode=hcov_mode,
                    residualize=residualize,
                ),
            ),
            ("pre_scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=5)),
            ("post_scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def nadeau_bengio_ci(
    fold_values: np.ndarray, cv_splits: int = CV_FOLDS
) -> Tuple[float, float, float]:
    arr = np.asarray(fold_values, dtype=float)
    n_runs = len(arr)
    mean_val = float(arr.mean())
    if n_runs < 2:
        return mean_val, mean_val, 1.0
    var_val = float(np.var(arr, ddof=1))
    if var_val <= 0.0:
        return mean_val, mean_val, 1.0
    test_train_ratio = 1.0 / max(cv_splits - 1, 1)
    se_nb = float(np.sqrt((1.0 / n_runs + test_train_ratio) * var_val))
    t_crit = float(stats.t.ppf(0.975, df=n_runs - 1))
    t_stat = mean_val / se_nb
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n_runs - 1))
    return mean_val - t_crit * se_nb, mean_val + t_crit * se_nb, p_val


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> Tuple[float, float]:
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y_true)
    s_arr = np.asarray(y_score)
    n = len(y_arr)
    boot_scores: List[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_arr[idx])) < 2:
            continue
        boot_scores.append(float(roc_auc_score(y_arr[idx], s_arr[idx])))

    low, high = np.percentile(boot_scores, [2.5, 97.5])
    return float(low), float(high)


def _extract_coefficients(fitted_pipeline: Pipeline) -> Tuple[List[str], np.ndarray, np.ndarray]:
    feat_names = list(fitted_pipeline.named_steps["serology"].get_feature_names_out())
    clf = fitted_pipeline.named_steps["clf"]
    if isinstance(clf, RFECV):
        coefs = np.zeros(len(feat_names), dtype=float)
        coefs[clf.support_] = clf.estimator_.coef_.ravel()
        selected = clf.support_.astype(bool)
    else:
        coefs = clf.coef_.ravel().astype(float)
        selected = np.abs(coefs) > 1e-8
    return feat_names, coefs, selected


def _fit_single_fold(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y_arr: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float, List[str], np.ndarray, np.ndarray]:
    model = clone(pipeline)
    model.fit(X.iloc[train_idx], y_arr[train_idx])
    probs = model.predict_proba(X.iloc[test_idx])[:, 1]
    fold_auc = float(roc_auc_score(y_arr[test_idx], probs))
    fold_acc = float(accuracy_score(y_arr[test_idx], (probs >= 0.5).astype(int)))
    f_names, coefs, selected = _extract_coefficients(model)
    return test_idx, probs, fold_auc, fold_acc, f_names, coefs, selected.astype(float)


def evaluate_nested_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: int = CV_FOLDS,
    cv_repeats: int = CV_REPEATS,
    random_state: int = RANDOM_STATE,
) -> Dict:
    splitter = RepeatedStratifiedKFold(
        n_splits=cv_splits, n_repeats=cv_repeats, random_state=random_state
    )
    y_arr = y.to_numpy(dtype=int)
    splits = list(splitter.split(X, y_arr))

    fold_outputs = Parallel(n_jobs=N_JOBS)(
        delayed(_fit_single_fold)(pipeline, X, y_arr, train_idx, test_idx)
        for train_idx, test_idx in splits
    )

    oof_sum = np.zeros(len(y_arr), dtype=float)
    oof_counts = np.zeros(len(y_arr), dtype=int)
    mean_fpr = np.linspace(0.0, 1.0, 1001)
    interp_tprs: List[np.ndarray] = []
    fold_aucs: List[float] = []
    fold_accs: List[float] = []
    coef_records: List[np.ndarray] = []
    sel_records: List[np.ndarray] = []
    feature_names: List[str] = []

    for test_idx, probs, fold_auc, fold_acc, f_names, coefs, selected in fold_outputs:
        oof_sum[test_idx] += probs
        oof_counts[test_idx] += 1
        fold_fpr, fold_tpr, _ = roc_curve(y_arr[test_idx], probs)
        interp_tpr = np.interp(mean_fpr, fold_fpr, fold_tpr)
        interp_tpr[0] = 0.0
        interp_tprs.append(interp_tpr)
        fold_aucs.append(fold_auc)
        fold_accs.append(fold_acc)
        feature_names = f_names
        coef_records.append(coefs)
        sel_records.append(selected)

    oof_mean_probs = oof_sum / np.maximum(oof_counts, 1)
    oof_auc = float(roc_auc_score(y_arr, oof_mean_probs))
    oof_acc = float(accuracy_score(y_arr, (oof_mean_probs >= 0.5).astype(int)))
    oof_ci_low, oof_ci_high = bootstrap_auc_ci(y_arr, oof_mean_probs, random_state=random_state)
    mean_tpr = np.mean(np.vstack(interp_tprs), axis=0)
    mean_tpr[-1] = 1.0

    fold_aucs_arr = np.array(fold_aucs, dtype=float)
    nb_ci_low, nb_ci_high, _ = nadeau_bengio_ci(fold_aucs_arr, cv_splits=cv_splits)
    fold_p2_5, fold_p97_5 = np.percentile(fold_aucs_arr, [2.5, 97.5])

    coef_matrix = np.vstack(coef_records)
    sel_matrix = np.vstack(sel_records)
    mean_coefs = coef_matrix.mean(axis=0)
    sd_coefs = coef_matrix.std(axis=0, ddof=1)
    sel_freq = sel_matrix.mean(axis=0)

    feature_summary = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_coef": mean_coefs,
            "sd_coef": sd_coefs,
            "abs_mean_coef": np.abs(mean_coefs),
            "odds_ratio": np.exp(mean_coefs),
            "selection_freq": sel_freq,
        }
    ).sort_values("abs_mean_coef", ascending=False, ignore_index=True)

    fitted_full = clone(pipeline)
    fitted_full.fit(X, y_arr)

    return {
        "n_samples": int(len(y_arr)),
        "n_pos": int(y_arr.sum()),
        "n_neg": int((1 - y_arr).sum()),
        "fold_aucs": fold_aucs_arr,
        "mean_auc": float(fold_aucs_arr.mean()),
        "std_auc": float(fold_aucs_arr.std(ddof=1)),
        "nb_ci_low": float(nb_ci_low),
        "nb_ci_high": float(nb_ci_high),
        "fold_p2_5": float(fold_p2_5),
        "fold_p97_5": float(fold_p97_5),
        "mean_accuracy": float(np.mean(fold_accs)),
        "oof_auc": oof_auc,
        "oof_boot_ci_low": oof_ci_low,
        "oof_boot_ci_high": oof_ci_high,
        "oof_accuracy": oof_acc,
        "oof_probs": oof_mean_probs,
        "fpr": mean_fpr,
        "tpr": mean_tpr,
        "feature_summary": feature_summary,
        "fitted_pipeline": fitted_full,
    }


def run_full_pipeline_permutation_test(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: int = CV_FOLDS,
    n_permutations: int = 1000,
    random_state: int = RANDOM_STATE,
) -> Tuple[float, np.ndarray, float]:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    score, perm_scores, pvalue = permutation_test_score(
        clone(pipeline),
        X,
        y.to_numpy(dtype=int),
        scoring="roc_auc",
        cv=cv,
        n_permutations=n_permutations,
        n_jobs=N_JOBS,
        random_state=random_state,
    )
    return float(score), np.asarray(perm_scores, dtype=float), float(pvalue)


def run_univariate_screening(df_ext_desc: pd.DataFrame, y_ext: pd.Series) -> pd.DataFrame:
    candidates = [
        "prior_inf",
        "age",
        "sex_f",
        "vaccine_interval_days",
        "cov_2s",
        "cov_2n",
        "cov_1s",
        "mers_s",
        "229e_s",
        "hku1_s",
        "nl63_s",
        "oc43_s",
        "229e_s_corrected",
        "hku1_s_corrected",
        "nl63_s_corrected",
        "oc43_s_corrected",
        "pan_hcov_level_raw",
        "pan_hcov_level_corrected",
        "beta_alpha_score_raw",
        "beta_alpha_score_corrected",
        "hcov_breadth_raw",
        "hcov_breadth_corrected",
    ]
    rows = []
    for col in candidates:
        if col not in df_ext_desc.columns:
            continue
        sub = pd.DataFrame({"x": df_ext_desc[col], "y": y_ext}).dropna()
        auc = float(roc_auc_score(sub["y"], sub["x"]))
        pos = sub.loc[sub["y"] == 1, "x"]
        neg = sub.loc[sub["y"] == 0, "x"]
        _, p_val = stats.mannwhitneyu(pos, neg, alternative="two-sided")
        rows.append(
            {
                "feature": col,
                "n": int(len(sub)),
                "auc": auc,
                "abs_auc": max(auc, 1.0 - auc),
                "direction": "+" if auc >= 0.5 else "-",
                "median_low_q1": float(neg.median()),
                "median_high_q4": float(pos.median()),
                "mwu_p": float(p_val),
            }
        )

    res = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(res["mwu_p"], method="fdr_bh")
    res["fdr_q"] = q_vals
    return res.sort_values("abs_auc", ascending=False, ignore_index=True)


def run_model_ablations(
    df_ext: pd.DataFrame,
    y_ext: pd.Series,
    df_mag: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    clinical_covs = ("age", "sex_f", "prior_inf", "vaccine_interval_days")
    scov2_covs = ("age", "sex_f", "prior_inf", "vaccine_interval_days", "cov_2s", "cov_2n")
    demo_covs = ("age", "sex_f", "prior_inf")
    naive_covs = ("age", "sex_f", "vaccine_interval_days")

    specs = [
        ("clinical_demographics", clinical_covs, "none", False, False),
        ("demographics_only", demo_covs, "none", False, False),
        ("clinical_plus_baseline_scov2", scov2_covs, "none", False, False),
        ("clinical_scov2_plus_corrected_composite", scov2_covs, "composite", True, False),
        ("clinical_plus_raw_individual", clinical_covs, "individual_plus_breadth", False, False),
        ("clinical_plus_corrected_individual", clinical_covs, "individual_plus_breadth", True, False),
        ("clinical_plus_raw_composite", clinical_covs, "composite", False, False),
        ("clinical_plus_corrected_composite", clinical_covs, "composite", True, False),
        ("clinical_plus_corrected_composite_rfecv", clinical_covs, "composite", True, True),
        ("hcov_only_raw_composite", (), "composite", False, False),
        ("hcov_only_corrected_composite", (), "composite", True, False),
    ]

    results: Dict[str, Dict] = {}
    for name, covs, hcov_mode, resid, use_rfecv in specs:
        pipe = build_classification_pipeline(
            covariates=covs,
            hcov_mode=hcov_mode,
            residualize=resid,
            use_rfecv=use_rfecv,
            random_state=random_state,
        )
        results[name] = evaluate_nested_cv(pipe, df_ext, y_ext, random_state=random_state)

    df_no_sero_mag = df_mag[~df_mag["n_seroconv_v2p28"]].copy()
    df_no_sero_ext, y_no_sero_ext, _, _ = extract_extreme_phenotypes(df_no_sero_mag, quantile=0.25)
    results["corrected_composite_no_seroconv"] = evaluate_nested_cv(
        build_classification_pipeline(
            covariates=clinical_covs,
            hcov_mode="composite",
            residualize=True,
            use_rfecv=False,
            random_state=random_state,
        ),
        df_no_sero_ext,
        y_no_sero_ext,
        random_state=random_state,
    )

    df_naive_mag = df_mag[df_mag["prior_inf"] == 0.0].copy()
    df_naive_ext, y_naive_ext, _, _ = extract_extreme_phenotypes(df_naive_mag, quantile=0.25)
    for name, hcov_mode, resid in (
        ("naive_clinical", "none", False),
        ("naive_raw_composite", "composite", False),
        ("naive_corrected_composite", "composite", True),
    ):
        pipe = build_classification_pipeline(
            covariates=naive_covs,
            hcov_mode=hcov_mode,
            residualize=resid,
            use_rfecv=False,
            random_state=random_state,
        )
        results[name] = evaluate_nested_cv(pipe, df_naive_ext, y_naive_ext, random_state=random_state)

    baseline_folds = results["clinical_demographics"]["fold_aucs"]
    rows = []
    for name, res in results.items():
        same_cohort = res["n_samples"] == results["clinical_demographics"]["n_samples"]
        if same_cohort:
            diff = res["fold_aucs"] - baseline_folds
            delta_mean = float(diff.mean())
            delta_low, delta_high, delta_p = nadeau_bengio_ci(diff, cv_splits=CV_FOLDS)
        else:
            delta_mean = np.nan
            delta_low = np.nan
            delta_high = np.nan
            delta_p = np.nan

        rows.append(
            {
                "model": name,
                "n_samples": res["n_samples"],
                "n_pos": res["n_pos"],
                "n_neg": res["n_neg"],
                "nested_cv_auc_mean": res["mean_auc"],
                "nested_cv_auc_sd": res["std_auc"],
                "nb_ci_low": res["nb_ci_low"],
                "nb_ci_high": res["nb_ci_high"],
                "fold_p2_5": res["fold_p2_5"],
                "fold_p97_5": res["fold_p97_5"],
                "oof_auc": res["oof_auc"],
                "oof_boot_ci_low": res["oof_boot_ci_low"],
                "oof_boot_ci_high": res["oof_boot_ci_high"],
                "mean_accuracy": res["mean_accuracy"],
                "delta_auc_vs_clinical": delta_mean,
                "delta_nb_ci_low": delta_low,
                "delta_nb_ci_high": delta_high,
                "delta_nb_p": delta_p,
            }
        )

    return pd.DataFrame(rows), results


def _fit_ols(df: pd.DataFrame, target: str, features: List[str]):
    sub = df.dropna(subset=[target] + features).copy()
    X = sm.add_constant(sub[features])
    return sm.OLS(sub[target], X).fit(cov_type="HC3")


def run_continuous_magnitude_ols(
    df_mag_desc: pd.DataFrame,
) -> Dict[str, sm.regression.linear_model.RegressionResultsWrapper]:
    base_covs = ["age", "sex_f", "prior_inf", "vaccine_interval_days"]
    raw_hcovs = list(ENDEMIC_HCOVS)
    corr_hcovs = [f"{h}_corrected" for h in ENDEMIC_HCOVS]
    comp_cols = ["pan_hcov_level_corrected", "beta_alpha_score_corrected", "hcov_breadth_corrected"]

    naive_df = df_mag_desc[df_mag_desc["prior_inf"] == 0.0]
    conv_df = df_mag_desc[df_mag_desc["prior_inf"] == 1.0]
    strat_covs = ["age", "sex_f", "vaccine_interval_days"]

    return {
        "raw_individual": _fit_ols(df_mag_desc, "mag_v2p28", base_covs + raw_hcovs),
        "corrected_individual": _fit_ols(df_mag_desc, "mag_v2p28", base_covs + corr_hcovs),
        "corrected_composite": _fit_ols(df_mag_desc, "mag_v2p28", base_covs + comp_cols),
        "baseline_scov2_plus_corrected_composite": _fit_ols(
            df_mag_desc, "mag_v2p28", base_covs + ["cov_2s", "cov_2n"] + comp_cols
        ),
        "naive_raw_individual": _fit_ols(naive_df, "mag_v2p28", strat_covs + raw_hcovs),
        "convalescent_raw_individual": _fit_ols(conv_df, "mag_v2p28", strat_covs + raw_hcovs),
    }


def run_longitudinal_decline_ols(
    df_decay_desc: pd.DataFrame,
) -> Dict[str, sm.regression.linear_model.RegressionResultsWrapper]:
    base_covs = ["prior_inf", "age", "sex_f", "vaccine_interval_days"]
    raw_hcovs = list(ENDEMIC_HCOVS)
    corr_hcovs = [f"{h}_corrected" for h in ENDEMIC_HCOVS]
    comp_cols = ["pan_hcov_level_corrected", "beta_alpha_score_corrected", "hcov_breadth_corrected"]
    no_sero = df_decay_desc[~df_decay_desc["n_seroconv_followup"]]

    return {
        "hybrid_clinical": _fit_ols(df_decay_desc, "log10_decline", base_covs),
        "hybrid_no_seroconv": _fit_ols(no_sero, "log10_decline", base_covs),
        "hcov_raw_individual": _fit_ols(df_decay_desc, "log10_decline", base_covs + raw_hcovs),
        "hcov_corrected_individual": _fit_ols(df_decay_desc, "log10_decline", base_covs + corr_hcovs),
        "hcov_corrected_composite": _fit_ols(df_decay_desc, "log10_decline", base_covs + comp_cols),
    }


def run_paired_recall_tests(df_log: pd.DataFrame) -> pd.DataFrame:
    base_df = df_log[df_log["visit_reason"] == "baseline"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2_df = df_log[df_log["visit_reason"] == "v2plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v3_df = df_log[df_log["visit_reason"] == "v3plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")

    strata = [
        ("all", base_df.index),
        ("naive", base_df.index[base_df["exposure"] == "naive"]),
        ("convalescent", base_df.index[base_df["exposure"] == "convalescent"]),
    ]

    frames = []
    for stratum_name, ids in strata:
        rows = []
        for visit_name, comp_df in (("v2plus28", v2_df), ("v3plus28", v3_df)):
            for hcov in ENDEMIC_HCOVS:
                paired = pd.DataFrame(
                    {"baseline": base_df.loc[ids, hcov], "followup": comp_df[hcov].reindex(ids)}
                ).dropna()
                diff = paired["followup"] - paired["baseline"]
                _, p_val = stats.wilcoxon(paired["baseline"], paired["followup"])
                med_diff = float(diff.median())
                rows.append(
                    {
                        "stratum": stratum_name,
                        "comparison": f"baseline_vs_{visit_name}",
                        "antigen": hcov,
                        "n_paired": int(len(paired)),
                        "median_baseline": float(paired["baseline"].median()),
                        "median_followup": float(paired["followup"].median()),
                        "median_log10_diff": med_diff,
                        "median_fold_change": float(10.0**med_diff),
                        "wilcoxon_p": float(p_val),
                    }
                )
        frame = pd.DataFrame(rows)
        _, p_adj, _, _ = multipletests(frame["wilcoxon_p"], method="holm")
        frame["holm_p"] = p_adj
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)

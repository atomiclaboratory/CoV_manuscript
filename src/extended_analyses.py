from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .config import (
    BACKGROUND_HCOVS,
    ENDEMIC_HCOVS,
    N_SEROCONV_FOLD,
    N_SEROCONV_THRESHOLD,
    VISIT_ORDER,
)


def run_subset_characteristics(
    df_log: pd.DataFrame,
    df_mag_desc: pd.DataFrame,
    df_ext_desc: pd.DataFrame,
    df_decay_desc: pd.DataFrame,
) -> pd.DataFrame:
    rank_map = {visit: idx for idx, visit in enumerate(VISIT_ORDER)}
    valid_visits = df_log[df_log["visit_reason"].notna()].copy()
    valid_visits["_rank"] = valid_visits["visit_reason"].map(rank_map).fillna(999).astype(int)
    earliest = (
        valid_visits.sort_values(["pubid", "_rank"], kind="mergesort")
        .drop_duplicates(subset=["pubid"])
        .set_index("pubid")
    )
    base_df = (
        df_log[df_log["visit_reason"] == "baseline"]
        .drop_duplicates(subset=["pubid"])
        .set_index("pubid")
    )

    subsets = [
        ("all_with_visit", earliest.index),
        ("all_baseline", base_df.index),
        ("paired_magnitude", df_mag_desc.index),
        ("extreme_q1_low", df_ext_desc.index[df_ext_desc["target_class"] == 0]),
        ("extreme_q4_high", df_ext_desc.index[df_ext_desc["target_class"] == 1]),
        ("paired_decline", df_decay_desc.index),
    ]

    rows: List[Dict] = []
    for name, ids in subsets:
        meta = earliest.loc[ids]
        age_s = meta["age"].dropna()
        sex_s = meta["sex"].dropna()
        exp_s = meta["exposure"].dropna()
        reg_s = meta["vaccine_interval_regimen"].dropna()
        intv_s = meta["vaccine_interval_days"].dropna()
        b_cov2s = base_df["cov_2s"].reindex(ids).dropna()
        b_cov2n = base_df["cov_2n"].reindex(ids).dropna()

        rows.append(
            {
                "subset": name,
                "n_participants": int(len(ids)),
                "age_median": float(age_s.median()),
                "age_iqr_low": float(age_s.quantile(0.25)),
                "age_iqr_high": float(age_s.quantile(0.75)),
                "female_n": int((sex_s == "f").sum()),
                "female_pct": float((sex_s == "f").mean() * 100.0),
                "convalescent_n": int((exp_s == "convalescent").sum()),
                "convalescent_pct": float((exp_s == "convalescent").mean() * 100.0),
                "long_regimen_n": int((reg_s == "long").sum()),
                "long_regimen_pct": float((reg_s == "long").mean() * 100.0),
                "interval_days_median": float(intv_s.median()),
                "interval_days_iqr_low": float(intv_s.quantile(0.25)),
                "interval_days_iqr_high": float(intv_s.quantile(0.75)),
                "n_baseline_serology": int(len(b_cov2s)),
                "baseline_cov2s_median": float(b_cov2s.median()),
                "baseline_cov2n_median": float(b_cov2n.median()),
            }
        )

    return pd.DataFrame(rows)


def run_score_formulation_audit(
    df_mag_desc: pd.DataFrame, df_ext_desc: pd.DataFrame
) -> pd.DataFrame:
    bg_cols = list(BACKGROUND_HCOVS)
    pooled_resid: Dict[str, pd.Series] = {}
    for hcov in ENDEMIC_HCOVS:
        sub = df_mag_desc[[hcov] + bg_cols].dropna()
        X = sm.add_constant(sub[bg_cols])
        fit = sm.OLS(sub[hcov], X).fit()
        pred = (
            fit.params["const"]
            + fit.params["mers_s"] * df_mag_desc["mers_s"]
            + fit.params["cov_1s"] * df_mag_desc["cov_1s"]
        )
        pooled_resid[hcov] = df_mag_desc[hcov] - pred

    denom_pooled_all = pooled_resid["229e_s"] + pooled_resid["nl63_s"] + 1e-5
    quot_pooled_all = (pooled_resid["oc43_s"] + pooled_resid["hku1_s"]) / denom_pooled_all

    denom_naive_all = df_mag_desc["229e_s_corrected"] + df_mag_desc["nl63_s_corrected"] + 1e-5
    quot_naive_all = (
        df_mag_desc["oc43_s_corrected"] + df_mag_desc["hku1_s_corrected"]
    ) / denom_naive_all

    unit_denom_all = pd.Series(1.0, index=df_mag_desc.index)

    cohorts = [
        ("paired_magnitude", df_mag_desc.index),
        ("extreme_quartiles", df_ext_desc.index),
    ]
    formulations = [
        ("quotient_pooled_resid", quot_pooled_all, denom_pooled_all, True),
        ("quotient_naive_resid", quot_naive_all, denom_naive_all, True),
        (
            "standardized_diff_naive_resid",
            df_mag_desc["beta_alpha_score_corrected"],
            unit_denom_all,
            False,
        ),
        (
            "standardized_diff_raw",
            df_mag_desc["beta_alpha_score_raw"],
            unit_denom_all,
            False,
        ),
    ]

    rows: List[Dict] = []
    for cohort_name, idx in cohorts:
        ref_diff = df_mag_desc.loc[idx, "beta_alpha_score_corrected"]
        for form_name, score_s, denom_s, is_quotient in formulations:
            valid = pd.DataFrame(
                {
                    "score": score_s.reindex(idx),
                    "denom": denom_s.reindex(idx),
                    "ref": ref_diff,
                }
            ).dropna()
            sc = valid["score"]
            dn = valid["denom"]
            z_sc = (sc - sc.mean()) / sc.std(ddof=1)
            rho, _ = stats.spearmanr(sc, valid["ref"])

            ols_df = pd.DataFrame(
                {
                    "y": df_mag_desc.loc[idx, "mag_v2p28"],
                    "score": score_s.reindex(idx),
                    "prior_inf": df_mag_desc.loc[idx, "prior_inf"],
                    "age": df_mag_desc.loc[idx, "age"],
                    "sex_f": df_mag_desc.loc[idx, "sex_f"],
                    "interval": df_mag_desc.loc[idx, "vaccine_interval_days"],
                }
            ).dropna()
            ols_fit = sm.OLS(
                ols_df["y"],
                sm.add_constant(ols_df[["score", "prior_inf", "age", "sex_f", "interval"]]),
            ).fit()
            cooks_d = ols_fit.get_influence().cooks_distance[0]

            rows.append(
                {
                    "cohort": cohort_name,
                    "formulation": form_name,
                    "n": int(len(sc)),
                    "denom_min": float(dn.min()),
                    "denom_median": float(dn.median()),
                    "denom_max": float(dn.max()),
                    "denom_neg_n": int((dn < 0.0).sum()) if is_quotient else 0,
                    "denom_neg_pct": float((dn < 0.0).mean() * 100.0) if is_quotient else 0.0,
                    "denom_abs_lt_0_1_n": int((dn.abs() < 0.1).sum()) if is_quotient else 0,
                    "score_min": float(sc.min()),
                    "score_p5": float(sc.quantile(0.05)),
                    "score_median": float(sc.median()),
                    "score_p95": float(sc.quantile(0.95)),
                    "score_max": float(sc.max()),
                    "kurtosis_fisher": float(stats.kurtosis(sc)),
                    "n_abs_z_gt_3": int((z_sc.abs() > 3.0).sum()),
                    "max_cooks_d": float(cooks_d.max()),
                    "n_cooks_d_gt_4_over_n": int((cooks_d > 4.0 / len(ols_df)).sum()),
                    "spearman_vs_std_diff": float(rho),
                }
            )

    return pd.DataFrame(rows)


def _ols_to_rows(model_name: str, model) -> List[Dict]:
    ci = model.conf_int()
    rows = []
    for term in model.params.index:
        rows.append(
            {
                "model": model_name,
                "n": int(model.nobs),
                "r2": float(model.rsquared),
                "adj_r2": float(model.rsquared_adj),
                "f_pvalue": float(model.f_pvalue),
                "term": term,
                "coef": float(model.params[term]),
                "se_hc3": float(model.bse[term]),
                "ci_low": float(ci.loc[term, 0]),
                "ci_high": float(ci.loc[term, 1]),
                "p_value": float(model.pvalues[term]),
            }
        )
    return rows


def run_baseline_exposure_confounding(df_log: pd.DataFrame) -> pd.DataFrame:
    base = df_log[df_log["visit_reason"] == "baseline"].drop_duplicates(subset=["pubid"])
    antigens = ("oc43_s", "hku1_s", "229e_s", "nl63_s", "cov_1s", "mers_s", "cov_2s", "cov_2n")
    rows = []

    for antigen in antigens:
        naive = base.loc[base["exposure"] == "naive", antigen].dropna()
        conv = base.loc[base["exposure"] == "convalescent", antigen].dropna()
        _, p_val = stats.mannwhitneyu(conv, naive, alternative="two-sided")
        diff = float(conv.median() - naive.median())
        rows.append(
            {
                "antigen": antigen,
                "n_naive": int(len(naive)),
                "n_convalescent": int(len(conv)),
                "median_naive": float(naive.median()),
                "median_convalescent": float(conv.median()),
                "median_log10_diff": diff,
                "fold_change": float(10.0**diff),
                "mwu_p": float(p_val),
            }
        )

    res = pd.DataFrame(rows)
    _, p_adj, _, _ = multipletests(res["mwu_p"], method="holm")
    res["holm_p"] = p_adj
    return res


def run_first_dose_and_functional_ols(df_log: pd.DataFrame) -> pd.DataFrame:
    base = df_log[df_log["visit_reason"] == "baseline"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v1 = df_log[df_log["visit_reason"] == "v1plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2 = df_log[df_log["visit_reason"] == "v2plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")

    common_cols = ["age", "sex", "exposure", "vaccine_interval_days"] + list(ENDEMIC_HCOVS)
    wide = base[common_cols].copy()
    wide["sex_f"] = np.where(wide["sex"].isna(), np.nan, (wide["sex"] == "f").astype(float))
    wide["prior_inf"] = np.where(
        wide["exposure"].isna(), np.nan, (wide["exposure"] == "convalescent").astype(float)
    )
    wide["v1_cov_2s"] = v1["cov_2s"]
    wide["v2_ace2_spike_b"] = v2["ace2_spike_b"]

    hcovs = list(ENDEMIC_HCOVS)
    specs = [
        ("v1_cov2s_all", wide, "v1_cov_2s", ["prior_inf", "age", "sex_f"] + hcovs),
        ("v1_cov2s_naive", wide[wide["prior_inf"] == 0.0], "v1_cov_2s", ["age", "sex_f"] + hcovs),
        ("v1_cov2s_convalescent", wide[wide["prior_inf"] == 1.0], "v1_cov_2s", ["age", "sex_f"] + hcovs),
        (
            "v2_ace2_spike_b_all",
            wide,
            "v2_ace2_spike_b",
            ["prior_inf", "age", "sex_f", "vaccine_interval_days"] + hcovs,
        ),
    ]

    all_rows: List[Dict] = []
    for name, frame, target, predictors in specs:
        sub = frame.dropna(subset=[target] + predictors)
        X = sm.add_constant(sub[predictors])
        model = sm.OLS(sub[target], X).fit(cov_type="HC3")
        all_rows.extend(_ols_to_rows(name, model))

    return pd.DataFrame(all_rows)


def run_full_paired_decline_ols(df_raw: pd.DataFrame, df_log: pd.DataFrame) -> pd.DataFrame:
    v2_28_log = df_log[df_log["visit_reason"] == "v2plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2_180_log = df_log[df_log["visit_reason"] == "v2plus180"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2_28_raw = df_raw[df_raw["visit_reason"] == "v2plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2_180_raw = df_raw[df_raw["visit_reason"] == "v2plus180"].drop_duplicates(subset=["pubid"]).set_index("pubid")

    paired = pd.DataFrame(
        {
            "s_v2p28": v2_28_log["cov_2s"],
            "s_v2p180": v2_180_log["cov_2s"],
            "n_v2p28_raw": v2_28_raw["cov_2n"],
            "n_v2p180_raw": v2_180_raw["cov_2n"],
            "age": v2_28_log["age"],
            "sex": v2_28_log["sex"],
            "exposure": v2_28_log["exposure"],
            "vaccine_interval_days": v2_28_log["vaccine_interval_days"],
        }
    ).dropna(subset=["s_v2p28", "s_v2p180"])

    paired["log10_decline"] = paired["s_v2p28"] - paired["s_v2p180"]
    paired["sex_f"] = np.where(paired["sex"].isna(), np.nan, (paired["sex"] == "f").astype(float))
    paired["prior_inf"] = np.where(
        paired["exposure"].isna(), np.nan, (paired["exposure"] == "convalescent").astype(float)
    )
    paired["n_rise_d28_to_d180"] = (
        (paired["n_v2p180_raw"] > N_SEROCONV_THRESHOLD)
        & (paired["n_v2p180_raw"] >= N_SEROCONV_FOLD * paired["n_v2p28_raw"])
    ).fillna(False)

    predictors = ["prior_inf", "age", "sex_f", "vaccine_interval_days"]
    all_rows: List[Dict] = []
    for name, sub_frame in (
        ("full_paired_all", paired),
        ("full_paired_no_n_rise", paired[~paired["n_rise_d28_to_d180"]]),
    ):
        sub = sub_frame.dropna(subset=["log10_decline"] + predictors)
        X = sm.add_constant(sub[predictors])
        model = sm.OLS(sub["log10_decline"], X).fit(cov_type="HC3")
        all_rows.extend(_ols_to_rows(name, model))

    return pd.DataFrame(all_rows)


def run_adjusted_regimen_and_hybrid_ols(df_log: pd.DataFrame) -> pd.DataFrame:
    visit_assays = {
        "v2plus28": (
            "cov_2s",
            "cov2_rbd",
            "ace2_spike_b",
            "ace2_spike_alpha",
            "ace2_spike_beta",
            "ace2_spike_gamma",
            "mna_b",
            "mna_delta",
        ),
        "v2plus180": ("cov_2s", "cov2_rbd", "mna_b", "mna_delta", "mna_omicron_ba1"),
        "v3plus28": ("cov_2s", "cov2_rbd", "mna_b", "mna_delta", "mna_omicron_ba1"),
    }

    rows: List[Dict] = []
    for visit, assays in visit_assays.items():
        sub_v = df_log[df_log["visit_reason"] == visit].drop_duplicates(subset=["pubid"]).copy()
        sub_v["prior_inf"] = np.where(
            sub_v["exposure"].isna(), np.nan, (sub_v["exposure"] == "convalescent").astype(float)
        )
        sub_v["sex_f"] = np.where(
            sub_v["sex"].isna(), np.nan, (sub_v["sex"] == "f").astype(float)
        )
        sub_v["long_regimen"] = np.where(
            sub_v["vaccine_interval_regimen"].isna(),
            np.nan,
            (sub_v["vaccine_interval_regimen"] == "long").astype(float),
        )

        for assay in assays:
            if assay not in sub_v.columns:
                continue
            cols = ["long_regimen", "prior_inf", "age", "sex_f"]
            sub = sub_v.dropna(subset=[assay] + cols)
            if len(sub) < 25:
                continue

            binary_cols = {"long_regimen", "prior_inf", "sex_f"}
            active_cols = [
                c
                for c in cols
                if sub[c].nunique() > 1
                and (sub[c].value_counts().min() >= 5 if c in binary_cols else True)
            ]
            if "long_regimen" not in active_cols:
                continue

            X = sm.add_constant(sub[active_cols])
            model = sm.OLS(sub[assay], X).fit(cov_type="HC3")
            ci = model.conf_int()

            for focus_term in ("long_regimen", "prior_inf"):
                if focus_term not in model.params.index:
                    continue
                coef_val = float(model.params[focus_term])
                rows.append(
                    {
                        "visit": visit,
                        "assay": assay,
                        "n": int(model.nobs),
                        "r2": float(model.rsquared),
                        "term": focus_term,
                        "coef_log10": coef_val,
                        "fold_change": float(10.0**coef_val),
                        "se_hc3": float(model.bse[focus_term]),
                        "ci_low": float(ci.loc[focus_term, 0]),
                        "ci_high": float(ci.loc[focus_term, 1]),
                        "p_value": float(model.pvalues[focus_term]),
                    }
                )

    res = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(res["p_value"], method="fdr_bh")
    res["fdr_q"] = q_vals
    return res


def run_hybrid_functional_comparisons(df_log: pd.DataFrame) -> pd.DataFrame:
    visits = ("v2plus28", "v2plus180", "v3plus28")
    assays = (
        "cov_2s",
        "cov2_rbd",
        "ace2_spike_b",
        "ace2_spike_alpha",
        "ace2_spike_beta",
        "ace2_spike_gamma",
        "ace2_rbd_b",
        "ace2_rbd_alpha",
        "ace2_rbd_beta",
        "ace2_rbd_gamma",
        "mna_b",
        "mna_delta",
        "mna_beta",
        "mna_gamma",
        "mna_omicron_ba1",
        "mna_omicron_ba2",
        "mna_omicron_ba5",
    )

    rows = []
    for visit in visits:
        sub = df_log[df_log["visit_reason"] == visit].drop_duplicates(subset=["pubid"])
        for assay in assays:
            if visit == "v3plus28" and assay.startswith("ace2_"):
                continue
            if assay not in sub.columns:
                continue
            naive = sub.loc[sub["exposure"] == "naive", assay].dropna()
            conv = sub.loc[sub["exposure"] == "convalescent", assay].dropna()
            if len(naive) < 10 or len(conv) < 10:
                continue
            _, p_val = stats.mannwhitneyu(conv, naive, alternative="two-sided")
            diff = float(conv.median() - naive.median())
            rows.append(
                {
                    "visit": visit,
                    "assay": assay,
                    "n_naive": int(len(naive)),
                    "n_convalescent": int(len(conv)),
                    "median_naive": float(naive.median()),
                    "median_convalescent": float(conv.median()),
                    "median_log10_diff": diff,
                    "fold_change": float(10.0**diff),
                    "mwu_p": float(p_val),
                }
            )

    res = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(res["mwu_p"], method="fdr_bh")
    res["fdr_q"] = q_vals
    return res


def run_dosing_interval_comparisons(df_log: pd.DataFrame) -> pd.DataFrame:
    visit_assays = {
        "v2plus28": (
            "cov_2s",
            "cov2_rbd",
            "ace2_spike_b",
            "ace2_spike_alpha",
            "ace2_spike_beta",
            "ace2_spike_gamma",
            "mna_b",
            "mna_delta",
        ),
        "v2plus180": ("cov_2s", "cov2_rbd", "mna_b", "mna_delta", "mna_omicron_ba1"),
        "v3plus28": ("cov_2s", "cov2_rbd", "mna_b", "mna_delta", "mna_omicron_ba1"),
    }

    frames = []
    for stratum in ("naive", "all"):
        rows = []
        for visit, assays in visit_assays.items():
            sub = df_log[df_log["visit_reason"] == visit].drop_duplicates(subset=["pubid"])
            if stratum == "naive":
                sub = sub[sub["exposure"] == "naive"]
            for assay in assays:
                if assay not in sub.columns:
                    continue
                short = sub.loc[sub["vaccine_interval_regimen"] == "short", assay].dropna()
                long_v = sub.loc[sub["vaccine_interval_regimen"] == "long", assay].dropna()
                if len(short) < 10 or len(long_v) < 10:
                    continue
                _, p_val = stats.mannwhitneyu(long_v, short, alternative="two-sided")
                diff = float(long_v.median() - short.median())
                rows.append(
                    {
                        "stratum": stratum,
                        "visit": visit,
                        "assay": assay,
                        "n_short": int(len(short)),
                        "n_long": int(len(long_v)),
                        "median_short": float(short.median()),
                        "median_long": float(long_v.median()),
                        "median_log10_diff": diff,
                        "fold_change": float(10.0**diff),
                        "mwu_p": float(p_val),
                    }
                )
        frame = pd.DataFrame(rows)
        _, q_vals, _, _ = multipletests(frame["mwu_p"], method="fdr_bh")
        frame["fdr_q"] = q_vals
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def run_dose3_booster_rescue(df_log: pd.DataFrame) -> pd.DataFrame:
    v2_180 = df_log[df_log["visit_reason"] == "v2plus180"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v3_28 = df_log[df_log["visit_reason"] == "v3plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    assays = (
        "cov_2s",
        "cov2_rbd",
        "oc43_s",
        "hku1_s",
        "229e_s",
        "nl63_s",
        "mna_b",
        "mna_delta",
        "mna_omicron_ba1",
    )

    rows = []
    for assay in assays:
        paired = pd.DataFrame({"v2plus180": v2_180[assay], "v3plus28": v3_28[assay]}).dropna()
        if len(paired) < 10:
            continue
        diff = paired["v3plus28"] - paired["v2plus180"]
        _, p_val = stats.wilcoxon(paired["v2plus180"], paired["v3plus28"])
        med_diff = float(diff.median())
        rows.append(
            {
                "assay": assay,
                "n_paired": int(len(paired)),
                "median_v2plus180": float(paired["v2plus180"].median()),
                "median_v3plus28": float(paired["v3plus28"].median()),
                "median_log10_diff": med_diff,
                "median_fold_change": float(10.0**med_diff),
                "wilcoxon_p": float(p_val),
            }
        )

    res = pd.DataFrame(rows)
    _, p_adj, _, _ = multipletests(res["wilcoxon_p"], method="holm")
    res["holm_p"] = p_adj
    return res


def run_binding_neutralization_correlations(df_log: pd.DataFrame) -> pd.DataFrame:
    visit_pairs = {
        "v2plus28": (
            ("cov_2s", "mna_b"),
            ("cov_2s", "mna_delta"),
            ("cov2_rbd", "mna_b"),
            ("cov2_rbd", "mna_delta"),
            ("cov_2s", "ace2_spike_b"),
            ("cov2_rbd", "ace2_rbd_b"),
        ),
        "v3plus28": (
            ("cov_2s", "mna_b"),
            ("cov_2s", "mna_delta"),
            ("cov_2s", "mna_omicron_ba1"),
            ("cov2_rbd", "mna_b"),
            ("cov2_rbd", "mna_delta"),
            ("cov2_rbd", "mna_omicron_ba1"),
        ),
    }

    rows = []
    for visit, pairs in visit_pairs.items():
        sub = df_log[df_log["visit_reason"] == visit].drop_duplicates(subset=["pubid"])
        for x_col, y_col in pairs:
            if x_col not in sub.columns or y_col not in sub.columns:
                continue
            pair_df = sub[[x_col, y_col]].dropna()
            if len(pair_df) < 15:
                continue
            rho, p_val = stats.spearmanr(pair_df[x_col], pair_df[y_col])
            rows.append(
                {
                    "visit": visit,
                    "x_assay": x_col,
                    "y_assay": y_col,
                    "n": int(len(pair_df)),
                    "spearman_rho": float(rho),
                    "p_value": float(p_val),
                }
            )

    res = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(res["p_value"], method="fdr_bh")
    res["fdr_q"] = q_vals
    return res

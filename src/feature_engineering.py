from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import (
    ALPHA_HCOVS,
    BACKGROUND_HCOVS,
    BETA_HCOVS,
    ENDEMIC_HCOVS,
    N_SEROCONV_FOLD,
    N_SEROCONV_THRESHOLD,
)


def build_longitudinal_matrix(
    df_raw: pd.DataFrame, df_log: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base_log = df_log[df_log["visit_reason"] == "baseline"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2p28_log = df_log[df_log["visit_reason"] == "v2plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2p180_log = df_log[df_log["visit_reason"] == "v2plus180"].drop_duplicates(subset=["pubid"]).set_index("pubid")

    base_raw = df_raw[df_raw["visit_reason"] == "baseline"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2p28_raw = df_raw[df_raw["visit_reason"] == "v2plus28"].drop_duplicates(subset=["pubid"]).set_index("pubid")
    v2p180_raw = df_raw[df_raw["visit_reason"] == "v2plus180"].drop_duplicates(subset=["pubid"]).set_index("pubid")

    keep_cols = [
        "age",
        "sex",
        "exposure",
        "vaccine_interval_days",
        "229e_s",
        "hku1_s",
        "nl63_s",
        "oc43_s",
        "mers_s",
        "cov_1s",
        "cov_2s",
        "cov_2n",
    ]
    df_wide = base_log[[c for c in keep_cols if c in base_log.columns]].copy()

    df_wide["sex_f"] = np.where(df_wide["sex"].isna(), np.nan, (df_wide["sex"] == "f").astype(float))
    df_wide["prior_inf"] = np.where(
        df_wide["exposure"].isna(), np.nan, (df_wide["exposure"] == "convalescent").astype(float)
    )

    df_wide["mag_v2p28"] = v2p28_log["cov_2s"]
    df_wide["mag_v2p180"] = v2p180_log["cov_2s"]
    df_wide["log10_decline"] = df_wide["mag_v2p28"] - df_wide["mag_v2p180"]

    n_base = base_raw["cov_2n"]
    n_v2p28 = v2p28_raw["cov_2n"].reindex(df_wide.index)
    n_v2p180 = v2p180_raw["cov_2n"].reindex(df_wide.index)

    df_wide["n_seroconv_v2p28"] = (
        (n_v2p28 > N_SEROCONV_THRESHOLD) & (n_v2p28 >= N_SEROCONV_FOLD * n_base)
    ).fillna(False)
    df_wide["n_seroconv_v2p180"] = (
        (n_v2p180 > N_SEROCONV_THRESHOLD) & (n_v2p180 >= N_SEROCONV_FOLD * n_base)
    ).fillna(False)
    df_wide["n_seroconv_followup"] = df_wide["n_seroconv_v2p28"] | df_wide["n_seroconv_v2p180"]

    df_magnitude = df_wide.dropna(subset=["mag_v2p28"]).copy()
    df_decay = df_wide.dropna(subset=["log10_decline"]).copy()
    return df_magnitude, df_decay


def extract_extreme_phenotypes(
    df_mag: pd.DataFrame, quantile: float = 0.25
) -> Tuple[pd.DataFrame, pd.Series, float, float]:
    q_low = float(df_mag["mag_v2p28"].quantile(quantile))
    q_high = float(df_mag["mag_v2p28"].quantile(1.0 - quantile))
    df_extreme = df_mag[(df_mag["mag_v2p28"] <= q_low) | (df_mag["mag_v2p28"] >= q_high)].copy()
    df_extreme["target_class"] = (df_extreme["mag_v2p28"] >= q_high).astype(int)
    return df_extreme, df_extreme["target_class"], q_low, q_high


def _fit_naive_reference_ols(frame: pd.DataFrame, hcov: str) -> np.ndarray:
    bg_cols = list(BACKGROUND_HCOVS)
    if "prior_inf" in frame.columns:
        naive_sub = frame.loc[frame["prior_inf"] == 0.0, [hcov] + bg_cols].dropna()
    else:
        naive_sub = pd.DataFrame()
    ref = naive_sub if len(naive_sub) >= 15 else frame[[hcov] + bg_cols].dropna()
    design = np.column_stack([np.ones(len(ref)), ref[bg_cols].to_numpy(dtype=float)])
    coef, *_ = np.linalg.lstsq(design, ref[hcov].to_numpy(dtype=float), rcond=None)
    return coef


def _apply_ols_residual(frame: pd.DataFrame, hcov: str, coef: np.ndarray) -> np.ndarray:
    y_vals = frame[hcov].to_numpy(dtype=float)
    bg_vals = frame[list(BACKGROUND_HCOVS)].to_numpy(dtype=float)
    out = y_vals - (coef[0] + bg_vals @ coef[1:])
    invalid = np.isnan(y_vals) | np.isnan(bg_vals).any(axis=1)
    out[invalid] = np.nan
    return out


def add_descriptive_baseline_features(df_cohort: pd.DataFrame) -> pd.DataFrame:
    df_out = df_cohort.copy()

    for hcov in ENDEMIC_HCOVS:
        coef = _fit_naive_reference_ols(df_out, hcov)
        df_out[f"{hcov}_corrected"] = _apply_ols_residual(df_out, hcov, coef)

    for suffix, cols in (
        ("raw", list(ENDEMIC_HCOVS)),
        ("corrected", [f"{h}_corrected" for h in ENDEMIC_HCOVS]),
    ):
        z_cols = {}
        for hcov, col in zip(ENDEMIC_HCOVS, cols):
            std = df_out[col].std(ddof=0)
            z_cols[hcov] = (df_out[col] - df_out[col].mean()) / (std if std > 0 else 1.0)

        beta_mean = 0.5 * (z_cols["oc43_s"] + z_cols["hku1_s"])
        alpha_mean = 0.5 * (z_cols["229e_s"] + z_cols["nl63_s"])
        df_out[f"beta_alpha_score_{suffix}"] = beta_mean - alpha_mean
        df_out[f"pan_hcov_level_{suffix}"] = 0.5 * (beta_mean + alpha_mean)

        complete_mask = df_out[cols].notna().all(axis=1)
        breadth = np.zeros(len(df_out), dtype=float)
        for col in cols:
            breadth += (df_out[col] > df_out[col].median()).astype(float).fillna(0.0)
        df_out[f"hcov_breadth_{suffix}"] = np.where(complete_mask, breadth, np.nan)

    return df_out


class FoldSafeSerologyTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        covariates: Tuple[str, ...] = ("age", "sex_f", "prior_inf", "vaccine_interval_days"),
        hcov_mode: str = "composite",
        residualize: bool = True,
    ) -> None:
        self.covariates = covariates
        self.hcov_mode = hcov_mode
        self.residualize = residualize

    def fit(self, X: pd.DataFrame, y=None):
        self.ols_params_: Dict[str, np.ndarray] = {}
        self.means_: Dict[str, float] = {}
        self.stds_: Dict[str, float] = {}
        self.medians_: Dict[str, float] = {}

        if self.hcov_mode != "none":
            for hcov in ENDEMIC_HCOVS:
                if self.residualize:
                    coef = _fit_naive_reference_ols(X, hcov)
                    self.ols_params_[hcov] = coef
                    vals = _apply_ols_residual(X, hcov, coef)
                else:
                    vals = X[hcov].to_numpy(dtype=float)

                self.means_[hcov] = float(np.nanmean(vals))
                std = float(np.nanstd(vals))
                self.stds_[hcov] = std if std > 0 else 1.0
                self.medians_[hcov] = float(np.nanmedian(vals))

        self.feature_names_out_: List[str] = list(self.covariates)
        suffix = "_corrected" if self.residualize else "_raw"
        if self.hcov_mode == "individual":
            self.feature_names_out_.extend([f"{h}{suffix}" for h in ENDEMIC_HCOVS])
        elif self.hcov_mode == "individual_plus_breadth":
            self.feature_names_out_.extend([f"{h}{suffix}" for h in ENDEMIC_HCOVS])
            self.feature_names_out_.append("hcov_breadth")
        elif self.hcov_mode == "composite":
            self.feature_names_out_.extend(["pan_hcov_level", "beta_alpha_score", "hcov_breadth"])

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cols: List[np.ndarray] = [X[c].to_numpy(dtype=float) for c in self.covariates]

        if self.hcov_mode != "none":
            working = {}
            for hcov in ENDEMIC_HCOVS:
                if self.residualize:
                    working[hcov] = _apply_ols_residual(X, hcov, self.ols_params_[hcov])
                else:
                    working[hcov] = X[hcov].to_numpy(dtype=float)

            stacked = np.column_stack([working[h] for h in ENDEMIC_HCOVS])
            any_missing = np.isnan(stacked).any(axis=1)
            breadth = np.sum(
                np.column_stack([working[h] > self.medians_[h] for h in ENDEMIC_HCOVS]),
                axis=1,
            ).astype(float)
            breadth[any_missing] = np.nan

            if self.hcov_mode in ("individual", "individual_plus_breadth"):
                for hcov in ENDEMIC_HCOVS:
                    cols.append(working[hcov])
                if self.hcov_mode == "individual_plus_breadth":
                    cols.append(breadth)
            elif self.hcov_mode == "composite":
                z_vals = {
                    hcov: (working[hcov] - self.means_[hcov]) / self.stds_[hcov]
                    for hcov in ENDEMIC_HCOVS
                }
                beta_mean = 0.5 * (z_vals[BETA_HCOVS[0]] + z_vals[BETA_HCOVS[1]])
                alpha_mean = 0.5 * (z_vals[ALPHA_HCOVS[0]] + z_vals[ALPHA_HCOVS[1]])
                pan_level = 0.5 * (beta_mean + alpha_mean)
                beta_alpha_score = beta_mean - alpha_mean
                cols.extend([pan_level, beta_alpha_score, breadth])

        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)

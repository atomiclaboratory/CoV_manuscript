from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import ANTIBODY_COLUMNS, BACKGROUND_HCOVS, ENDEMIC_HCOVS, FUNCTIONAL_COLUMNS


def floor_and_log10(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    for col in ANTIBODY_COLUMNS:
        if col in df_out.columns:
            vals = pd.to_numeric(df_out[col], errors="coerce")
            df_out[col] = np.log10(np.maximum(vals, 1.0))
    for col in FUNCTIONAL_COLUMNS:
        if col in df_out.columns:
            vals = pd.to_numeric(df_out[col], errors="coerce")
            df_out[col] = np.log10(vals.where(vals > 0.0))
    return df_out


def fit_baseline_cross_reactivity_summary(
    df_log: pd.DataFrame,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    df_base = df_log[df_log["visit_reason"] == "baseline"].drop_duplicates(subset=["pubid"])
    bg_cols = list(BACKGROUND_HCOVS)
    subsets = {
        "naive_reference": df_base[df_base["exposure"] == "naive"],
        "all_baseline": df_base,
    }

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for subset_name, frame in subsets.items():
        summary[subset_name] = {}
        for hcov in ENDEMIC_HCOVS:
            sub = frame[[hcov] + bg_cols].dropna()
            X = sm.add_constant(sub[bg_cols])
            model = sm.OLS(sub[hcov], X).fit(cov_type="HC3")
            summary[subset_name][hcov] = {
                "n": int(model.nobs),
                "r2": float(model.rsquared),
                "adj_r2": float(model.rsquared_adj),
                "beta_mers": float(model.params["mers_s"]),
                "p_mers": float(model.pvalues["mers_s"]),
                "beta_cov1": float(model.params["cov_1s"]),
                "p_cov1": float(model.pvalues["cov_1s"]),
                "f_pvalue": float(model.f_pvalue),
            }

    return summary

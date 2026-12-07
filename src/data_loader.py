from pathlib import Path

import numpy as np
import pandas as pd

from .config import VISIT_ORDER


def _harmonize_participant_metadata(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    discordant_exp = int(
        (df_out.dropna(subset=["exposure"]).groupby("pubid")["exposure"].nunique() > 1).sum()
    )

    rank_map = {visit: idx for idx, visit in enumerate(VISIT_ORDER)}
    df_out["_visit_rank"] = df_out["visit_reason"].map(rank_map).fillna(999).astype(int)
    ordered = df_out.sort_values(["pubid", "_visit_rank"], kind="mergesort")

    exp_nonnull = ordered.dropna(subset=["exposure"]).drop_duplicates(subset=["pubid"])
    exp_map = exp_nonnull.set_index("pubid")["exposure"]
    df_out["exposure"] = df_out["pubid"].map(exp_map).combine_first(df_out["exposure"])

    for static_col in ("sex", "age", "vaccine_interval_days", "vaccine_interval_regimen"):
        if static_col in df_out.columns:
            valid = ordered.dropna(subset=[static_col]).drop_duplicates(subset=["pubid"])
            col_map = valid.set_index("pubid")[static_col]
            df_out[static_col] = df_out["pubid"].map(col_map).combine_first(df_out[static_col])

    df_out = df_out.drop(columns=["_visit_rank"])
    df_out.attrs["discordant_exposure_pubids"] = discordant_exp
    return df_out


def load_data(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath, na_values=["na", "NA", ""])
    for col in ("sex", "exposure", "visit_reason", "vaccine_interval_regimen"):
        if col in df.columns:
            mask = df[col].notna()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.lower().str.strip()
    return _harmonize_participant_metadata(df)


def generate_data_inventory(df: pd.DataFrame, output_path: Path) -> str:
    n_unique = df["pubid"].nunique()
    n_with_visit = df.loc[df["visit_reason"].notna(), "pubid"].nunique()
    n_without_visit = df.loc[df["visit_reason"].isna(), "pubid"].nunique()
    discordant_exp = int(df.attrs.get("discordant_exposure_pubids", 0))

    base_ids = set(df.loc[df["visit_reason"] == "baseline", "pubid"])
    v2p28_ids = set(df.loc[df["visit_reason"] == "v2plus28", "pubid"])
    v2p180_ids = set(df.loc[df["visit_reason"] == "v2plus180", "pubid"])
    v3p28_ids = set(df.loc[df["visit_reason"] == "v3plus28", "pubid"])

    lines = [
        "PITCH SEROLOGY DATA INVENTORY",
        "-" * 60,
        f"Total records: {len(df)}",
        f"Total columns: {len(df.columns)}",
        f"Unique participants (all rows): {n_unique}",
        f"Unique participants (with visit_reason): {n_with_visit}",
        f"Unique participants (missing visit_reason): {n_without_visit}",
        f"Participants with discordant raw exposure harmonized to earliest visit: {discordant_exp}",
        "",
        "VISIT COVERAGE (UNIQUE PARTICIPANTS)",
        "-" * 60,
        f"Baseline: {len(base_ids)}",
        f"v2plus28: {len(v2p28_ids)}",
        f"v2plus180: {len(v2p180_ids)}",
        f"v3plus28: {len(v3p28_ids)}",
        f"Paired baseline + v2plus28: {len(base_ids & v2p28_ids)}",
        f"Paired baseline + v2plus28 + v2plus180: {len(base_ids & v2p28_ids & v2p180_ids)}",
        f"Paired baseline + v3plus28: {len(base_ids & v3p28_ids)}",
        "",
        "CATEGORICAL DISTRIBUTIONS (ROW COUNTS)",
        "-" * 60,
    ]

    for col in ("sex", "exposure", "vaccine_interval_regimen", "visit_reason"):
        if col in df.columns:
            lines.append(f"\n[{col}]")
            counts = df[col].value_counts(dropna=False)
            pcts = df[col].value_counts(dropna=False, normalize=True) * 100.0
            for key, val in counts.items():
                label = "missing" if pd.isna(key) else str(key)
                lines.append(f"  {label:<16}: {val:>5} ({pcts[key]:>5.2f}%)")

    lines.extend(["", "MISSING VALUES PER COLUMN", "-" * 60])
    for col, count in df.isnull().sum().items():
        if count > 0:
            lines.append(f"  {col:<26}: {count:>5} ({count / len(df) * 100.0:>5.1f}%)")

    lines.extend(["", "CONTINUOUS VARIABLES (AU/mL)", "-" * 60])
    num_cols = df.select_dtypes(include=[np.number]).columns
    desc = df[num_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    desc.columns = ["N", "Mean", "SD", "Min", "Median", "Max"]
    lines.append(desc.to_string())

    report = "\n".join(lines) + "\n"
    output_path.write_text(report, encoding="utf-8")
    return report

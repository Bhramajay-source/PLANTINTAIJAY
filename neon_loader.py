import pandas as pd
import numpy as np
import torch


def load_neon_panel(
    temp_csv: str,       # DP1.00041.001 (soil temperature)
    swc_csv: str,        # DP1.00094.001 (soil water content / salinity)
    co2_csv: str,        # DP1.00095.001 (soil CO2 concentration)
    depth_map_csv: str = None,  # e.g., swc_depthsV3.csv for authoritative DP1.00094.001 depths
):
    """
    Loads and aligns NEON 30-minute soil sensor tables while preserving
    siteID, horizontalPosition, verticalPosition, QA/QC flags, and missingness masks.
    """
    keys = ["siteID", "horizontalPosition", "verticalPosition", "startDateTime"]

    def _read(path, val_col, qf_col, prefix):
        df = pd.read_csv(path, usecols=keys + [val_col, qf_col])
        df["startDateTime"] = pd.to_datetime(df["startDateTime"], utc=True)
        # Keep only unflagged observations; retain NaN where quality-flagged (do NOT silently impute)
        valid = df[qf_col] == 0
        df[f"{prefix}_val"] = np.where(valid, df[val_col], np.nan)
        df[f"{prefix}_mask"] = valid.astype(np.float32)
        return df[keys + [f"{prefix}_val", f"{prefix}_mask"]]

    # Adjust column names below to match the exact 30-min table columns in your NEON download
    t_df = _read(temp_csv, "soilTempMean", "finalQF", "temp")
    w_df = _read(swc_csv,  "VSWCMean",     "VSWCFinalQF", "swc")
    c_df = _read(co2_csv,  "soilCO2concentrationMean", "finalQF", "co2")

    panel = t_df.merge(w_df, on=keys, how="outer").merge(c_df, on=keys, how="outer")
    panel = panel.sort_values(keys).reset_index(drop=True)

    # Optionally attach authoritative depth metadata (e.g., swc_depthsV3.csv)
    if depth_map_csv is not None:
        depths = pd.read_csv(depth_map_csv)
        merge_cols = [c for c in ["siteID", "horizontalPosition", "verticalPosition"] if c in depths.columns]
        if merge_cols:
            panel = panel.merge(depths, on=merge_cols, how="left")

    return panel


def split_by_site_or_plot(panel: pd.DataFrame, held_out_sites=None, held_out_plots=None):
    """
    Partitions data by entire site or sensor plot—never random 30-minute rows.
    """
    test_mask = pd.Series(False, index=panel.index)
    if held_out_sites:
        test_mask |= panel["siteID"].isin(held_out_sites)
    if held_out_plots:
        test_mask |= panel["horizontalPosition"].isin(held_out_plots)

    train_df = panel[~test_mask].copy()
    test_df = panel[test_mask].copy()

    print(f"Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")
    for col in ["temp_mask", "swc_mask", "co2_mask"]:
        if col in panel.columns:
            print(
                f"  {col:10s} valid rate | train: {train_df[col].mean():.3f} "
                f"| test: {test_df[col].mean():.3f}"
            )
    return train_df, test_df


def to_sequence_tensors(df: pd.DataFrame, seq_len: int = 48):
    """
    Converts a single-plot time series into (values, masks) tensors of shape (T, 3)
    without imputing missing/flagged values (NaNs are zeroed only alongside an explicit mask=0).
    """
    val_cols = ["swc_val", "temp_val", "co2_val"]
    mask_cols = ["swc_mask", "temp_mask", "co2_mask"]

    vals = df[val_cols].to_numpy(dtype=np.float32)
    masks = df[mask_cols].to_numpy(dtype=np.float32)

    vals_clean = np.nan_to_num(vals, nan=0.0)
    return torch.from_numpy(vals_clean[:seq_len]), torch.from_numpy(masks[:seq_len])


if __name__ == "__main__":
    print("NEON loader template ready. Point load_neon_panel() to your downloaded SRER CSVs.")

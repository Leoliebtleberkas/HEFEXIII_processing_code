# -*- coding: utf-8 -*-
"""
flux_RMSE.py

Computes RMSE, MAD, and nMAD between flux datasets
(methods PF_secwise / DR, averaging windows 30min / 1min) and
visualises the results as bar plots and heatmaps.
Supports optional stationarity-filtered overlay in bar plots.
"""

#%% imports
from pathlib import Path
import warnings
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

#%% config

# folders
folderL2               = Path(r"D:\HEFEXIII\Tower\L2")
folderL3               = Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files")
folder_turbulence30min = Path(r"D:\HEFEXIII\Tower\turbulence_processed\30min_avg")
folder_turbulence1min  = Path(r"D:\HEFEXIII\Tower\turbulence_processed\1min_avg")
output_path            = Path(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\testing\flux_RMSE.txt")

folder_map = {
    "30min": folder_turbulence30min,
    "1min":  folder_turbulence1min,
}

# rotation methods and averaging windows
METHOD_ABBREVS = ["PF_secwise", "DR"]
METHOD_LABELS  = ["SPF", "DR"]
WINDOWS        = ["30min", "1min"]

# color scheme: method → window → hex color
METHOD_COLORS = {
    "PF_secwise": {"30min": "#00008B", "1min": "#4169E1"},
    "DR":         {"30min": "#8B0000", "1min": "#CD5C5C"},
}

def get_color(method: str, window: str) -> str:
    return METHOD_COLORS.get(method, {}).get(window, "#BBBBBB")


#%% data loading (adopted from flux_sensitivity.py)

def load_flux_data(
    folder: Path,
    method_abbrev: str,
    window: str,
    date_str: str | None = None,
    subset_date: str | None = None,
    apply_stat_mask: bool = False,
) -> xr.Dataset | tuple[xr.Dataset, xr.Dataset]:
    """
    Load flux data for one method/window combination.

    If apply_stat_mask is False (default), returns a single xr.Dataset
    (unfiltered).

    If apply_stat_mask is True, returns a tuple (ds_unfiltered, ds_filtered)
    so that both versions are available for comparison.

    The 1-min data is resampled to 30-min means inside this function so that
    all returned datasets share the same temporal resolution.

    Parameters
    ----------
    folder        : directory containing the .nc files
    method_abbrev : method abbreviation used in file names
    window        : averaging window string, e.g. "30min" or "1min"
    date_str      : optional date suffix in file names
    subset_date   : optional date string to restrict time range
    apply_stat_mask : if True, return (unfiltered, filtered) tuple;
                      if False, return unfiltered dataset only

    Returns
    -------
    xr.Dataset  when apply_stat_mask is False
    (xr.Dataset, xr.Dataset)  when apply_stat_mask is True
    """
    suffix = f"_{date_str}" if date_str is not None else ""

    fname_base  = f"fluxes_{window}_{method_abbrev}{suffix}.nc"
    fname_smart = f"fluxes_{window}_smart_{method_abbrev}{suffix}.nc"
        

    ds_base  = xr.open_dataset(folder / fname_base)
    ds_smart = xr.open_dataset(folder / fname_smart)

    # mask time steps with zero mean wind speed
    ds_base  = ds_base.where(ds_base["meanU"]   != 0)
    ds_smart = ds_smart.where(ds_smart["meanU"] != 0)

    # remove duplicate time stamps
    ds_base  = ds_base.sel(time=~ds_base.indexes["time"].duplicated())
    ds_smart = ds_smart.sel(time=~ds_smart.indexes["time"].duplicated())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ds = xr.merge([ds_base, ds_smart], join="outer")

    if subset_date is not None:
        ds = ds.sel(time=ds.time.dt.date == pd.Timestamp(subset_date).date())

    # resample 1-min data to 30-min means
    if window == "1min":
        ds = ds.resample(time="30min", label="right", closed="right").mean()

    if not apply_stat_mask:
        return ds

    # --- filtered version ---------------------------------------------------
    ds_filtered = ds.copy(deep=True)
    print(f"{method_abbrev}: remove instationary periods")
    # mask wT and H where stationarity test for wT exceeds threshold
    if "wT" in ds_filtered and "statWT" in ds_filtered:
        ds_filtered["wT"] = ds_filtered["wT"].where(ds_filtered["statWT"] <= 30)
        ds_filtered["H"]  = ds_filtered["H"].where(ds_filtered["statWT"]  <= 30)
    # mask momentum flux where stationarity test for uw exceeds threshold
    if "statUW" in ds_filtered:
        ds_filtered["uw"] = ds_filtered["uw"].where(ds_filtered["statUW"] <= 30)
    # mask momentum flux where stationarity test for uw exceeds threshold
    if "statU" in ds_filtered:
        ds_filtered["tke"] = ds_filtered["tke"].where(ds_filtered["statU"] <= 30)

    return ds, ds_filtered


#%% RMSE / MAD computation

def compute_rmse_mad(
    ds_ref: xr.Dataset,
    ds_cmp: xr.Dataset,
    variables: list,
    heights: list,
) -> dict:
    """
    Compute RMSE and MAD between two datasets for selected variables and heights.
    Only time steps where both datasets are simultaneously non-NaN are used
    (common mask).

    Parameters
    ----------
    ds_ref    : xr.Dataset  – reference dataset
    ds_cmp    : xr.Dataset  – comparison dataset
    variables : list of str – variables to compare
    heights   : list        – heights at which to compute the metrics

    Returns
    -------
    dict with key (var, height) → {"rmse": float, "mad": float, "n": int}
    """
    results = {}

    for var in variables:
        da_ref = ds_ref[var]
        da_cmp = ds_cmp[var]

        for h in heights:
            ref_h = da_ref.sel(heights=h, method="nearest")
            cmp_h = da_cmp.sel(heights=h, method="nearest")

            # common mask: both non-NaN at the same time step
            mask  = ref_h.notnull() & cmp_h.notnull()
            ref_v = ref_h.where(mask).values
            cmp_v = cmp_h.where(mask).values

            valid = ~np.isnan(ref_v) & ~np.isnan(cmp_v)
            n     = int(valid.sum())

            if n == 0:
                results[(var, h)] = {"rmse": np.nan, "mad": np.nan, "n": 0}
            else:
                diff  = ref_v[valid] - cmp_v[valid]
                rmse  = float(np.sqrt(np.mean(diff**2)))
                mad   = float(np.median(np.abs(diff)))
                results[(var, h)] = {"rmse": rmse, "mad": mad, "n": n}

    return results


def compute_nmad(
    ds_ref: xr.Dataset,
    ds_cmp: xr.Dataset,
    variables: list,
    heights: list,
) -> dict:
    """
    Compute the normalised MAD (nMAD) between two datasets.

    nMAD = 100 * MAD / |mean(ref)|

    This expresses the typical pairwise deviation as a percentage of the mean
    reference flux. nMAD is set to NaN when |mean(ref)| is zero or when fewer
    than 2 valid time steps are available.

    Parameters
    ----------
    ds_ref    : xr.Dataset  – reference dataset (used for normalisation)
    ds_cmp    : xr.Dataset  – comparison dataset
    variables : list of str – variables to compare
    heights   : list        – heights at which to compute the metric

    Returns
    -------
    dict with key (var, height) → {"nmad": float, "mad": float,
                                    "ref_mean": float, "n": int}
    """
    results = {}

    for var in variables:
        da_ref = ds_ref[var]
        da_cmp = ds_cmp[var]

        for h in heights:
            ref_h = da_ref.sel(heights=h, method="nearest")
            cmp_h = da_cmp.sel(heights=h, method="nearest")

            mask  = ref_h.notnull() & cmp_h.notnull()
            ref_v = ref_h.where(mask).values
            cmp_v = cmp_h.where(mask).values

            valid    = ~np.isnan(ref_v) & ~np.isnan(cmp_v)
            n        = int(valid.sum())
            ref_mean = float(np.mean(ref_v[valid])) if n > 0 else np.nan

            if n < 2 or np.isnan(ref_mean) or np.abs(ref_mean) == 0:
                results[(var, h)] = {"nmad": np.nan, "mad": np.nan,
                                     "ref_mean": ref_mean, "n": n}
            else:
                diff = ref_v[valid] - cmp_v[valid]
                mad  = float(np.median(np.abs(diff)))
                nmad = 100.0 * mad / np.abs(ref_mean)
                results[(var, h)] = {"nmad": nmad, "mad": mad,
                                     "ref_mean": ref_mean, "n": n}

    return results


def compute_mb(
    ds_ref: xr.Dataset,
    ds_cmp: xr.Dataset,
    variables: list,
    heights: list,
) -> dict:
    """
    Compute the Mean Bias (MB = mean(ref - cmp)) between two datasets for
    selected variables and heights. Only time steps where both datasets are
    simultaneously non-NaN are used (common mask).

    A positive MB means the reference dataset exceeds the comparison dataset
    on average; a negative MB means the opposite.

    Parameters
    ----------
    ds_ref    : xr.Dataset  – reference dataset
    ds_cmp    : xr.Dataset  – comparison dataset
    variables : list of str – variables to compare
    heights   : list        – heights at which to compute the metric

    Returns
    -------
    dict with key (var, height) → {"mb": float, "n": int}
    """
    results = {}

    for var in variables:
        da_ref = ds_ref[var]
        da_cmp = ds_cmp[var]

        for h in heights:
            ref_h = da_ref.sel(heights=h, method="nearest")
            cmp_h = da_cmp.sel(heights=h, method="nearest")

            mask  = ref_h.notnull() & cmp_h.notnull()
            ref_v = ref_h.where(mask).values
            cmp_v = cmp_h.where(mask).values

            valid = ~np.isnan(ref_v) & ~np.isnan(cmp_v)
            n     = int(valid.sum())

            if n == 0:
                results[(var, h)] = {"mb": np.nan, "n": 0}
            else:
                mb = float(np.mean(ref_v[valid] - cmp_v[valid]))
                results[(var, h)] = {"mb": mb, "n": n}

    return results


#%% text output

def write_rmse_summary(
    comparison_pairs: list,
    results_dict: dict,
    nmad_dict: dict,
    variables: list,
    heights_all_windows: list,
    heights_long_window_only: list,
    output_path: Path,
) -> None:
    """
    Write RMSE, MAD, and nMAD results to a formatted .txt file.
    For heights_all_windows all pairs are written; for heights_long_window_only
    only the SPF vs DR (30min) pair is included.

    Parameters
    ----------
    comparison_pairs         : list of (m_ref, w_ref, m_cmp, w_cmp, label)
    results_dict             : dict  – {pair_label: compute_rmse_mad() output}
    nmad_dict                : dict  – {pair_label: compute_nmad() output}
    variables                : list  – variable names
    heights_all_windows      : list  – heights included for all pairs
    heights_long_window_only : list  – heights included for SPF vs DR (30min) only
    output_path              : Path
    """
    # identify the pair used for heights_long_window_only (30min vs 30min)
    long_only_label = next(
        label for m_ref, w_ref, m_cmp, w_cmp, label in comparison_pairs
        if w_ref == "30min" and w_cmp == "30min"
    )

    def write_block(f, label, heights):
        res  = results_dict[label]
        nres = nmad_dict.get(label, {})
        f.write(f"{'='*60}\n")
        f.write(f"  {label}\n")
        f.write(f"{'='*60}\n")
        for var in variables:
            f.write(f"\n  {var}:\n")
            for h in heights:
                entry  = res.get((var, h), {})
                nentry = nres.get((var, h), {})
                rmse   = entry.get("rmse",     np.nan)
                mad    = entry.get("mad",      np.nan)
                nmad   = nentry.get("nmad",    np.nan)
                ref_m  = nentry.get("ref_mean",np.nan)
                n      = entry.get("n",        0)
                f.write(
                    f"    height {h:>5}:  RMSE = {rmse:>10.4f}"
                    f"  |  MAD = {mad:>10.4f}"
                    f"  |  nMAD = {nmad:>7.2f} %"
                    f"  (ref_mean = {ref_m:>10.4f})"
                    f"  |  n = {n:>6}\n"
                )
        f.write("\n")

    all_pair_labels = [label for *_, label in comparison_pairs]

    with open(output_path, "w") as f:
        # heights 0.5 / 1.0 m: all pairs
        f.write(f"{'#'*60}\n")
        f.write(f"#  Heights {heights_all_windows} m  –  all pairs\n")
        f.write(f"{'#'*60}\n\n")
        for label in all_pair_labels:
            write_block(f, label, heights_all_windows)

        # heights 3 / 5 / 8.5 m: SPF vs DR (30min) only
        f.write(f"{'#'*60}\n")
        f.write(f"#  Heights {heights_long_window_only} m  –  SPF vs DR (30min) only\n")
        f.write(f"{'#'*60}\n\n")
        write_block(f, long_only_label, heights_long_window_only)

    print(f"Summary written to {output_path}")


#%% unified bar plot

def plot_metric_bars(
    data_dict: dict,
    data_dict_filtered: dict | None,
    pair_labels_all: list,
    pair_colors_all: list,
    pair_labels_long: list,
    pair_colors_long: list,
    variables: list,
    units_dict: dict,
    heights_all_windows: list,
    heights_long_window_only: list,
    metric: str = "rmse",
    var_labels: dict | None = None,
    savepath: Path | None = None,
    fname_prefix: str = "barplot",
    ending: str = "pdf",
    fontsize: int = 12,
) -> None:
    """
    Unified bar plot for RMSE, MAD, or nMAD.

    Left section  (heights_all_windows)      : all pairs from pair_labels_all
    Right section (heights_long_window_only) : only pairs from pair_labels_long

    If data_dict_filtered is provided, the filtered metric value is overlaid
    on each bar as a black hatched area (no extra numeric labels). This allows
    visual comparison of unfiltered vs. stationarity-filtered results.

    Y-axis label:
      metric == "rmse" or "mad"  → physical unit from units_dict
      metric == "nmad"           → percent (%)

    All y-axis labels are aligned at the same horizontal position across
    subplots (achieved via fig.align_ylabels()).

    Parameters
    ----------
    data_dict            : {pair_label: compute_*() output}  – unfiltered
    data_dict_filtered   : same structure as data_dict, filtered; or None
    pair_labels_all      : labels for the left section
    pair_colors_all      : corresponding colors
    pair_labels_long     : labels for the right section
    pair_colors_long     : corresponding colors
    variables            : variable names (one subplot row each)
    units_dict           : {var: unit string}
    heights_all_windows  : heights shown in the left section
    heights_long_window_only : heights shown in the right section
    metric               : one of "rmse", "mad", "nmad"
    var_labels           : {var: display name} for y-axis labels
    savepath             : save directory; if None, show interactively
    fname_prefix         : file name prefix (default "barplot")
    ending               : file extension
    fontsize             : base font size
    """
    assert metric in ("rmse", "mad", "nmad"), \
        "metric must be one of 'rmse', 'mad', 'nmad'"

    # y-axis unit
    if metric == "nmad":
        def ylabel(var):
            vname = var_labels.get(var, var) if var_labels else var
            return f"nMAD  {vname} (%)"
    else:
        def ylabel(var):
            vname = var_labels.get(var, var) if var_labels else var
            unit  = units_dict.get(var, "")
            return f"{metric.upper()}  {vname} ({unit})"

    all_heights  = list(heights_all_windows) + list(heights_long_window_only)
    n_h_all      = len(heights_all_windows)
    n_heights    = len(all_heights)
    n_pairs_all  = len(pair_labels_all)
    n_pairs_long = len(pair_labels_long)
    n_vars       = len(variables)

    # equal bar width in both sections
    bar_width = 0.8 / max(n_pairs_all, n_pairs_long)

    offsets_all  = (np.linspace(-(n_pairs_all  - 1) / 2,
                                 (n_pairs_all  - 1) / 2, n_pairs_all)  * bar_width)
    offsets_long = (np.linspace(-(n_pairs_long - 1) / 2,
                                 (n_pairs_long - 1) / 2, n_pairs_long) * bar_width)

    x_all  = np.arange(n_h_all)
    x_long = np.arange(n_h_all, n_heights)
    x_sep  = (x_all[-1] + x_long[0]) / 2 if len(x_long) > 0 else None

    if savepath is not None:
        out_dir = Path(savepath) / f"barplot_{metric}"
        out_dir.mkdir(parents=True, exist_ok=True)

    fig_w = max(14, n_heights * 4.0)
    fig_h = max(5,  n_vars    * 3.5)
    fig, axes = plt.subplots(n_vars, 1, figsize=(fig_w, fig_h), sharey=False)
    if n_vars == 1:
        axes = [axes]

    for row, var in enumerate(variables):
        ax          = axes[row]
        is_last_row = (row == n_vars - 1)
        text_buffer = []  # (bar_x_center, val, color) for numeric labels

        # ── draw bars for each section ────────────────────────────────────
        for section_labels, section_colors, x_pos, offsets, heights_sect, is_long in [
            (pair_labels_all,  pair_colors_all,  x_all,  offsets_all,  heights_all_windows,      False),
            (pair_labels_long, pair_colors_long, x_long, offsets_long, heights_long_window_only, True),
        ]:
            for k, (label, color) in enumerate(zip(section_labels, section_colors)):
                vals = np.array([
                    data_dict[label].get((var, h), {}).get(metric, np.nan)
                    for h in heights_sect
                ])
                bars = ax.bar(
                    x_pos + offsets[k], vals,
                    width=bar_width, color=color, alpha=1,
                    label=label,
                )
                for bar, val in zip(bars, vals):
                    if np.isfinite(val):
                        text_buffer.append((bar, val, color))

                # filtered overlay: black hatched bar up to filtered value only for uw
                if var == "uw":
                    if data_dict_filtered is not None and label in data_dict_filtered:
                        vals_f = np.array([
                            data_dict_filtered[label].get((var, h), {}).get(metric, np.nan)
                            for h in heights_sect
                        ])
                        for bar, val_f in zip(bars, vals_f):
                            if np.isfinite(val_f) and val_f > 0:
                                ax.bar(
                                    bar.get_x() + bar.get_width() / 2,
                                    val_f,
                                    width=bar_width,
                                    color="none",
                                    edgecolor="black",
                                    hatch="//",
                                    linewidth=0.8,
                                )
                            # numeric label for filtered value: right section and uw only
                            if is_long and var == "uw":
                                if metric == "nmad":
                                    fmt_f = f"{val_f:.1f}"
                                    fs_f  = fontsize - 2
                                elif var == "uw":
                                    fmt_f = f"{val_f:.4f}"
                                    fs_f  = fontsize - 4
                                else:
                                    fmt_f = f"{val_f:.2f}"
                                    fs_f  = fontsize - 2
                                ax.text(
                                    bar.get_x() + bar.get_width(),
                                    val_f / 2,
                                    fmt_f,
                                    ha="left", va="center",
                                    fontsize=fs_f, color="black",
                                    fontstyle="italic",
                                )

        # ── numeric labels (unfiltered bars only) ────────────────────────
        y_lim   = ax.get_ylim()
        offset  = (y_lim[1] - y_lim[0]) * 0.02
        y_texts = []
        for bar, val, color in text_buffer:
            if metric == "nmad":
                fmt = f"{val:.1f}"
                fs  = fontsize - 2
            elif var == "uw":
                fmt = f"{val:.4f}"
                fs  = fontsize - 4
            elif var == "tke":
                fmt = f"{val:.3f}"
                fs = fontsize - 3
            else:
                fmt = f"{val:.2f}"
                fs  = fontsize - 2
            y_pos = val + offset
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos, fmt,
                ha="center", va="bottom",
                fontsize=fs, color=color,
            )
            y_texts.append(y_pos)

        if y_texts:
            pad   = (y_lim[1] - y_lim[0]) * 0.1
            y_max = max(y_lim[1], max(y_texts) + pad)
            ax.set_ylim(0, y_max)

        if x_sep is not None:
            ax.axvline(x_sep, color="black", linewidth=1.2, linestyle="--")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

        ax.set_xticks(np.concatenate([x_all, x_long]))
        if is_last_row:
            ax.set_xticklabels([f"{h} m" for h in all_heights], fontsize=fontsize)
            ax.set_xlabel("Height (m)", fontsize=fontsize + 2)
        else:
            ax.set_xticklabels([])

        ax.tick_params(axis="both", labelsize=fontsize)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", linestyle="--")
        ax.set_ylabel(ylabel(var), fontsize=fontsize + 2)

        if row == 0:
            y_top = ax.get_ylim()[1]
            ax.text((x_all[0] + x_all[-1]) / 2, y_top,
                    "turbulent time scale: 1 min",
                    ha="center", va="bottom",
                    fontsize=fontsize + 2, fontweight="bold")
            if len(x_long) > 0:
                ax.text((x_long[0] + x_long[-1]) / 2, y_top,
                        "turbulent time scale: 30 min",
                        ha="center", va="bottom",
                        fontsize=fontsize + 2, fontweight="bold")

    # ── legend ───────────────────────────────────────────────────────────
    seen    = set()
    handles = []
    for label, color in (list(zip(pair_labels_all,  pair_colors_all)) +
                         list(zip(pair_labels_long, pair_colors_long))):
        if label not in seen:
            handles.append(mpatches.Patch(color=color, label=label))
            seen.add(label)

    # filtered overlay legend entry
    if data_dict_filtered is not None:
        handles.append(mpatches.Patch(
            facecolor="white", edgecolor="black", hatch="//",
            label="stationarity filtered",
        ))

    fig.legend(
        handles=handles,
        fontsize=fontsize,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.07),
        ncols=len(handles),
        borderaxespad=0,
    )

    # align y-axis labels so they all sit at the same horizontal position
    fig.align_ylabels(axes)

    plt.tight_layout()
    plt.subplots_adjust(top=0.95)

    if savepath is not None:
        fig.savefig(out_dir / f"{fname_prefix}_{metric}.{ending}",
                    bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


#%% heatmap

def plot_rmse_heatmap(
    ds_dict: dict,
    dataset_keys: list,
    dataset_labels: list,
    variables: list,
    heights: list,
    metric: str = "rmse",
    mb_data: dict | None = None,
    units_dict: dict | None = None,
    var_labels: dict | None = None,
    savepath: Path | None = None,
    fname: str | None = None,
    ending: str = "pdf",
    fontsize: int = 12,
    cmap: str = "YlOrRd",
) -> None:
    """
    Plot a heatmap of RMSE or MAD for all pairwise combinations of datasets,
    with one subplot per variable and one row per height.

    Layout:  nrows = len(heights),  ncols = len(variables)
    Each cell [i, j] shows the metric value for row-dataset vs column-dataset.
    The diagonal (self-comparison) is left blank (NaN).
    A height label (e.g. "0.5 m") is placed to the left of each row.

    If mb_data is provided, the Mean Bias is shown below the main metric in
    each cell, in a smaller italic font.

    Parameters
    ----------
    ds_dict        : dict mapping key → xr.Dataset
    dataset_keys   : ordered list of keys into ds_dict defining the axis order
    dataset_labels : tick labels corresponding to dataset_keys (same order)
    variables      : list of variable names to show (one column each)
    heights        : list of heights to show (one row each)
    metric         : "rmse" or "mad"
    mb_data        : pass any truthy value (e.g. True) to show MB below the
                     main metric in each cell; pass None to omit MB entirely.
    units_dict     : {var: unit string} for subplot titles and colorbar
    var_labels     : {var: display name} for subplot titles
    savepath       : directory to save into; if None the figure is shown
    fname          : file name without extension; auto-generated if None
    ending         : file extension (default "pdf")
    cmap           : matplotlib colormap name (default "YlOrRd")
    """
    assert metric in ("rmse", "mad"), "metric must be 'rmse' or 'mad'"
    metric_label = metric.upper()

    n_ds   = len(dataset_keys)
    n_vars = len(variables)
    n_h    = len(heights)

    # --- pre-compute all pairwise primary metrics ---------------------------
    pairwise_data: dict[tuple, np.ndarray] = {}

    for var in variables:
        for h in heights:
            mat = np.full((n_ds, n_ds), np.nan)
            for i, key_i in enumerate(dataset_keys):
                for j, key_j in enumerate(dataset_keys):
                    if i == j:
                        continue
                    res = compute_rmse_mad(
                        ds_ref    = ds_dict[key_i],
                        ds_cmp    = ds_dict[key_j],
                        variables = [var],
                        heights   = [h],
                    )
                    entry = res.get((var, h), {})
                    mat[i, j] = entry.get(metric, np.nan)
            pairwise_data[(var, h)] = mat

    # --- pre-compute pairwise MB if requested --------------------------------
    mb_matrices: dict[tuple, np.ndarray] | None = None
    if mb_data is not None:
        mb_matrices = {}
        for var in variables:
            for h in heights:
                mat_mb = np.full((n_ds, n_ds), np.nan)
                for i, key_i in enumerate(dataset_keys):
                    for j, key_j in enumerate(dataset_keys):
                        if i == j:
                            continue
                        res = compute_mb(
                            ds_ref    = ds_dict[key_i],
                            ds_cmp    = ds_dict[key_j],
                            variables = [var],
                            heights   = [h],
                        )
                        entry = res.get((var, h), {})
                        mat_mb[i, j] = entry.get("mb", np.nan)
                mb_matrices[(var, h)] = mat_mb

    # --- figure layout -------------------------------------------------------
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import Normalize

    fig = plt.figure(figsize=(0.18 * 100 / 72 + n_vars * n_ds * 1.5,
                               n_h * n_ds * 1.4))
    gs  = gridspec.GridSpec(
        n_h, n_vars + 1,
        figure       = fig,
        width_ratios = [0.18] + [1.0] * n_vars,
        hspace       = 0.45,
        wspace       = 0.35,
    )

    # shared color scale per variable (across all heights)
    var_vmax = {}
    for var in variables:
        vals     = [pairwise_data[(var, h)] for h in heights]
        all_vals = np.concatenate([v.flatten() for v in vals])
        var_vmax[var] = np.nanmax(all_vals) if np.any(np.isfinite(all_vals)) else 1.0

    for row, h in enumerate(heights):

        # height label in the leftmost column
        ax_label = fig.add_subplot(gs[row, 0])
        ax_label.axis("off")
        ax_label.text(
            0.95, 0.5, f"{h} m",
            ha="right", va="center",
            fontsize=fontsize + 2, fontweight="bold",
            transform=ax_label.transAxes,
        )

        for col, var in enumerate(variables):
            ax  = fig.add_subplot(gs[row, col + 1])
            mat = pairwise_data[(var, h)]

            norm = Normalize(vmin=0, vmax=var_vmax[var])
            im   = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

            # annotate cells
            for i in range(n_ds):
                for j in range(n_ds):
                    val = mat[i, j]
                    if not np.isfinite(val):
                        continue

                    bg_brightness = norm(val)
                    txt_color     = "white" if bg_brightness > 0.6 else "black"
                    fmt_main = f"{val:.4f}" if var == "uw" else f"{val:.2f}"

                    if mb_matrices is not None:
                        ax.text(
                            j, i - 0.15, fmt_main,
                            ha="center", va="center",
                            fontsize=fontsize - 2,
                            color=txt_color,
                            fontweight="bold",
                        )
                        mb_val = mb_matrices[(var, h)][i, j]
                        if np.isfinite(mb_val):
                            fmt_mb = f"{mb_val:.4f}" if var == "uw" else f"{mb_val:.2f}"
                            ax.text(
                                j, i + 0.28, f"({fmt_mb})",
                                ha="center", va="center",
                                fontsize=fontsize - 4,
                                color=txt_color,
                                fontstyle="italic",
                            )
                    else:
                        ax.text(
                            j, i, fmt_main,
                            ha="center", va="center",
                            fontsize=fontsize - 2,
                            color=txt_color,
                            fontweight="bold",
                        )

            ax.set_xticks(range(n_ds))
            ax.set_yticks(range(n_ds))

            if row == n_h - 1:
                ax.set_xticklabels(dataset_labels, fontsize=fontsize - 1,
                                   rotation=30, ha="right")
            else:
                ax.set_xticklabels([])

            if col == 0:
                ax.set_yticklabels(dataset_labels, fontsize=fontsize - 1)
            else:
                ax.set_yticklabels([])

            # column title: variable name + unit (top row only)
            if row == 0:
                vname = var_labels.get(var, var) if var_labels else var
                unit  = units_dict.get(var, "")  if units_dict  else ""
                ax.set_title(
                    f"{metric_label}  {vname} ({unit})",
                    fontsize=fontsize,
                    pad=6,
                )

            # colorbar with unit label
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=fontsize - 3)
            unit = units_dict.get(var, "") if units_dict else ""
            if unit:
                cbar.set_label(unit, fontsize=fontsize - 2)

    if savepath is not None:
        out_dir = Path(savepath) / "heatmap_rmse"
        out_dir.mkdir(parents=True, exist_ok=True)
        if fname is None:
            h_str = "_".join(str(h).replace(".", "p") for h in heights)
            fname = f"heatmap_{metric}_{h_str}"
        fig.savefig(out_dir / f"{fname}.{ending}", bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


#%% variables and units

var_to_avg = ["H", "uw", "tke"]
units_dict = {
    "H":   "W m$^{-2}$",
    "uw":  "m$^2$ s$^{-2}$",
    "tke": "m$^2$ s$^{-2}$",
}
var_labels = {
    "H":   "H",
    "uw":  r"$\overline{u'w'}$",
    "tke": "TKE",
}

HEIGHTS_ALL  = [0.5, 1.0]
HEIGHTS_LONG = [3.0, 5.0, 8.5]

savepath = Path(r"D:\HEFEXIII\plots\tower\sensitivity_testing_fluxes\rmse")


#%% load data
#
# Set LOAD_FILTERED = True to also load stationarity-filtered datasets.
# If False, only unfiltered data is loaded and filtered overlays are skipped.

LOAD_FILTERED = True

ds_all          = {}   # {(method, window): xr.Dataset}  – unfiltered
ds_all_filtered = {}   # {(method, window): xr.Dataset}  – filtered (may be empty)

for method in METHOD_ABBREVS:
    for window in WINDOWS:
        result = load_flux_data(
            folder          = folder_map[window],
            method_abbrev   = method,
            window          = window,
            date_str        = None,
            subset_date     = None,
            apply_stat_mask = LOAD_FILTERED,
        )
        if LOAD_FILTERED:
            ds_unfiltered, ds_filtered = result
            ds_all_filtered[(method, window)] = ds_filtered
        else:
            ds_unfiltered = result

        ds_all[(method, window)] = ds_unfiltered


#%% helper: compute all metrics for one ds_dict
#
# Returns (results_dict, nmad_dict) covering both height groups.

def compute_all_metrics(ds: dict) -> tuple[dict, dict]:
    """
    Compute RMSE/MAD (results_dict) and nMAD (nmad_dict) for all comparison
    pairs defined below, using the datasets in ds.

    Parameters
    ----------
    ds : {(method, window): xr.Dataset}

    Returns
    -------
    (results_dict, nmad_dict)
    """
    # ── RMSE / MAD pairs ─────────────────────────────────────────────────
    # left section  (0.5 / 1.0 m) : all four pairs
    # right section (3 / 5 / 8.5 m): SPF vs DR (30min) only
    _comparison_pairs_all = [
        ("PF_secwise", "30min", "DR",         "30min", "PF vs DR  (30min)"),
        ("PF_secwise", "1min",  "DR",         "1min",  "PF vs DR  (1min)"),
        ("PF_secwise", "30min", "PF_secwise", "1min",  "PF: 30min vs 1min"),
        ("DR",         "30min", "DR",         "1min",  "DR: 30min vs 1min"),
    ]
    _comparison_pairs_long = [
        ("PF_secwise", "30min", "DR", "30min", "PF vs DR  (30min)"),
    ]

    rd = {}
    for m_ref, w_ref, m_cmp, w_cmp, label in _comparison_pairs_all:
        rd[label] = compute_rmse_mad(
            ds_ref=ds[(m_ref, w_ref)], ds_cmp=ds[(m_cmp, w_cmp)],
            variables=var_to_avg, heights=HEIGHTS_ALL,
        )
    # merge HEIGHTS_LONG for SPF vs DR (30min)
    label_long = _comparison_pairs_long[0][4]
    rd[label_long] = {
        **rd[label_long],
        **compute_rmse_mad(
            ds_ref=ds[("PF_secwise", "30min")], ds_cmp=ds[("DR", "30min")],
            variables=var_to_avg, heights=HEIGHTS_LONG,
        ),
    }

    # ── nMAD pairs ───────────────────────────────────────────────────────
    # reference: SPF (PF_secwise) 30min
    # 0.5 / 1.0 m: DR+30min, DR+1min, SPF+1min  vs  SPF+30min
    # 3 / 5 / 8.5 m: DR+30min  vs  SPF+30min
    _nmad_pairs_all = [
        ("PF_secwise", "30min", "DR",         "30min", "DR 30min vs SPF 30min"),
        ("PF_secwise", "30min", "DR",         "1min",  "DR 1min vs SPF 30min"),
        ("PF_secwise", "30min", "PF_secwise", "1min",  "SPF 1min vs SPF 30min"),
    ]
    _nmad_pairs_long = [
        ("PF_secwise", "30min", "DR", "30min", "DR 30min vs SPF 30min"),
    ]

    nd = {}
    for m_ref, w_ref, m_cmp, w_cmp, label in _nmad_pairs_all:
        nd[label] = compute_nmad(
            ds_ref=ds[(m_ref, w_ref)], ds_cmp=ds[(m_cmp, w_cmp)],
            variables=var_to_avg, heights=HEIGHTS_ALL,
        )
    label_nmad_long = _nmad_pairs_long[0][4]
    long_nmad = compute_nmad(
        ds_ref=ds[("PF_secwise", "30min")], ds_cmp=ds[("DR", "30min")],
        variables=var_to_avg, heights=HEIGHTS_LONG,
    )
    nd[label_nmad_long] = {**nd[label_nmad_long], **long_nmad}

    return rd, nd


#%% pair / color definitions (shared across filtered and unfiltered)

comparison_pairs_all = [
    ("PF_sewise", "30min", "DR",         "30min", "PF vs DR  (30min)"),
    ("PF_sewise", "1min",  "DR",         "1min",  "PF vs DR  (1min)"),
    ("PF_sewise", "30min", "PF_secwise", "1min",  "PF: 30min vs 1min"),
    ("DR",         "30min", "DR",         "1min",  "DR: 30min vs 1min"),
]
comparison_pairs_long = [
    ("PF_secwise", "30min", "DR", "30min", "PF vs DR  (30min)"),
]

def pair_color(m_ref: str, w_ref: str) -> str:
    return get_color(m_ref, w_ref)

pair_colors_all  = [pair_color(m, w) for m, w, *_ in comparison_pairs_all]
pair_colors_long = [pair_color(m, w) for m, w, *_ in comparison_pairs_long]
pair_labels_all  = [label for *_, label in comparison_pairs_all]
pair_labels_long = [label for *_, label in comparison_pairs_long]

# nMAD pairs and colors
nmad_pairs_all = [
    ("PF_sewise", "30min", "DR",         "30min", "DR 30min vs SPF 30min"),
    ("PF_sewise", "30min", "DR",         "1min",  "DR 1min vs SPF 30min"),
    ("PF_sewise", "30min", "PF_secwise", "1min",  "SPF 1min vs SPF 30min"),
]
nmad_pairs_long = [
    ("PF_secwise", "30min", "DR", "30min", "DR 30min vs SPF 30min"),
]

NMAD_COLORS = {
    "DR 30min vs SPF 30min":  "#8B0000",
    "DR 1min vs SPF 30min":   "#CD5C5C",
    "SPF 1min vs SPF 30min":  "#4169E1",
}
nmad_colors_all  = [NMAD_COLORS[label] for *_, label in nmad_pairs_all]
nmad_colors_long = [NMAD_COLORS[label] for *_, label in nmad_pairs_long]
nmad_labels_all  = [label for *_, label in nmad_pairs_all]
nmad_labels_long = [label for *_, label in nmad_pairs_long]


#%% compute metrics

results_dict, nmad_dict = compute_all_metrics(ds_all)

results_dict_f, nmad_dict_f = (
    compute_all_metrics(ds_all_filtered) if LOAD_FILTERED else (None, None)
)


#%% text output

write_rmse_summary(
    comparison_pairs         = comparison_pairs_all,
    results_dict             = results_dict,
    nmad_dict                = nmad_dict,
    variables                = var_to_avg,
    heights_all_windows      = HEIGHTS_ALL,
    heights_long_window_only = HEIGHTS_LONG,
    output_path              = output_path,
)

if LOAD_FILTERED:
    write_rmse_summary(
        comparison_pairs         = comparison_pairs_all,
        results_dict             = results_dict_f,
        nmad_dict                = nmad_dict_f,
        variables                = var_to_avg,
        heights_all_windows      = HEIGHTS_ALL,
        heights_long_window_only = HEIGHTS_LONG,
        output_path              = output_path.with_stem("filtered_" + output_path.stem),
    )


#%% bar plots – RMSE, MAD, nMAD  (unfiltered; filtered overlay if available)

PLOT_KWARGS = dict(
    pair_labels_all          = nmad_labels_all,
    pair_colors_all          = nmad_colors_all,
    pair_labels_long         = nmad_labels_long,
    pair_colors_long         = nmad_colors_long,
    variables                = var_to_avg,
    units_dict               = units_dict,
    heights_all_windows      = HEIGHTS_ALL,
    heights_long_window_only = HEIGHTS_LONG,
    var_labels               = var_labels,
    savepath                 = savepath,
    ending                   = "png",
    fontsize                 = 20,
)

for metric in ("rmse", "mad", "nmad"):
    # choose the right data source for each metric
    data      = nmad_dict   if metric in ("mad", "nmad") else results_dict
    data_f    = nmad_dict_f if metric in ("mad", "nmad") else results_dict_f

    # RMSE/MAD use all four comparison pairs; nMAD uses the nmad pairs
    if metric in ("mad", "nmad"):
        kw = PLOT_KWARGS
    else:
        kw = {**PLOT_KWARGS,
              "pair_labels_all":  pair_labels_all,
              "pair_colors_all":  pair_colors_all,
              "pair_labels_long": pair_labels_long,
              "pair_colors_long": pair_colors_long}

    plot_metric_bars(
        data_dict           = data,
        data_dict_filtered  = data_f,
        metric              = metric,
        fname_prefix        = "barplot",
        **kw,
    )


#%% heatmaps – RMSE, one file per height

# 0.5 m and 1.0 m: all four method/window combinations
keys_all    = [("PF_secwise", "30min"), ("PF_secwise", "1min"),
               ("DR", "30min"),          ("DR", "1min")]
labels_all  = ["SPF 30min", "SPF 1min", "DR 30min", "DR 1min"]

# 3.0 / 5.0 / 8.5 m: 30min window only
keys_long   = [("PF_secwise", "30min"), ("DR", "30min")]
labels_long = ["SPF 30min", "DR 30min"]

for ds_hm, suffix in [(ds_all, ""), (ds_all_filtered, "filtered_")] if LOAD_FILTERED \
                     else [(ds_all, "")]:
    for h in HEIGHTS_ALL:
        plot_rmse_heatmap(
            ds_dict        = ds_hm,
            dataset_keys   = keys_all,
            dataset_labels = labels_all,
            variables      = var_to_avg,
            heights        = [h],
            metric         = "rmse",
            mb_data        = True,
            units_dict     = units_dict,
            var_labels     = var_labels,
            savepath       = savepath,
            fname          = f"{suffix}heatmap_rmse_{str(h).replace('.', 'p')}m",
            ending         = "pdf",
            fontsize       = 12,
        )
    for h in HEIGHTS_LONG:
        plot_rmse_heatmap(
            ds_dict        = ds_hm,
            dataset_keys   = keys_long,
            dataset_labels = labels_long,
            variables      = var_to_avg,
            heights        = [h],
            metric         = "rmse",
            mb_data        = True,
            units_dict     = units_dict,
            var_labels     = var_labels,
            savepath       = savepath,
            fname          = f"{suffix}heatmap_rmse_{str(h).replace('.', 'p')}m",
            ending         = "pdf",
            fontsize       = 12,
        )

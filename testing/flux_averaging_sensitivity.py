# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 15:29:22 2026

@author: leopo
"""

#%% read data
from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches

#%% config
# colorpalette (for colorblind)
CB_COLORS = [
    "#0077BB",  # blue
    "#33BBEE",  # cyan
    "#009988",  # teal
    "#EE7733",  # orange
    "#CC3311",  # red
    "#AA3377",  # purple
    "#BBBBBB",  # grey (fallback)
]

#folders

folderL2               = Path(r"D:\HEFEXIII\Tower\L2")
folderL3               = Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files")
folder_turbulence30min = Path(r"D:\HEFEXIII\Tower\turbulence_processed\30min_avg")
folder_turbulence1min  = Path(r"D:\HEFEXIII\Tower\turbulence_processed\1min_avg")
output_path            = Path(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\testing\flux_comparison_2808.txt")

# tower L2 data (unchanged)
ds_tower_1h    = xr.open_dataset(folderL2 / r"tower_1h.nc")
ds_tower_10min = xr.open_dataset(folderL2 / r"tower_10min.nc")

# date, rotation method and avg. window
DATE_STR       = "2025-09-01"          # set to None to drop the date suffix
METHOD_ABBREVS = ["PF_secwise", "DR", "PF"]
WINDOWS        = ["1min", "30min"]


folder_map = {
    "30min": folder_turbulence30min,
    "1min":  folder_turbulence1min,
}

#storage for data and labels (usde in plots)
#ds_all  = []
#labels  = []

#%% functions
##load flux data

def load_flux_data(
    folder: Path,
    method_abbrev: str,
    window: str,
    date_str: str | None = None,
    subset_date: str | None = None,
) -> xr.Dataset:
    suffix = f"_{date_str}" if date_str is not None else ""

    fname_base  = f"fluxes_{window}_{method_abbrev}{suffix}.nc"
    fname_smart = f"fluxes_{window}_smart_{method_abbrev}{suffix}.nc"

    ds_base  = xr.open_dataset(folder / fname_base)
    ds_smart = xr.open_dataset(folder / fname_smart)

    ds_base  = ds_base.where(ds_base["meanU"]   != 0)
    ds_smart = ds_smart.where(ds_smart["meanU"] != 0)

    ds_base  = ds_base.sel(time=~ds_base.indexes["time"].duplicated())
    ds_smart = ds_smart.sel(time=~ds_smart.indexes["time"].duplicated())

    ds = xr.merge([ds_base, ds_smart], join="outer")

    if subset_date is not None:
        ds = ds.sel(time=ds.time.dt.date == pd.Timestamp(subset_date).date())

    return ds


#calculate averages and write to .txt
def write_flux_summary(
    data_list: list,
    method_labels: list,
    var_to_avg: list,
    output_path: Path,
) -> None:
    """
    Compute mean and median of *var_to_avg* for each dataset and write a
    formatted text summary to *output_path*.

    Parameters
    ----------
    data_list : list of xr.Dataset
    method_labels : list of str
        Human-readable label for each dataset (same order as *data_list*).
    var_to_avg : list of str
        Variable names to summarise.
    output_path : Path
        Destination ``.txt`` file.
    """
    with open(output_path, "w") as f_out:
        for ds_flux, method in zip(data_list, method_labels):
            f_out.write(f"{'='*40}\n")
            f_out.write(f"  {method}\n")
            f_out.write(f"{'='*40}\n")

            for var in var_to_avg:
                valid_times = ds_flux[var].notnull().all(dim="heights")

                if var == "LE_corr":
                    avg    = ds_flux[var].mean(dim="time")
                    median = ds_flux[var].median(dim="time")
                else:
                    avg    = ds_flux[var].where(valid_times).mean(dim="time")
                    median = ds_flux[var].where(valid_times).median(dim="time")

                f_out.write(f"\n  {var}:\n")

                if "heights" in avg.dims:
                    for h in avg.heights.values:
                        avg_val    = float(avg.sel(heights=h).values)
                        median_val = float(median.sel(heights=h).values)
                        f_out.write(
                            f"    height {h:>5}:  mean = {avg_val:>10.4f}"
                            f"  |  median = {median_val:>10.4f}\n"
                        )
                else:
                    avg_val    = float(avg.values)
                    median_val = float(median.values)
                    f_out.write(
                        f"    mean = {avg_val:>10.4f}"
                        f"  |  median = {median_val:>10.4f}\n"
                    )

            f_out.write("\n")

    print(f"Summary written to {output_path}")


#%% plot functions
def plot_flux_bars(
    data_list: list,
    method_labels: list,
    var_to_avg: list,
    units_dict: dict,
    windows: list,
    methods: list,
    var_labels: dict | None = None,
    heights_all_windows: list | None = None,
    heights_long_window_only: list | None = None,
    savepath: Path | None = None,
    ending: str = "png",
    fontsize: int = 12,
) -> None:

    if heights_all_windows is None:
        heights_all_windows = [0.5, 1.0]
    if heights_long_window_only is None:
        heights_long_window_only = [3.0, 5.0, 9.0]
        
    COMBO_COLORS = [
        "#000000",   # schwarz         → method2, window0
        "#888888",   # grau            → method2, window1
        "#00008B",   # darkblue        → method0, window0
        "#4169E1",   # royalblue       → method0, window1
        "#8B0000",   # darkred         → method1, window0
        "#CD5C5C",   # indianred       → method1, window1
    ]

    if savepath is not None:
        out_dir = savepath / "barplot_combined"
        out_dir.mkdir(parents=True, exist_ok=True)

    n_windows   = len(windows)
    n_methods   = len(methods)
    n_vars      = len(var_to_avg)
    long_window = windows[-1]

    all_heights = list(heights_all_windows) + list(heights_long_window_only)
    n_h_all     = len(heights_all_windows)
    n_h_long    = len(heights_long_window_only)
    n_heights   = len(all_heights)

    combos_all = [
        (m, w, i * n_windows + j, COMBO_COLORS[i * n_windows + j])
        for i, m in enumerate(methods)
        for j, w in enumerate(windows)
    ]
    combos_long = [
        (m, long_window, i * n_windows + (n_windows - 1),
         COMBO_COLORS[i * n_windows + (n_windows - 1)])
        for i, m in enumerate(methods)
    ]

    n_bars_all  = len(combos_all)
    n_bars_long = len(combos_long)
    bar_width   = 0.8 / max(n_bars_all, n_bars_long)

    def group_offsets(n):
        return np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * bar_width

    offsets_all  = group_offsets(n_bars_all)
    offsets_long = group_offsets(n_bars_long)

    x_all  = np.arange(n_h_all)
    x_long = np.arange(n_h_all, n_heights)

    # pre-compute averages
    avg_cache = {}
    for i, m in enumerate(methods):
        for j, w in enumerate(windows):
            idx = i * n_windows + j
            ds  = data_list[idx]
            for var in var_to_avg:
                valid_times = ds[var].notnull().all(dim="heights")
                if var == "LE_corr":
                    avg = ds[var].mean(dim="time")
                else:
                    avg = ds[var].where(valid_times).mean(dim="time")
                avg_cache[(m, w, var)] = avg

    datestr = str(data_list[0]["time"].values[0])[:10]

    fig_w = max(20, n_heights * 4.5)   # breiter
    fig_h = max(5, n_vars * 3.5)

    fig, axes = plt.subplots(n_vars, 1, figsize=(fig_w, fig_h), sharey=False)
    if n_vars == 1:
        axes = [axes]

    x_sep = (x_all[-1] + x_long[0]) / 2

    for row, var in enumerate(var_to_avg):
        ax = axes[row]
        is_last_row = (row == n_vars - 1)

        text_buffer = []

        # linker Bereich
        for k, (m, w, ds_idx, color) in enumerate(combos_all):
            avg    = avg_cache[(m, w, var)]
            values = np.array([
                avg.sel(heights=h, method="nearest").item()
                for h in heights_all_windows
            ])
            bars = ax.bar(
                x_all + offsets_all[k], values, width=bar_width,
                color=color, alpha=1, label=f"{m} {w}",
            )
            for bar, val in zip(bars, values):
                if np.isfinite(val):
                    text_buffer.append((bar, val, color))

        # rechter Bereich
        for k, (m, w, ds_idx, color) in enumerate(combos_long):
            avg    = avg_cache[(m, w, var)]
            values = np.array([
                avg.sel(heights=h, method="nearest").item()
                for h in heights_long_window_only
            ])
            bars = ax.bar(
                x_long + offsets_long[k], values, width=bar_width,
                color=color, alpha=1,
            )
            for bar, val in zip(bars, values):
                if np.isfinite(val):
                    text_buffer.append((bar, val, color))

        # text labels
        y_lim  = ax.get_ylim()
        offset = (y_lim[1] - y_lim[0]) * 0.02
        y_texts = []
        for bar, val, color in text_buffer:
            va    = "bottom" if val >= 0 else "top"
            y_pos = val + offset if val >= 0 else val - offset
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos, f"{val:.2f}",
                ha="center", va=va, fontsize=fontsize - 2,
                color=color,
            )
            y_texts.append(y_pos)

        if y_texts:
            pad   = (y_lim[1] - y_lim[0]) * 0.1
            y_min = min(y_lim[0], min(y_texts) - pad)
            y_max = max(y_lim[1], max(y_texts) + pad)
            ax.set_ylim(y_min, y_max)

        # Trennlinie
        ax.axvline(x_sep, color="black", linewidth=1.2, linestyle="--", alpha=1)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

        # x-ticks: nur unterste Zeile
        ax.set_xticks(np.concatenate([x_all, x_long]))
        if is_last_row:
            ax.set_xticklabels(
                [f"{h} m" for h in all_heights], fontsize=fontsize
            )
            ax.set_xlabel("Height (m)", fontsize=fontsize + 2)
        else:
            ax.set_xticklabels([])

        ax.tick_params(axis="both", labelsize=fontsize)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", linestyle="--")

        var_name = var_labels.get(var, var) if var_labels else var
        ax.set_ylabel(f"{var_name} ({units_dict.get(var, '')})",
                      fontsize=fontsize + 2)

        # Bereichsannotation: fett, größer, nicht kursiv
        if row == 0:
            y_top = ax.get_ylim()[1]
            ax.text((x_all[0] + x_all[-1]) / 2, y_top,
                    "Turbulence timescale: 1 min",
                    ha="center", va="bottom",
                    fontsize=fontsize + 2, fontweight="bold")
            ax.text((x_long[0] + x_long[-1]) / 2, y_top,
                    "Turbulence timescale: 30 min",
                    ha="center", va="bottom",
                    fontsize=fontsize + 2, fontweight="bold")

    # Legende auf Figure-Ebene
    handles = [
        mpatches.Patch(color=COMBO_COLORS[i * n_windows + j],
                       label=f"{m} {w}")
        for i, m in enumerate(methods)
        for j, w in enumerate(windows)
    ]
    fig.legend(
        handles=handles,
        fontsize=fontsize,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncols=n_bars_all,
        borderaxespad=0,
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.95)

    if savepath is not None:
        fig.savefig(out_dir / f"barplot_combined_{datestr}.{ending}",
                    bbox_inches="tight")
    else:
        plt.show()

def plot_variable_comparison(
    ds_list: list,
    var: str,
    height: float,
    day_str: str,
    labels: list | None = None,
    units_dict: dict | None = None,
    var_labels: dict | None = None,
    windows: list | None = None,
    methods: list | None = None,
    savepath: Path | None = None,
    fontsize: int = 12,
) -> None:

    WINDOW_COLORS = [
        "#000000",   # schwarz         → method2, window0
        "#888888",   # grau            → method2, window1
        "#00008B",   # darkblue        → method0, window0
        "#4169E1",   # royalblue       → method0, window1
        "#8B0000",   # darkred         → method1, window0
        "#CD5C5C",   # indianred       → method1, window1
    ]
    METHOD_STYLES  = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    METHOD_WIDTHS  = [2.0, 2.0, 2.0, 2.5, 2.0]
    WINDOW_ALPHAS  = [0.6, 1.0, 0.8, 0.9, 0.7]  # kürzere Fenster etwas transparenter

    if savepath is not None:
        out_dir = savepath / "lineplots"
        out_dir.mkdir(parents=True, exist_ok=True)

    if windows is None or methods is None:
        raise ValueError("Bitte windows und methods übergeben.")

    n_windows = len(windows)
    n_methods = len(methods)

    day_start = pd.Timestamp(day_str)
    day_end   = day_start + pd.Timedelta(days=1)

    var_name = var_labels.get(var, var) if var_labels else var
    unit_str = f" ({units_dict[var]})" if (units_dict and var in units_dict) else ""

    fig, ax = plt.subplots(figsize=(14, 5))

    for i, method in enumerate(methods):
        for j, window in enumerate(windows):
            idx    = i * n_windows + j
            ds     = ds_list[idx]
            da     = ds[var].sel(heights=height, method="nearest")
            da_day = da.sel(time=slice(day_start, day_end))

            ax.plot(
                da_day["time"].values, da_day.values,
                color     = WINDOW_COLORS[j],
                linestyle = METHOD_STYLES[i],
                linewidth = METHOD_WIDTHS[i],
                alpha     = WINDOW_ALPHAS[j],
                label     = f"{method} {window}",
            )

    ax.set_xlabel("Time (UTC)", fontsize=fontsize)
    ax.set_ylabel(f"{var_name}{unit_str}", fontsize=fontsize)
    ax.set_title(f"{var_name}  |  height = {height} m  |  {day_str}",
                 fontsize=fontsize + 1)
    ax.tick_params(axis="both", labelsize=fontsize)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    fig.autofmt_xdate()

    # Legende: Farbe = Window, Linienstil = Methode
    window_handles = [
        plt.Line2D([0], [0], color=WINDOW_COLORS[j], linewidth=2,
                   alpha=WINDOW_ALPHAS[j], label=window)
        for j, window in enumerate(windows)
    ]
    method_handles = [
        plt.Line2D([0], [0], color="gray",
                   linestyle=METHOD_STYLES[i], linewidth=METHOD_WIDTHS[i],
                   label=method)
        for i, method in enumerate(methods)
    ]
    leg1 = ax.legend(handles=window_handles, title="Window",
                     fontsize=fontsize, title_fontsize=fontsize,
                     loc="upper left")
    ax.add_artist(leg1)
    ax.legend(handles=method_handles, title="Methode",
              fontsize=fontsize, title_fontsize=fontsize,
              loc="upper right")

    plt.tight_layout()

    if savepath is not None:
        fname = f"{var}_{height}m_{day_str}_lineplot.png"
        fig.savefig(out_dir / fname, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

#%% execute

#subset date for selected cases
subset_date = None#"2025-08-23"

# storage für data und labels
ds_all = []
labels = []

#define output directory
savepath = Path(r"D:\HEFEXIII\plots\tower\sensitivity_testing_fluxes")

#read data
for method in METHOD_ABBREVS:
    for window in WINDOWS:
        folder = folder_map[window]
        ds = load_flux_data(
            folder=folder,
            method_abbrev=method,
            window=window,
            date_str=DATE_STR,
            subset_date=subset_date,
        )
        ds_all.append(ds)
        labels.append(f"{method}_{window}")

# variables used in HEFEX III overview paper
var_to_avg = ["H", "uw", "tke"]#, "LE_corr"]
units_dict = {
    "H":       "W m$^{-2}$",
    "uw":      "m$^2$ s$^{-2}$",
    "tke":     "m$^2$ s$^{-2}$",
    #"LE_corr": "W m$^{-2}$",
}

var_labels = {
    "H":       "H",
    "uw":      r"$\overline{u'w'}$",
    "tke":     "TKE",
    #"LE_corr": "LE$_{corr}$",
}

window_labels = ["1min averaging", "[0.5, 1 m] 1min high-pass + 30min averaging"]

# means to .txt
write_flux_summary(
    data_list    = ds_all,
    method_labels= labels,
    var_to_avg   = var_to_avg,
    output_path  = output_path,
)




plot_flux_bars(
    data_list               = ds_all,
    method_labels           = labels,
    var_to_avg              = var_to_avg,
    units_dict              = units_dict,
    windows                 = WINDOWS,
    methods                 = METHOD_ABBREVS,
    var_labels              = var_labels,
    heights_all_windows     = [0.5, 1.0],
    heights_long_window_only= [3.0, 5.0, 9.0],
    savepath                = savepath,
    fontsize                = 12,
)

# lineplots
day_str = DATE_STR if DATE_STR is not None else "2025-08-28"  # fallback label

for var in var_to_avg:
    heights = (
        ds_all[0][var]["heights"].values
        if "heights" in ds_all[0][var].dims
        else [None]
    )
    for height in heights:
        if height is None:
            continue
        plot_variable_comparison(
            ds_list    = ds_all,
            var        = var,
            height     = float(height),
            day_str    = day_str,
            labels     = labels,
            units_dict = units_dict,
            var_labels = var_labels,
            windows    = WINDOWS,
            methods    = METHOD_ABBREVS,
            savepath   = savepath,
            fontsize   = 15,
        )
        
#%% test colors
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

color_pairs = [
    ("#000000", "#0072B2"),   # schwarz, blau
    ("#000000", "#D55E00"),   # schwarz, dunkles orange
    ("#000000", "#6A3D9A"),   # schwarz, lila
    ("#000000", "#009E73"),   # schwarz, grün
    ("#000000", "#56B4E9"),   # schwarz, hellblau
    ("#000000", "#8C510A"),   # schwarz, braun
    ("#0072B2", "#D55E00"),   # blau, orange
    ("#0072B2", "#6A3D9A"),   # blau, lila
    ("#0072B2", "#009E73"),   # blau, grün
    ("#0072B2", "#8C510A"),   # blau, braun
    ("#0072B2", "#252525"),   # blau, dunkelgrau
    ("#D55E00", "#6A3D9A"),   # orange, lila
    ("#D55E00", "#2166AC"),   # orange, dunkelblau
    ("#D55E00", "#009E73"),   # orange, grün
    ("#D55E00", "#252525"),   # orange, dunkelgrau
    ("#D55E00", "#4A1486"),   # orange, dunkellila
    ("#D55E00", "#8C510A"),   # orange, braun
    ("#009E73", "#0072B2"),   # grün, blau
    ("#009E73", "#6A3D9A"),   # grün, lila
    ("#009E73", "#D55E00"),   # grün, orange
    ("#009E73", "#252525"),   # grün, dunkelgrau
    ("#009E73", "#8C510A"),   # grün, braun
    ("#009E73", "#4A1486"),   # grün, dunkellila
    ("#1B7837", "#0072B2"),   # dunkelgrün, blau
    ("#1B7837", "#6A3D9A"),   # dunkelgrün, lila
    ("#1B7837", "#D55E00"),   # dunkelgrün, orange
    ("#1B7837", "#252525"),   # dunkelgrün, dunkelgrau
    ("#762A83", "#0072B2"),   # lila, blau
    ("#762A83", "#D55E00"),   # lila, orange
    ("#762A83", "#009E73"),   # lila, grün
    ("#762A83", "#252525"),   # lila, dunkelgrau
    ("#4A1486", "#0072B2"),   # dunkellila, blau
    ("#4A1486", "#D55E00"),   # dunkellila, orange
    ("#4A1486", "#009E73"),   # dunkellila, grün
    ("#252525", "#0072B2"),   # dunkelgrau, blau
    ("#252525", "#D55E00"),   # dunkelgrau, orange
    ("#252525", "#6A3D9A"),   # dunkelgrau, lila
    ("#252525", "#009E73"),   # dunkelgrau, grün
    ("#8C510A", "#2166AC"),   # braun, blau
    ("#8C510A", "#762A83"),   # braun, lila
]


n_cols = 5
n_rows = 8
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 1.5))

for idx, (c1, c2) in enumerate(color_pairs):
    row = idx // n_cols
    col = idx % n_cols
    ax  = axes[row, col]

    ax.bar([0, 1], [1, 1], color=[c1, c2], width=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{idx+1}: {c1} / {c2}", fontsize=6)

    p1 = mpatches.Patch(color=c1, label=c1)
    p2 = mpatches.Patch(color=c2, label=c2)
    ax.legend(handles=[p1, p2], fontsize=5, loc="upper right")

plt.tight_layout()
plt.show()



#%% ---- OUTTAKES ----
#bar plot for comparison
def plot_flux_bars(
    data_list: list,
    method_labels: list,
    var_to_avg: list,
    units_dict: dict,
    savepath: Path | None = None,
    ending: str = "png",
) -> None:
    """
    Grouped bar chart comparing time-mean flux values across methods and heights.

    Parameters
    ----------
    data_list : list of xr.Dataset
    method_labels : list of str
    var_to_avg : list of str
    units_dict : dict
        ``{var: unit_string}``
    savepath : Path or None
        Directory to save figures in.  If None, figures are shown interactively.
    ending : str
        File extension (without leading dot) for saved figures.
    """
    
    #output directory
    if savepath is not None:
        savepath = savepath / "barplot_comparison"
        savepath.mkdir(parents=True, exist_ok=True)
    
    n_datasets = len(method_labels)
    bar_width   = 0.8 / n_datasets          # keep total bar cluster ≤ 0.8
    offsets     = np.linspace(
        -(n_datasets - 1) / 2,
         (n_datasets - 1) / 2,
        n_datasets,
    ) * bar_width

    colors = CB_COLORS[:n_datasets]

    # --- compute averages ---
    avg_data = {var: [] for var in var_to_avg}
    for ds_flux in data_list:
        for var in var_to_avg:
            valid_times = ds_flux[var].notnull().all(dim="heights")
            if var == "LE_corr":
                avg = ds_flux[var].mean(dim="time")
            else:
                avg = ds_flux[var].where(valid_times).mean(dim="time")
            avg_data[var].append(avg)

    datestr = str(data_list[0]["time"].values[0])[:10]

    for var in var_to_avg:
        heights   = avg_data[var][0]["heights"].values
        n_heights = len(heights)
        x         = np.arange(n_heights)

        fig, ax = plt.subplots(figsize=(max(8, n_heights * 2), 6))

        for i, (avg, label, color) in enumerate(
            zip(avg_data[var], method_labels, colors)
        ):
            values = avg.values
            bars   = ax.bar(
                x + offsets[i], values, width=bar_width,
                label=label, color=color, alpha=0.85,
            )

            for bar, val in zip(bars, values):
                if np.isfinite(val):
                    va    = "bottom" if val >= 0 else "top"
                    y_pos = (
                        bar.get_height() + bar.get_height() * 0.02
                        if val >= 0
                        else bar.get_height() - abs(bar.get_height()) * 0.02
                    )
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        y_pos,
                        f"{val:.2f}",
                        ha="center", va=va,
                        fontsize=7, rotation=0,
                    )

        ax.set_xlabel("Height (m)", fontsize=12)
        ax.set_ylabel(f"{var} ({units_dict[var]})", fontsize=12)
        ax.set_title(f"Average {var} per height — method comparison", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h}" for h in heights])
        ax.tick_params(axis="both", labelsize=12)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.legend(fontsize=10)
        plt.tight_layout()
        
        #output directory
        if savepath is not None:
            plt.savefig(savepath / f"{var}_{datestr}_barplot.{ending}")
        else:
            plt.show()
            
            
def plot_flux_bars_faceted(
    data_list: list,
    method_labels: list,
    var_to_avg: list,
    units_dict: dict,
    windows: list,
    var_labels: dict | None = None,
    savepath: Path | None = None,
    ending: str = "png",
    fontsize: int = 12,
) -> None:

    FACET_COLORS = ["#000000", "#E63946", "#1D6FA4"]  # schwarz, rot, blau

    if savepath is not None:
        out_dir = savepath / "barplot_faceted"
        out_dir.mkdir(parents=True, exist_ok=True)

    n_windows = len(windows)
    n_vars    = len(var_to_avg)
    n_methods = len(method_labels) // n_windows

    data_by_window = {
        w: [data_list[i * n_windows + j] for i in range(n_methods)]
        for j, w in enumerate(windows)
    }
    labels_by_window = {
        w: [method_labels[i * n_windows + j].replace(f"_{w}", "")
            for i in range(n_methods)]
        for j, w in enumerate(windows)
    }

    bar_width = 0.8 / n_methods
    offsets   = np.linspace(
        -(n_methods - 1) / 2,
         (n_methods - 1) / 2,
        n_methods,
    ) * bar_width
    colors = FACET_COLORS[:n_methods]

    # pre-compute averages
    avg_by_window = {}
    for w, ds_list_w in data_by_window.items():
        avg_data = {var: [] for var in var_to_avg}
        for ds_flux in ds_list_w:
            for var in var_to_avg:
                valid_times = ds_flux[var].notnull().all(dim="heights")
                if var == "LE_corr":
                    avg = ds_flux[var].mean(dim="time")
                else:
                    avg = ds_flux[var].where(valid_times).mean(dim="time")
                avg_data[var].append(avg)
        avg_by_window[w] = avg_data

    datestr   = str(data_list[0]["time"].values[0])[:10]
    n_heights = len(avg_by_window[windows[0]][var_to_avg[0]][0]["heights"].values)

    fig_w = max(10, n_heights * 2.5 * n_windows)
    fig_h = max(5, n_vars * 4)

    fig, axes = plt.subplots(
        n_vars, n_windows,
        figsize=(fig_w, fig_h),
        sharey="row",
    )
    if n_vars == 1:
        axes = axes[np.newaxis, :]
    if n_windows == 1:
        axes = axes[:, np.newaxis]

    for row, var in enumerate(var_to_avg):
        for col, w in enumerate(windows):
            ax      = axes[row, col]
            avgs    = avg_by_window[w][var]
            heights = avgs[0]["heights"].values
            x       = np.arange(len(heights))

            # bars plotten, text in buffer sammeln
            text_buffer = []
            for i, (avg, color) in enumerate(zip(avgs, colors)):
                values = avg.values
                bars   = ax.bar(
                    x + offsets[i], values, width=bar_width,
                    label=labels_by_window[w][i], color=color, alpha=1,
                )
                for bar, val in zip(bars, values):
                    if np.isfinite(val):
                        text_buffer.append((bar, val, color))

            # text labels nach allen bars, wenn ylim korrekt ist
            y_lim  = ax.get_ylim()
            offset = (y_lim[1] - y_lim[0]) * 0.02

            y_texts = []
            for bar, val, color in text_buffer:
                va    = "bottom" if val >= 0 else "top"
                y_pos = val + offset if val >= 0 else val - offset
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_pos, f"{val:.2f}",
                    ha="center", va=va, fontsize=fontsize - 1,
                    color=color,
                )
                y_texts.append(y_pos)

            # ylim anpassen damit labels nicht abgeschnitten werden
            if y_texts:
                pad   = (y_lim[1] - y_lim[0]) * 0.1
                y_min = min(y_lim[0], min(y_texts) - pad)
                y_max = max(y_lim[1], max(y_texts) + pad)
                ax.set_ylim(y_min, y_max)

            ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{h}" for h in heights], fontsize=fontsize)
            ax.tick_params(axis="both", labelsize=fontsize)
            #grid below
            ax.set_axisbelow(True)
            ax.grid(True, axis = "y", linestyle="--")

            if col == 0:
                var_name = var_labels.get(var, var)  # fallback auf var selbst wenn nicht in dict
                ax.set_ylabel(f"{var_name} ({units_dict.get(var, '')})", fontsize=fontsize)
            if row == 0:
                ax.set_title(f"Window: {w}", fontsize=fontsize + 2, fontweight="bold")
            if row == n_vars - 1:
                ax.set_xlabel("Height (m)", fontsize=fontsize)
            if row == 0 and col == n_windows - 1:
                ax.legend(fontsize=fontsize, loc="upper right")

    plt.tight_layout()

    if savepath is not None:
        fig.savefig(out_dir / f"faceted_barplot_{datestr}.{ending}",
                    bbox_inches="tight")
    else:
        plt.show()


def plot_flux_bars_faceted_v2(
    data_list: list,
    method_labels: list,
    var_to_avg: list,
    units_dict: dict,
    windows: list,
    methods: list,
    var_labels: dict | None = None,
    savepath: Path | None = None,
    ending: str = "png",
    fontsize: int = 12,
) -> None:
    """
    Faceted bar chart.
    - Spalten: eine pro Methode
    - Zeilen: eine pro Variable
    - Bars: eine pro Window, gruppiert nach Höhe (x-Achse)
    - y-Achse: Variablenwert
    """

    #FACET_COLORS = ["#000000", "#0072B2", "#56B4E9"]
    FACET_COLORS = ["darkblue", "darkred"]

    if savepath is not None:
        out_dir = savepath / "barplot_faceted"
        out_dir.mkdir(parents=True, exist_ok=True)

    n_windows = len(windows)
    n_methods = len(methods)
    n_vars    = len(var_to_avg)
    colors    = FACET_COLORS[:n_windows]

    data_by_method = {
        m: [data_list[i * n_windows + j] for j in range(n_windows)]
        for i, m in enumerate(methods)
    }

    bar_width = 0.8 / n_windows
    offsets   = np.linspace(
        -(n_windows - 1) / 2,
         (n_windows - 1) / 2,
        n_windows,
    ) * bar_width

    # pre-compute averages per method
    avg_by_method = {}
    for m, ds_list_m in data_by_method.items():
        avg_data = {var: [] for var in var_to_avg}
        for ds_flux in ds_list_m:
            for var in var_to_avg:
                valid_times = ds_flux[var].notnull().all(dim="heights")
                if var == "LE_corr":
                    avg = ds_flux[var].mean(dim="time")
                else:
                    avg = ds_flux[var].where(valid_times).mean(dim="time")
                avg_data[var].append(avg)
        avg_by_method[m] = avg_data

    datestr   = str(data_list[0]["time"].values[0])[:10]
    heights   = avg_by_method[methods[0]][var_to_avg[0]][0]["heights"].values
    n_heights = len(heights)

    fig_w = max(10, n_heights * 2.0 * n_methods)
    fig_h = max(5,  n_vars * 3.5)

    fig, axes = plt.subplots(
        n_vars, n_methods,
        figsize=(fig_w, fig_h),
        sharey="row",
        sharex=True,
    )
    if n_vars == 1:
        axes = axes[np.newaxis, :]
    if n_methods == 1:
        axes = axes[:, np.newaxis]

    x = np.arange(n_heights)

    for row, var in enumerate(var_to_avg):
        for col, method in enumerate(methods):
            ax   = axes[row, col]
            avgs = avg_by_method[method][var]

            text_buffer = []
            for j, (avg, color) in enumerate(zip(avgs, colors)):
                values = avg.values
                bars   = ax.bar(
                    x + offsets[j], values, width=bar_width,
                    label=windows[j], color=color, alpha=1,
                )
                for bar, val in zip(bars, values):
                    if np.isfinite(val):
                        text_buffer.append((bar, val, color))

            # text labels nach allen bars
            y_lim  = ax.get_ylim()
            offset = (y_lim[1] - y_lim[0]) * 0.02

            y_texts = []
            for bar, val, color in text_buffer:
                va    = "bottom" if val >= 0 else "top"
                y_pos = val + offset if val >= 0 else val - offset
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_pos, f"{val:.2f}",
                    ha="center", va=va, fontsize=fontsize - 1,
                    color=color,
                )
                y_texts.append(y_pos)

            # ylim anpassen damit labels nicht abgeschnitten werden
            if y_texts:
                pad   = (y_lim[1] - y_lim[0]) * 0.1
                y_min = min(y_lim[0], min(y_texts) - pad)
                y_max = max(y_lim[1], max(y_texts) + pad)
                ax.set_ylim(y_min, y_max)

            ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{h}" for h in heights], fontsize=fontsize)
            ax.tick_params(axis="both", labelsize=fontsize)
            ax.set_axisbelow(True)
            ax.grid(True, axis="y", linestyle="--")

            # Spaltentitel: Methodenname
            if row == 0:
                ax.set_title(method, fontsize=fontsize + 4, fontweight="bold")

            # x-Label unten
            if row == n_vars - 1:
                ax.set_xlabel("Height (m)", fontsize=fontsize +2)

            # y-Label links: Variablenname
            if col == 0:
                var_name = var_labels.get(var, var)  # fallback auf var selbst wenn nicht in dict
                ax.set_ylabel(f"{var_name} ({units_dict.get(var, '')})", fontsize=fontsize +2)

    # Legende auf Figure-Ebene, oberhalb aller Subplots
    handles, labels_leg = axes[0, -1].get_legend_handles_labels()
    fig.legend(
        handles, labels_leg,
        fontsize=fontsize+2, #title="Window", 
        #title_fontsize=fontsize,
        #nrow=n_windows,
        loc="upper center",
        bbox_to_anchor=(0.7, 1.03),
        borderaxespad=0,
    )
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)  # Platz für Legende oben schaffen
    
    if savepath is not None:
        fig.savefig(out_dir / f"faceted_barplot_v2_{datestr}.{ending}",
                    bbox_inches="tight")
    else:
        plt.show()
        
        
# bar plots
plot_flux_bars(
    data_list    = ds_all,
    method_labels= labels,
    var_to_avg   = var_to_avg,
    units_dict   = units_dict,
    var_labels    = var_labels,
    savepath     = savepath,   # set a Path to save
)

# faceted bar plots (eine Datei, Zeilen=Variablen, Spalten=Windows)
plot_flux_bars_faceted(
    data_list     = ds_all,
    method_labels = labels,
    var_to_avg    = var_to_avg,
    units_dict    = units_dict,
    var_labels    = var_labels,
    windows       = WINDOWS,
    savepath      = savepath,
    fontsize      = 15,       # optional, default ist 12
)


plot_flux_bars_faceted_v2(
    data_list     = ds_all,
    method_labels = labels,
    var_to_avg    = var_to_avg,
    units_dict    = units_dict,
    var_labels    = var_labels,
    windows       = window_labels,
    methods       = METHOD_ABBREVS,
    savepath      = savepath,
    fontsize      = 15,
)
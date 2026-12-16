# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 15:57:40 2026

@author: leopo
"""


#%% imports
from pathlib import Path
import warnings
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches

#%% config

# folders
folderL2               = Path(r"D:\HEFEXIII\Tower\L2")
folderL3               = Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files")
folder_turbulence30min = Path(r"D:\HEFEXIII\Tower\turbulence_processed\30min_avg")
folder_turbulence1min  = Path(r"D:\HEFEXIII\Tower\turbulence_processed\1min_avg")
output_path            = Path(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\testing\flux_comparison_all.txt")

# tower L2 data (unchanged)
ds_tower_1h    = xr.open_dataset(folderL2 / r"tower_1h.nc")
ds_tower_10min = xr.open_dataset(folderL2 / r"tower_10min.nc")

# date, rotation method and avg. window
DATE_STR       = "2025-09-01"          # set to None to drop the date suffix
METHOD_ABBREVS = ["PF_secwise", "DR"]
METHOD_LABELS  = ["PF", "DR"]
WINDOWS        = ["30min", "1min"]

folder_map = {
    "30min": folder_turbulence30min,
    "1min":  folder_turbulence1min,
}

# ── Farbzuordnung ─────────────────────────────────────────────────────────────
# Methode       Window   Farbe
# PF_secwise    30min    darkblue  (dunkel = long window)
# PF_secwise    1min     royalblue (hell   = short window)
# DR            30min    darkred
# DR            1min     indianred
# PF            30min    schwarz   (falls benötigt)
# PF            1min     grau

METHOD_COLORS = {
    "PF_secwise": {"30min": "#00008B", "1min": "#4169E1"},
    "DR":         {"30min": "#8B0000", "1min": "#CD5C5C"},
    "PF":         {"30min": "#000000", "1min": "#888888"},
}

def get_color(method: str, window: str) -> str:
    """Gibt die Farbe für eine Method-Window-Kombination zurück."""
    return METHOD_COLORS.get(method, {}).get(window, "#BBBBBB")


#%% functions

def load_flux_data(
    folder: Path,
    method_abbrev: str,
    window: str,
    date_str: str | None = None,
    subset_date: str | None = None,
    apply_stat_mask: bool = False,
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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ds = xr.merge([ds_base, ds_smart], join="outer")

    if subset_date is not None:
        ds = ds.sel(time=ds.time.dt.date == pd.Timestamp(subset_date).date())

    if apply_stat_mask:
        print(f"{method_abbrev}: remove instationary periods")
        # wT, H → NaN wo statWT > 30
        if "wT" in ds and "statWT" in ds:
            ds["wT"] = ds["wT"].where(ds["statWT"] <= 30)
            ds["H"]  = ds["H"].where(ds["statWT"] <= 30)
        # uw, tke → NaN wo statUW > 30
        if "statUW" in ds:
            for var in ("uw", "tke"):
                if var in ds:
                    ds[var] = ds[var].where(ds["statUW"] <= 30)

    return ds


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
    data_list     : list of xr.Dataset
    method_labels : list of str   –  human-readable label per dataset
    var_to_avg    : list of str   –  variable names to summarise
    output_path   : Path          –  destination .txt file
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


def flag_fraction(
    ds_list: list,
    labels: list,
    threshold: float = 30.0,
) -> pd.DataFrame:
    """
    Berechnet für jedes Dataset und jede Höhe den prozentualen Anteil
    der Zeitschritte, an denen statUW > threshold.

    Parameters
    ----------
    ds_list   : list of xr.Dataset
    labels    : list of str  –  Name für jedes Dataset (gleiche Reihenfolge)
    threshold : float        –  Grenzwert (default 30)

    Returns
    -------
    pd.DataFrame mit Spalten [dataset, height, n_total, n_flagged, flagged_%]
    """
    rows = []

    for ds, label in zip(ds_list, labels):
        if "statUW" not in ds:
            print(f"  [{label}] 'statUW' nicht vorhanden – übersprungen.")
            continue

        da = ds["statUW"]

        if "heights" not in da.dims:
            n_total   = int(da.sizes["time"])
            n_flagged = int((da > threshold).sum().values)
            pct       = 100.0 * n_flagged / n_total if n_total > 0 else float("nan")
            rows.append({
                "dataset":   label,
                "height":    "–",
                "n_total":   n_total,
                "n_flagged": n_flagged,
                "flagged_%": round(pct, 2),
            })
        else:
            for h in da["heights"].values:
                da_h      = da.sel(heights=h)
                n_total   = int(da_h.sizes["time"])
                n_flagged = int((da_h > threshold).sum().values)
                pct       = 100.0 * n_flagged / n_total if n_total > 0 else float("nan")
                rows.append({
                    "dataset":   label,
                    "height":    h,
                    "n_total":   n_total,
                    "n_flagged": n_flagged,
                    "flagged_%": round(pct, 2),
                })

    return pd.DataFrame(rows)


#%% plot functions

def prepare_flux_averages(
    ds_all: list,
    methods: list,
    windows: list,
    var_to_avg: list,
    heights_all_windows: list,
    heights_long_window_only: list,
) -> dict:
    """
    Berechnet für jede (method, window, variable, height)-Kombination den
    Zeitmittelwert. Pro Variable und Höhe werden nur Zeitschritte genutzt,
    an denen ALLE Datasets gleichzeitig nicht-NaN sind.

    Returns
    -------
    dict mit Schlüssel (method, window, var, height) → float
    """
    n_windows = len(windows)
    n_methods = len(methods)
    all_heights = list(heights_all_windows) + list(heights_long_window_only)

    # gemeinsame Maske: True nur wo alle Datasets valide sind
    common_mask = {}  # (var, h) → bool-DataArray über time
    for var in var_to_avg:
        all_das = [
            ds_all[i * n_windows + j][var]
            for i in range(n_methods)
            for j in range(n_windows)
        ]
        if "heights" in all_das[0].dims:
            for h in all_das[0]["heights"].values:
                mask = xr.ones_like(all_das[0].sel(heights=h), dtype=bool)
                for da in all_das:
                    mask = mask & da.sel(heights=h).notnull()
                common_mask[(var, h)] = mask
        else:
            mask = xr.ones_like(all_das[0], dtype=bool)
            for da in all_das:
                mask = mask & da.notnull()
            common_mask[(var, None)] = mask

    # Mittelwerte berechnen
    averages = {}  # (method, window, var, height) → float
    for i, method in enumerate(methods):
        for j, window in enumerate(windows):
            ds = ds_all[i * n_windows + j]
            for var in var_to_avg:
                da = ds[var]
                if "heights" in da.dims:
                    for h in all_heights:
                        mask = common_mask[(var, h)]
                        val  = float(
                            da.sel(heights=h, method="nearest")
                            .where(mask)
                            .mean(dim="time")
                            .values
                        )
                        averages[(method, window, var, h)] = val
                else:
                    mask = common_mask[(var, None)]
                    val  = float(da.where(mask).mean(dim="time").values)
                    averages[(method, window, var, None)] = val

    return averages


def plot_flux_bars(
    averages: dict,
    methods: list,
    windows: list,
    method_labels: list,
    var_to_avg: list,
    units_dict: dict,
    heights_all_windows: list,
    heights_long_window_only: list,
    var_labels: dict | None = None,
    datestr: str = "",
    savepath: Path | None = None,
    ending: str = "png",
    fontsize: int = 12,
) -> None:
    """
    Plottet vorberechnete Flussmittelwerte als Balkendiagramm.

    Linker Bereich : heights_all_windows  – alle Windows nebeneinander
    Rechter Bereich: heights_long_window_only – nur long window (30min)

    Parameters
    ----------
    averages      : Ausgabe von prepare_flux_averages()
    methods       : Methoden-Kürzel, z.B. ["PF_secwise", "DR"]
    windows       : Zeitfenster,     z.B. ["30min", "1min"]
    method_labels : lesbare Labels,  1:1 zu methods
    """
    long_window = "30min"

    def combo_label(method_label: str, window: str) -> str:
        if window == long_window:
            return f"{method_label} height dependent avg."
        return f"{method_label} {window} avg."

    if savepath is not None:
        out_dir = savepath / "barplot_combined"
        out_dir.mkdir(parents=True, exist_ok=True)

    n_windows = len(windows)
    n_methods = len(methods)
    n_vars    = len(var_to_avg)

    all_heights = list(heights_all_windows) + list(heights_long_window_only)
    n_h_all     = len(heights_all_windows)
    n_heights   = len(all_heights)

    combos_all  = [(m, w) for m in methods for w in windows]
    combos_long = [(m, long_window) for m in methods]

    n_bars_all  = len(combos_all)
    n_bars_long = len(combos_long)
    bar_width   = 0.8 / max(n_bars_all, n_bars_long)

    def group_offsets(n):
        return np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * bar_width

    offsets_all  = group_offsets(n_bars_all)
    offsets_long = group_offsets(n_bars_long)

    x_all  = np.arange(n_h_all)
    x_long = np.arange(n_h_all, n_heights)
    x_sep  = (x_all[-1] + x_long[0]) / 2

    fig_w = max(20, n_heights * 4.5)
    fig_h = max(5,  n_vars    * 3.5)
    fig, axes = plt.subplots(n_vars, 1, figsize=(fig_w, fig_h), sharey=False)
    if n_vars == 1:
        axes = [axes]

    for row, var in enumerate(var_to_avg):
        ax          = axes[row]
        is_last_row = (row == n_vars - 1)
        text_buffer = []

        # linker Bereich (heights_all_windows, alle Windows)
        for k, (method, window) in enumerate(combos_all):
            color  = get_color(method, window)
            values = np.array([
                averages.get((method, window, var, h), np.nan)
                for h in heights_all_windows
            ])
            bars = ax.bar(
                x_all + offsets_all[k], values,
                width=bar_width, color=color, alpha=1,
            )
            for bar, val in zip(bars, values):
                if np.isfinite(val):
                    text_buffer.append((bar, val, color))

        # rechter Bereich (heights_long_window_only, nur long window)
        for k, (method, window) in enumerate(combos_long):
            color  = get_color(method, window)
            values = np.array([
                averages.get((method, window, var, h), np.nan)
                for h in heights_long_window_only
            ])
            bars = ax.bar(
                x_long + offsets_long[k], values,
                width=bar_width, color=color, alpha=1,
            )
            for bar, val in zip(bars, values):
                if np.isfinite(val):
                    text_buffer.append((bar, val, color))

        # Zahlenbeschriftung der Balken
        y_lim   = ax.get_ylim()
        offset  = (y_lim[1] - y_lim[0]) * 0.02
        y_texts = []
        for bar, val, color in text_buffer:
            va    = "bottom" if val >= 0 else "top"
            y_pos = val + offset if val >= 0 else val - offset
            #decimals variable dependent 
            if var == "uw":
                number = f"{val:.3f}"
                fontsize_nr = fontsize-4
            else:
                number = f"{val:.2f}"
                fontsize_nr = fontsize-2
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos, number,
                ha="center", va=va, fontsize=fontsize_nr, color=color,
            )
            y_texts.append(y_pos)

        if y_texts:
            pad   = (y_lim[1] - y_lim[0]) * 0.1
            y_min = min(y_lim[0], min(y_texts) - pad)
            y_max = max(y_lim[1], max(y_texts) + pad)
            ax.set_ylim(y_min, y_max)

        ax.axvline(x_sep, color="black", linewidth=1.2, linestyle="--")
        ax.axhline(0,     color="black", linewidth=0.8, linestyle="--")

        ax.set_xticks(np.concatenate([x_all, x_long]))
        if is_last_row:
            ax.set_xticklabels([f"{h} m" for h in all_heights], fontsize=fontsize)
            ax.set_xlabel("Height (m)", fontsize=fontsize + 2)
        else:
            ax.set_xticklabels([])

        ax.tick_params(axis="both", labelsize=fontsize)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", linestyle="--")

        var_name = var_labels.get(var, var) if var_labels else var
        ax.set_ylabel(f"{var_name} ({units_dict.get(var, '')})", fontsize=fontsize + 2)

        if row == 0:
            y_top = ax.get_ylim()[1]
            ax.text((x_all[0]  + x_all[-1])  / 2, y_top,
                    "Turbulence time scale: 1 min",
                    ha="center", va="bottom", fontsize=fontsize + 2, fontweight="bold")
            ax.text((x_long[0] + x_long[-1]) / 2, y_top,
                    "Turbulence time scale: 30 min",
                    ha="center", va="bottom", fontsize=fontsize + 2, fontweight="bold")

    # Legende
    handles = [
        mpatches.Patch(
            color=get_color(method, window),
            label=combo_label(method_labels[i], window),
        )
        for i, method in enumerate(methods)
        for window in windows
    ]
    fig.legend(
        handles=handles,
        fontsize=fontsize,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.07),
        ncols=n_windows,
        borderaxespad=0,
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.95)

    if savepath is not None:
        fname = f"barplot_combined_{datestr}.{ending}" if datestr else f"barplot_combined.{ending}"
        fig.savefig(out_dir / fname, bbox_inches="tight")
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

    METHOD_STYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    METHOD_WIDTHS = [2.0, 2.0, 2.0, 2.5, 2.0]
    WINDOW_ALPHAS = [1.0, 0.6]  # long window opak, short window etwas transparenter

    if savepath is not None:
        out_dir = savepath / "lineplots"
        out_dir.mkdir(parents=True, exist_ok=True)

    if windows is None or methods is None:
        raise ValueError("Bitte windows und methods übergeben.")

    n_windows = len(windows)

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
                color     = get_color(method, window),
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

    # Legende: Farbe = Method+Window, Linienstil = Methode
    window_handles = [
        plt.Line2D([0], [0], color=get_color(method, window),
                   linewidth=2, alpha=WINDOW_ALPHAS[j], label=f"{method} {window}")
        for i, method in enumerate(methods)
        for j, window in enumerate(windows)
    ]
    method_handles = [
        plt.Line2D([0], [0], color="gray",
                   linestyle=METHOD_STYLES[i], linewidth=METHOD_WIDTHS[i],
                   label=method)
        for i, method in enumerate(methods)
    ]
    leg1 = ax.legend(handles=window_handles, title="Dataset",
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

subset_date = None  # z.B. "2025-08-23" um auf einen Tag zu begrenzen

# storage für data und labels
ds_all = []
labels = []

# output directory
savepath = Path(r"D:\HEFEXIII\plots\tower\sensitivity_testing_fluxes\all_data")

# Daten einlesen
for method in METHOD_ABBREVS:
    for window in WINDOWS:
        folder = folder_map[window]
        ds = load_flux_data(
            folder          = folder,
            method_abbrev   = method,
            window          = window,
            date_str        = DATE_STR,
            subset_date     = subset_date,
            apply_stat_mask = True,
        )
        ds_all.append(ds)
        labels.append(f"{method}_{window}")

# Variablen und Einheiten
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

# Höhen
HEIGHTS_ALL     = [0.5, 1.0]
HEIGHTS_LONG    = [3.0, 5.0, 8.5]

# Mittelwerte schreiben
write_flux_summary(
    data_list     = ds_all,
    method_labels = labels,
    var_to_avg    = var_to_avg,
    output_path   = output_path,
)

# Stationaritäts-Flagging ausgeben
df_flags = flag_fraction(ds_all, labels, threshold=30.0)
pd.set_option("display.max_rows", 200)
print(df_flags.to_string(index=False))

# Mittelwerte für Barplot berechnen
averages = prepare_flux_averages(
    ds_all                   = ds_all,
    methods                  = METHOD_ABBREVS,
    windows                  = WINDOWS,
    var_to_avg               = var_to_avg,
    heights_all_windows      = HEIGHTS_ALL,
    heights_long_window_only = HEIGHTS_LONG,
)

# Barplot
plot_flux_bars(
    averages                 = averages,
    methods                  = METHOD_ABBREVS,
    windows                  = WINDOWS,
    method_labels            = METHOD_LABELS,
    var_to_avg               = var_to_avg,
    units_dict               = units_dict,
    heights_all_windows      = HEIGHTS_ALL,
    heights_long_window_only = HEIGHTS_LONG,
    var_labels               = var_labels,
    datestr                  = DATE_STR or "",
    savepath                 = savepath,
    fontsize                 = 20,
    ending                   = "pdf"
)

# Lineplots
day_str = DATE_STR if DATE_STR is not None else "2025-08-28"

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
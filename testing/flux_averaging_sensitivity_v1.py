# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 17:38:17 2026

@author: leopo
"""

#%% packages
import xarray as xr
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
import os

#%%read data
folderL1 = Path(r"D:\HEFEXIII\Tower\CR3000_l1")
folderL2 = Path(r"D:\HEFEXIII\Tower\L2")
folderL3 = Path(r"D:\HEFEXIII\Tower\L3\no_sectorwise")
folder_turbulence30min = Path(r"D:\HEFEXIII\Tower\turbulence_processed\30min_avg")
folder_turbulence1min = Path(r"D:\HEFEXIII\Tower\turbulence_processed\1min_avg")

#tower L2 data
ds_tower_1h = xr.open_dataset(folderL2 / r"tower_1h.nc")
ds_tower_10min = xr.open_dataset(folderL2 / r"tower_10min.nc")

# ---- Planar Fit ----
#flux data 30 min - Planar Fit
ds_PF_30 = xr.open_dataset(folder_turbulence30min / r"fluxes_30min_PF_secwise_2025-08-20.nc")
ds_PFsmart_30 = xr.open_dataset(folder_turbulence30min / r"fluxes_30min_smart_PF_secwise_2025-08-20.nc")

#correct for actually missing data
ds_PF_30 = ds_PF_30.where(ds_PF_30["meanU"] != 0)
ds_PFsmart_30 = ds_PFsmart_30.where(ds_PFsmart_30["meanU"] != 0)

#%%flux data 1 min - Planar Fit
ds_PF_1 = xr.open_dataset(folder_turbulence1min / r"fluxes_1min_PF_secwise_2025-08-20.nc")
ds_PFsmart_1 = xr.open_dataset(folder_turbulence1min / r"fluxes_1min_smart_PF_secwise_2025-08-20.nc")

#correct for actually missing data
ds_PF_1 = ds_PF_1.where(ds_PF_1["meanU"] != 0)
#ds_PFsmart_1 = ds_PFsmart_1.where(ds_PFsmart_1["meanU"] != 0)


# %%---- Double Rotation ----
#flux data 30 min - Double Rotation
ds_DR_30 = xr.open_dataset(folder_turbulence30min / r"fluxes_30min_DR_2025-08-20.nc")
ds_DRsmart_30 = xr.open_dataset(folder_turbulence30min / r"fluxes_30min_smart_DR_2025-08-20.nc")

#correct for actually missing data
ds_DR_30 = ds_DR_30.where(ds_DR_30["meanU"] != 0)
ds_DRsmart_30 = ds_DRsmart_30.where(ds_DRsmart_30["meanU"] != 0)

#flux data 1 min - Double Rotation
ds_DR_1 = xr.open_dataset(folder_turbulence1min / r"fluxes_1min_DR_2025-08-20.nc")
ds_DRsmart_1 = xr.open_dataset(folder_turbulence1min / r"fluxes_1min_smart_DR_2025-08-20.nc")

#correct for actually missing data
ds_DR_1 = ds_DR_1.where(ds_DR_1["meanU"] != 0)
ds_DRsmart_1 = ds_DRsmart_1.where(ds_DRsmart_1["meanU"] != 0)


#%% merge smartflux and metek data
# ---- planar fit ----
#ds_PF_1 = xr.merge([ds_PF_1, ds_PFsmart_1], join = "outer")
ds_PF_30 = xr.merge([ds_PF_30, ds_PFsmart_30], join = "outer")

#%% ---- double rotation ----
ds_DR_1 = xr.merge([ds_DR_1, ds_DRsmart_1], join = "outer")
ds_DR_30 = xr.merge([ds_DR_30, ds_DRsmart_30], join = "outer")

#%%  mean and median of important turbulence variables
var_to_avg = ["H", "uw", "tke", "LE_corr"]
method_list = ["PF_30min"]#"PF_1min", "DR_1min", "DR_30min"]
data_list = [ds_PF_30]#ds_PF_1, ds_DR_1, ds_DR_30]

output_path = Path(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\testing\flux_comparison_2008.txt")

with open(output_path, "w") as f_out:

    for ds_flux, method in zip(data_list, method_list):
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

            # iterate over heights if present, otherwise write scalar
            if "heights" in avg.dims:
                for h in avg.heights.values:
                    avg_val    = float(avg.sel(heights=h).values)
                    median_val = float(median.sel(heights=h).values)
                    f_out.write(f"    height {h:>5}:  mean = {avg_val:>10.4f}  |  median = {median_val:>10.4f}\n")
            else:
                avg_val    = float(avg.values)
                median_val = float(median.values)
                f_out.write(f"    mean = {avg_val:>10.4f}  |  median = {median_val:>10.4f}\n")

        f_out.write("\n")

print(f"Summary written to {output_path}")



#%% bar diagram for comparison of 4 datasets
#var_to_avg = ["H", "uw", "tke"]
#units_dict = {"H": "W m$^{-2}$", "uw": "m$^2$ s$^{-2}$", "tke": "m$^2$ s$^{-2}$"}
var_to_avg = ["H", "uw", "tke", "LE_corr"]
units_dict = {"H": "W m$^{-2}$", "uw": "m$^2$ s$^{-2}$", "tke": "m$^2$ s$^{-2}$", "LE_corr": "W m$^{-2}$"}

method_list   = ["PF_30min"]#"PF_1min", "DR_1min", "DR_30min"]
data_list     = [ds_PF_30]#ds_PF_1,  ds_DR_1,   ds_DR_30]

# --- compute averages ---
avg_data = {var: [] for var in var_to_avg}

for ds_flux in data_list:
    for var in var_to_avg:
        valid_times = ds_flux[var].notnull().all(dim="heights")

        if var == "LE_corr":
            avg = ds_flux[var].mean(dim="time", skipna = True)
        else:
            avg = ds_flux[var].where(valid_times).mean(dim="time", skipna = True)

        avg_data[var].append(avg)

# --- bar plots ---
n_datasets = len(method_list)
bar_width   = 0.2
offsets     = np.linspace(-(n_datasets - 1) / 2,
                           (n_datasets - 1) / 2,
                           n_datasets) * bar_width

colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]  # one per method
datestr = str(data_list[0]["time"].values[0])[:10]
ending = "png"

for var in var_to_avg:
    heights   = avg_data[var][0]["heights"].values
    n_heights = len(heights)
    x         = np.arange(n_heights)

    fig, ax = plt.subplots(figsize=(max(8, n_heights * 2), 6))

    for i, (avg, label, color) in enumerate(zip(avg_data[var], method_list, colors)):
        values = avg.values

        bars = ax.bar(x + offsets[i], values, width=bar_width,
                      label=label, color=color, alpha=0.85)

        # value labels above/below each bar
        for bar, val in zip(bars, values):
            if np.isfinite(val):
                va     = "bottom" if val >= 0 else "top"
                y_pos  = bar.get_height() + bar.get_height() * 0.02 if val >= 0 \
                         else bar.get_height() - abs(bar.get_height()) * 0.02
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
    #plt.savefig(fr"D:\HEFEXIII\plots\tower\sensitivity_testing_fluxes\{var}_{datestr}_PFsecwise.{ending}")
    plt.show()
    
    
#%% line plots
colors     = {"PF": "#0072B2", "DR": "#D55E00"}  # colorblind-safe blue & orange-red
linestyles = {"1min": "-",  "30min": "--"}
linewidths = {"1min": 1,  "30min": 2.0}
alphas     = {"1min": 0.4,  "30min": 1.0}
zorders    = {"1min": 1,    "30min": 2}

for var in var_to_avg:
    heights = data_list[0][var]["heights"].values if "heights" in data_list[0][var].dims \
              else [None]

    for height in heights:
        fig, ax = plt.subplots(figsize=(12, 4))

        for ds_flux, label in zip(data_list, method_list):
            if var in ds_flux.data_vars:
                method, averaging = label.split("_")
                color     = colors[method]
                linestyle = linestyles[averaging]
                linewidth = linewidths[averaging]
                alpha     = alphas[averaging]
                zorder    = zorders[averaging]

                if height is not None:
                    ts = ds_flux[var].sel(heights=height)
                else:
                    ts = ds_flux[var]
                ax.plot(ds_flux["time"].values, ts.values,
                        label=label, color=color, linestyle=linestyle,
                        linewidth=linewidth, alpha=alpha, zorder=zorder)

        ax.set_xlabel("Time (UTC)", fontsize=12)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H"))
        fig.autofmt_xdate(rotation=45)
        ax.set_ylabel(f"{var} ({units_dict[var]})", fontsize=12)
        title_height = f" at {height} m" if height is not None else ""
        ax.set_title(f"{var}{title_height} — method comparison", fontsize=13)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.legend(fontsize=10)
        ax.tick_params(axis="both", labelsize=11)
        plt.tight_layout()
        height_str = f"_{height}m" if height is not None else ""
        #plt.savefig(fr"D:\HEFEXIII\plots\tower\sensitivity_testing_fluxes\{var}{height_str}_{datestr}_PFsecwise.{ending}")
        plt.show()

#%%
def plot_variable_comparison(
    ds_list,
    var,
    height,
    day_str,
    labels=None,
    units_dict=None,
    savepath=None,
):
    """
    Plottet eine Variable für einen bestimmten Tag und eine bestimmte Höhe
    aus einer beliebigen Anzahl von Datensätzen als Linienplot.

    Parameters
    ----------
    ds_list    : list of xr.Dataset
    var        : str   – Variablenname, z.B. "H"
    height     : float – Höhenwert, z.B. 10.0
    day_str    : str   – Tag als String, z.B. "2025-08-15"
    labels     : list of str, optional – Beschriftungen für die Legende.
                 Wenn None, werden "Dataset 1", "Dataset 2", ... verwendet.
    units_dict : dict, optional – Einheiten je Variable, z.B. {"H": "W m$^{-2}$"}.
                 Wenn None, wird nur der Variablenname als y-Achsenbeschriftung verwendet.
    savepath   : Path or None
    """
    if labels is None:
        labels = [f"Dataset {i+1}" for i in range(len(ds_list))]

    if len(labels) != len(ds_list):
        raise ValueError(f"labels has {len(labels)} entries but ds_list has {len(ds_list)}.")

    day_start = pd.Timestamp(day_str)
    day_end   = day_start + pd.Timedelta(days=1)

    unit_str  = f" ({units_dict[var]})" if (units_dict and var in units_dict) else ""

    fig, ax = plt.subplots(figsize=(12, 5))

    for ds, label in zip(ds_list, labels):
        da     = ds[var].sel(heights=height, method="nearest")
        da_day = da.sel(time=slice(day_start, day_end))
        ax.plot(da_day["time"].values, da_day.values, label=label, linewidth=1.5)

    ax.set_xlabel("Time (UTC)", fontsize=12)
    ax.set_ylabel(f"{var}{unit_str}", fontsize=12)
    ax.set_title(f"{var}  |  height = {height} m  |  {day_str}", fontsize=13)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.tick_params(axis="both", labelsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    fig.autofmt_xdate()
    plt.tight_layout()

    if savepath is not None:
        plt.savefig(savepath / f"{var}_{height}_{day_str}.png")
    else:
        plt.show()   
        
        
#%% call lineplot comp
plot_variable_comparison(
    ds_list = [ds_PF_1, ds_PF_30, ds_DR_1, ds_DR_30],
    var     = "H",
    height  = 0.5,
    day_str = "2025-08-28",
    labels  = ["PF 1min", "PF 30min", "DR 1min", "DR 30min"],
    units_dict = units_dict,  # das dict von vorhin
    #savepath = Path(r"D:\HEFEXIII\plots\tower\sensitivity_testing_fluxes"),
)



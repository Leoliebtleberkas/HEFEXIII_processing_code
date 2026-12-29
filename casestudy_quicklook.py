# -*- coding: utf-8 -*-
"""
Created on Tue Dec 22 22:03:22 2026

@author: leopo
"""

import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path 
import os 
import re
from matplotlib import pyplot as plt
#%% read data
filepath = Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files_windowmean")


ds = xr.open_dataset(filepath / r"metek_L3_20Hz_30min_2025-08-09.nc")
ds_smart = xr.open_dataset(filepath / r"smartflux_L3_20Hz_30min_2025-08-09.nc")

#%% testplot

ds["w"].plot.line(x = "time")

#%%
datasets = {"metek": ds, "smartflux": ds_smart}

# 30-min-Mittel von w je Höhe
w_30min = {name: d["w"].resample(time="30min").mean() for name, d in datasets.items()}

fig, axes = plt.subplots(len(w_30min), 1, figsize=(10, 7), sharex=True, sharey=True)

for ax, (name, w) in zip(axes, w_30min.items()):
    for h in w.heights.values:
        w.sel(heights=h).plot(ax=ax, label=f"{h} m")
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_title(name)
    ax.set_xlabel("")
    ax.set_ylabel(r"$\overline{w}$ (m s$^{-1}$)")
    ax.legend(title="Höhe", ncol=4, fontsize=8)
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Zeit")
plt.tight_layout()
plt.show()


#%% checking lidar
folder = Path(r"D:\HEFEXIII\Streamline\streamline_windranger_comb")
ds_lidar  = xr.open_dataset(folder / r"lidar_36m_10min.nc")

#subset lowest 1000 m 
ds_lidar = ds_lidar.sel(alt = slice(None, 4000), 
                        time = slice("2025-08-09 11:00", "2025-08-10 15:00"))

#%% w mean
ds_lidar["w"].mean(dim = "time")

#%% plot
# 100-m-Intervalle: 2700-2800, 2800-2900, ..., 3900-4000 m
bins = np.arange(np.floor(ds_lidar.alt.min().item() / 100) * 100,
                 ds_lidar.alt.max().item() + 100, 100)
centers = bins[:-1] + 50

w_100m = (ds_lidar["w"]
          .groupby_bins("alt", bins, labels=centers, right=False)
          .mean("alt")
          .rename(alt_bins="alt_center")
          .transpose("time", "alt_center"))

# ein Panel pro Höhenintervall, oberstes Intervall oben
n = w_100m.sizes["alt_center"]
fig, axes = plt.subplots(n, 1, figsize=(10, 1.3 * n), sharex=True, sharey=True)

for ax, z in zip(axes, w_100m.alt_center.values[::-1]):
    ax.plot(w_100m.time, w_100m.sel(alt_center=z), linewidth=1)
    ax.axhline(0, color="k", linewidth=0.6)
    ax.set_title(f"{z - 50:.0f}-{z + 50:.0f} m", loc="left", fontsize=9)
    ax.grid(alpha=0.3)
    
#%% 100 m means of w during case study events
periods = {
    "09.08. 12-15 UTC": slice("2025-08-09T12:00", "2025-08-09T15:00"),
    "10.08. 03-15 UTC": slice("2025-08-10T03:00", "2025-08-10T15:00"),
}

w_mean = xr.concat(
    [w_100m.sel(time=s).mean("time") for s in periods.values()],
    dim=pd.Index(list(periods), name="period"),
)

print(w_mean.to_pandas().T.round(3))   # Zeilen: Höhe, Spalten: Zeitraum

# Profile plotten
fig, ax = plt.subplots(figsize=(5, 6))
w_mean.plot.line(y="alt_center", hue="period", ax=ax, marker="o")
ax.axvline(0, color="k", linewidth=0.8)
ax.set_xlabel(r"mittleres $w$ (m s$^{-1}$)")
ax.set_ylabel("Höhe (m)")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
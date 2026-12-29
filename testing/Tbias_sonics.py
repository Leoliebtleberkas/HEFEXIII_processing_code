# -*- coding: utf-8 -*-
"""
Created on Tue Dec 22 18:41:43 2026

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

#add dynamic sensible heat calculation
os.chdir(Path(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\turbulence_postprocessing"))
from flux_correction_FUNCTIONS import add_dynamic_sensible_heat

#%%read data
folderL1 = Path(r"D:\HEFEXIII\Tower\CR3000_l1")
folderL2 = Path(r"D:\HEFEXIII\Tower\L2")
folderL3 = Path(r"D:\HEFEXIII\Tower\L3\no_sectorwise")
folder_turbulence30min = Path(r"D:\HEFEXIII\Tower\turbulence_processed\30min_avg")

#tower L2 data
ds_tower_1h = xr.open_dataset(folderL2 / r"tower_1h.nc")
ds_tower_10min = xr.open_dataset(folderL2 / r"tower_10min.nc")
ds_tower_30min = xr.open_dataset(folderL2 / r"tower_30min.nc")

#flux data
ds_flux20 = xr.open_dataset(folder_turbulence30min / r"fluxes_30min_PF_secwise.nc")
ds_fluxsmart = xr.open_dataset(folder_turbulence30min / r"fluxes_30min_smart_PF_secwise.nc")
#%%correct for actually missing data and duplicate timesteps and merge
ds_flux20 = ds_flux20.where(ds_flux20["meanU"] != 0)#.sel(
    #time=~ds_flux20.get_index("time").duplicated(keep = "last"))
ds_fluxsmart = ds_fluxsmart.where(ds_fluxsmart["meanU"] != 0)#.sel(
    #time=~ds_fluxsmart.get_index("time").duplicated(keep = "last"))

#merge fluxes and get mean/median of some variables
ds_flux = xr.merge([ds_flux20, ds_fluxsmart], join = "outer")

#%% differences between sonic temperature and normal temperature
T_diff = ds_tower_30min["Ts"] - ds_tower_30min["AirTC"]   # (time, heights)

mean_bias = T_diff.mean("time")
rmse = np.sqrt((T_diff**2).mean("time"))
medae = np.abs(T_diff).median("time")
mad = np.abs(T_diff - T_diff.median("time")).median("time")

stats = xr.Dataset({
    "mean_bias": mean_bias,
    "rmse": rmse,
    "medae": medae,
    "mad": mad,
    "n": T_diff.count("time"),   # gültige Zeitschritte je Höhe
})

print(stats.to_dataframe())

#%% plot
T_diff.plot.line(x = "time")

#%%
import matplotlib.pyplot as plt

tod = (T_diff.time.dt.hour + T_diff.time.dt.minute / 60).rename("time_of_day")
diurnal = T_diff.groupby(tod).mean("time")   # (time_of_day, heights)

fig, ax = plt.subplots(figsize=(8, 4))
diurnal.plot.line(x="time_of_day", ax=ax)
ax.axhline(0, color="k", linewidth=0.8)
ax.set_xlabel("Tageszeit (h)")
ax.set_ylabel("Ts - AirTC (°C)")
ax.set_xticks(range(0, 25, 3))
ax.set_xlim(0, 24)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

    
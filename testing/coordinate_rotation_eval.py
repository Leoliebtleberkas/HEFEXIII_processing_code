# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 15:57:27 2026

@author: leopo
"""

import xarray as xr
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
from metpy.calc import wind_direction
from metpy.units import units

#%% read data
folder_L2 = Path(r"D:\HEFEXIII\Tower\L2")
folder_L3 = Path(r"D:\HEFEXIII\Tower\L3\no_sectorwise")

ds_L3 = xr.open_dataset(folder_L3 / r"metek_L3_20Hz.nc")
ds_L3_smart = xr.open_dataset(folder_L3 / r"metek_L3_20Hz_smartflux.nc")

ds_wind = xr.merge([ds_L3[["u", "v", "w"]], ds_L3_smart[["u", "v", "w"]]],
                   join = "outer")
#%%
ds_L2 = xr.open_dataset(folder_L2 / r"metek_L2_20Hz.nc")
ds_L2_smart = xr.open_dataset(folder_L2 / r"metek_L2_20Hz_smartflux.nc")

ds_wind2 = xr.merge([ds_L2[["u", "v", "w"]], ds_L2_smart[["u", "v", "w"]]],
                   join = "outer")

#%% ---- PLOTS ----

#circular scatter plot wind
levels = [-5,-4,-3,-2,-1,0,1,2,3,4,5]#[-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]
def plot_wind_circ(
        velocity, direction, title, levels = levels,
        label = "w", figsize = (8,8), fontsize = 12
):
    
    #0 line
    dir_0 = np.arange(0, 360, 1)
    spd_0 = dir_0 * 0
    
    #figure object
    fig, ax = plt.subplots(figsize = figsize, subplot_kw = {"projection": "polar"})
    
    #actual plot
    ax.scatter(direction, velocity, s = 0.1)
    #ax.plot(dir_0, spd_0, color = "r", linewidth = 0.5)
    
    #settings
    ax.set_rticks(levels)
    ax.set_rlabel_position(-22.5)
    ax.grid(True)
    
    #title label etc
    ax.set_title(title)
    
    plt.show()
   
#%%   
ds_wind["wdir"] = wind_direction(ds_wind["u"]*units("m/s"),
                                 ds_wind["v"]*units("m/s"))
#%%
ds_wind2["wdir"] = wind_direction(ds_wind2["u"]*units("m/s"),
                                  ds_wind2["v"]*units("m/s"))

#%% averages, median and statistics
#averages 
print("--- AVERAGES ---")
print(ds_wind["w"].mean(dim = "time"))
#median
print("---MEDIAN---")
print(ds_wind["w"].median(dim = "time"))

#skewness??

#%% testing
ds_sub = ds_wind.sel(time = slice("2025-08-08", "2025-08-29"))
var = "w"

for h in ds_sub.heights:
    plot_wind_circ(ds_sub[var].sel(heights = h), ds_sub["wdir"].sel(heights = h),
                   title = f"{var}, {h.values} m")


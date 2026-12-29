# -*- coding: utf-8 -*-
"""
Created on Fri Dec 25 09:35:42 2026

@author: leopo
"""

import xarray as xr
import pandas as pd 
import numpy as np
from pathlib import Path
from metpy.calc import wind_components
from metpy.units import units

#%% read data
hefex2 = Path(r"C:\Users\leopo\PhD\glacier_space\data\HEFEX2\detrend")

ds_hefex2 = xr.open_dataset(hefex2 / r"HEFEX2023_T275_DetrendDR_30min.nc")

#%% funciton for calculating dc
def calc_dc(
        u, v, wspeed = None
):
    #vector averaged wind speed
    vector_average = np.sqrt(u.mean(dim = "time")**2 + v.mean(dim = "time")**2)
    #absolute wind speed average
    if wspeed is not None:
        absolute_average = wspeed.mean(dim = "time")
    else:
        absolute_average = np.sqrt(u**2 + v**2).mean(dim = "time")
    
    #dc rounded to two decimals
    dc = np.round(vector_average / absolute_average, decimals=2)
    
    return dc

#%% calculate wind components and dc
u, v = wind_components(ds_hefex2["wspd"] * units("m/s"), ds_hefex2["dir"]*units("degree"))

#30min
dc = calc_dc(u, v, ds_hefex2["wspd"])
print(dc)

#%% without storm
# 28.08.2023 00:00 bis 30.08.2023 23:59 ausschließen
exclude = (
    (ds_hefex2["time"] >= np.datetime64("2023-08-24")) &
    (ds_hefex2["time"] < np.datetime64("2023-08-31"))
)
ds_hefex2_filtered = ds_hefex2.sel(time=~exclude)

u, v = wind_components(
    ds_hefex2_filtered["wspd"] * units("m/s"),
    ds_hefex2_filtered["dir"] * units("degree"),
)

#30min
dc = calc_dc(u, v, ds_hefex2_filtered["wspd"])
print(dc)

#%% plot
from matplotlib import pyplot as plt

fig, axs = plt.subplots(nrows = 2)

axs[0].plot(ds_hefex2.time, ds_hefex2.sel(height = 1).wspd)
axs[1].scatter(ds_hefex2.time, ds_hefex2.sel(height = 1)["dir"])
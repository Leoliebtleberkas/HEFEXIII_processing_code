# -*- coding: utf-8 -*-
"""
Created on Tue Sep  1 19:06:41 2026

@author: leopo
"""

import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt
 
import os
os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\UAV")

from UAV_plots import *
#from UAV_cleaning_func import bin_uav_profiles

#%% read data
folder_UAV = Path(r"D:\HEFEXIII\UAV\l4")

ds = xr.open_dataset(folder_UAV / r"UAV_all_locations_clean.nc")

#%% simple overview plots

#reduce to centerline locations
locs_all = ["Q255", "Q257", "Q267", "Q272", "Q285", "Q293", "Q309", "F309"]
locs = ["Q255", "Q257", "Q267", "Q272", "Q309", "F309"]
ds_center = ds.sel(location = locs)

#%% pre-processing before plots

def recompute_wind_direction(ds, u_var="u", v_var="v"):
    """
    Recomputes wind direction from binned u and v components.
    Result is in meteorological convention (direction FROM, 0–360°).
    
    Parameters
    ----------
    ds_binned : xr.Dataset
        Binned dataset containing u and v wind components
    u_var, v_var : str
        Names of the zonal and meridional wind component variables
    
    Returns
    -------
    xr.Dataset
        Input dataset with 'dir' variable added
    """
    
    u = ds[u_var]
    v = ds[v_var]
    
    # Meteorological convention: direction the wind is coming FROM
    # math angle → met angle: (270 - deg) % 360
    wind_dir = (np.degrees(np.arctan2(u, v)) + 180) % 360

    ds["dir"] = xr.DataArray(
        wind_dir.values,
        dims=ds[u_var].dims,
        coords=ds[u_var].coords,
        attrs={"units": "degrees", "long_name": "Wind direction (from, meteorological)"},
    )
    
    return ds_binned


#%% Q309 has missing agl values --> calculate with lowest alt value, where we have no NaN data
loc = "Q309"
ds_q309 = ds_center.sel(location=loc)  # shape: (time: 43, alt: 946)

# Maske über alle Zeiten und Variablen: True wo mindestens eine Messung gültig
data_vars = ["p", "qv", "rh", "temp", "theta", "u", "v", "spd", "dir"]
valid_mask = np.zeros(ds_q309.dims["alt"], dtype=bool)
for var in data_vars:
    # any() über time-Dimension → shape (alt,)
    valid_mask |= np.isfinite(ds_q309[var].values).any(axis=0)

# unterster alt-Wert mit gültigen Daten
alt_vals = ds_q309.alt.values
alt_min = alt_vals[valid_mask].min()

# agl für alle Zeitschritte gleichzeitig zuweisen
ds_center["agl"].loc[dict(location=loc)] = alt_vals - 3090#alt_min

#%%
cmap = plt.get_cmap("viridis_r")
colors = cmap(np.linspace(0.05, 0.95, len(ds_center.location))) #-1 for casestuy because Q309 and F309 get same
color_list = list(colors)
#color_list.append(color_list[-1])

#colors
color_dict = {}
for i,loc in enumerate(ds_center.location):
    color_dict[str(loc.values)] = color_list[i]
    
#markers for direction
marker_dict = {loc: m for loc, m in zip(color_dict.keys(), 
               ["o", "s", "^", "D", "v", "P", "*", "X"])}
    
var_dict  = {"spd": "wind speed (m/s)", "dir": "wind dir (°)",
             "temp": "T (°C)", "qv": "q (g/kg)"}
xlim_dict = {"spd": None, "dir": 360, "temp": None, "qv": None}

# bin_dict: welche Variablen gebinnt werden und mit welcher Intervallgröße
# dir wird automatisch aus gebinnten u/v berechnet
bin_dict  = {"spd": 5, "dir": None, "temp": None, "qv": None}

file_format = "pdf"

#time subset for paper
paper_times = ["2025-08-09 03:00", "2025-08-10 03:00"]

for time in paper_times:
    ds_sel    = ds_center.sel(time=time)
    time_str = time
    save_str = time.replace(" ", "_")[:-3]
    #time_str  = pd.Timestamp(time.values).strftime("%d-%m-%Y %H:%M")
    #save_str  = pd.Timestamp(time.values).strftime("%d-%m-%Y_%H%M")
    output_folder = Path(r"D:\HEFEXIII\plots\UAV\profiles\centerline\bin")
    output_path   = output_folder / fr"UAV_{save_str}.{file_format}"

    plot_uav_profiles_bin(ds_sel, var_dict, color_dict, marker_dict,
                      output_path=output_path,
                      figsize=(14, 5), ncols=4, nrows=1,
                      xlim_dict=xlim_dict, bin_dict=bin_dict)
    
    #plot_uav_profiles_bin(ds_sel, var_dict, color_dict,
    #                  output_path = output_path,
    #                  figsize=(14, 5), ncols=4, nrows=1,
    #                  agl=True, xlim_dict=xlim_dict, bin_dict=bin_dict)
    


#%% use of old function if needed    
var_dict = {"spd":"wind speed [m/s]", "dir":"wind dir. [°]", "temp":"T [°C]", "qv": "q [g/kg]"}
xlim_dict = {"spd": None, "dir":360, "temp": None, "qv": None}

file_format = "png"

#call
for time in ds_center.time:
    ds_sel = ds_center.sel(time = time)
    time_str = pd.Timestamp(time.values).strftime("%d-%m-%Y %H:%M")
    save_str = pd.Timestamp(time.values).strftime("%d-%m-%Y_%H%M")
    output_folder = Path(r"D:\HEFEXIII\plots\UAV\profiles\centerline")
    output_path = output_folder / f"UAV_{save_str}.{file_format}"
    
    #call function
    plot_uav_profiles(ds_sel, var_dict, color_dict, output_path = output_path,
                      figsize = (14,5),
                      ncols = 4, nrows = 1, agl = True)
    

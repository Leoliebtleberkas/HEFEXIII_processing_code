# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 19:46:58 2026

@author: leopo

Assembles the HEFEX III tower L2 dataset (version 2) from:

  1. Metek 3D sonics (20 Hz)

  2. Gill 2D sonics (1 s)
  3. CS Hygrovue 5 s temperature/RH 

Then all three are merged and resampled to 10 min, 30 min and 1 h averages,
including horizontal wind speed (Wspd) and wind direction (Wdir) for every
wind sensor.
"""

from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd
import os

os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\tower")
from coordinate_rotation_xr_functions import (correct_roll_pitch, clean_compass_return_mean,
                                              correct_zaxis, correct_yaxis,
                                              correct_xaxis, calc_wdir,calc_wspeed)

os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\helper_functions")
from quality_control import threshold_correction

from metpy.calc import wind_direction, wind_speed
from metpy.units import units
from metpy.calc import (mixing_ratio, specific_humidity_from_mixing_ratio, 
                        relative_humidity_from_specific_humidity)

#%% read data
path_qc_daily  = Path(r"D:\HEFEXIII\Tower\L2\daily_files_qc")
path_l1        = Path(r"D:\HEFEXIII\Tower\CR3000_l1")
path_l2_out    = Path(r"D:\HEFEXIII\Tower\L2")


#%% load quality controlled 3D sonic data (see coordinate_rotation_xr_main_DAILY)
# --> wind data is already in horizontal, north-facing coordinate system

metek_files      = sorted(path_qc_daily.glob("metek_L2_20Hz_*.nc"))
smartflux_files  = sorted(path_qc_daily.glob("metek_L2_20Hz_smartflux_*.nc"))

# skip spike files
metek_files     = [f for f in metek_files     if ("_spikes" not in f.name) and
                                                 ("_smartflux" not in f.name)]
smartflux_files = [f for f in smartflux_files if "_spikes" not in f.name]

if not metek_files:
    raise FileNotFoundError(f"No metek QC daily files found in {path_qc_daily}")
if not smartflux_files:
    raise FileNotFoundError(f"No smartflux QC daily files found in {path_qc_daily}")
   
metek_3D = xr.open_mfdataset(metek_files, combine = "by_coords").compute()
smartflux_3D = xr.open_mfdataset(smartflux_files, combine = "by_coords").compute()

#%% load gill 2D and hygrovue data
gill_1s = xr.open_dataset(path_l1 / "gill_L1_1s_orig.nc")

# fill compass gaps
gill_1s["Compass"] = gill_1s["Compass"].ffill(dim="time").bfill(dim="time")

# add a zero w-component so the rotation functions can be reused
gill_1s["w"] = xr.DataArray(data=np.zeros(gill_1s["u"].shape),
                            dims=gill_1s["u"].dims,coords=gill_1s["u"].coords)

# coordinate rotation gill wind data
# z-axis / compass rotation --> north facing coordinate system
gill_1s["u"], gill_1s["v"] = correct_zaxis(gill_1s["u"], gill_1s["v"],
                                           gill_1s["Compass"])

#in theory we could correct tilt and therefore remove w which went into u and v...
# y-axis tilt (Roll proxy = Ytilt)
#gill_1s["u"], gill_1s["w"] = correct_yaxis(gill_1s["u"], gill_1s["w"],
#                                           gill_1s["Ytilt"])
# x-axis tilt (Pitch proxy = Xtilt)
#gill_1s["v"], gill_1s["w"] = correct_xaxis(gill_1s["v"], gill_1s["w"], 
#                                           gill_1s["Xtilt"])

# drop artificial w again (Gill is 2D)
gill_1s = gill_1s.drop_vars("w")

# ---- hygrovue ----
hyg_file_5s_res = path_l1 / "hygrovue_L1_5s_orig.nc"
ds_hyg = xr.open_dataset(hyg_file_5s_res)

#replace hygrovue 9 m height by 8.5 if existing
if "heights" in ds_hyg.coords and 9.0 in ds_hyg.coords["heights"].values:
    ds_hyg = ds_hyg.assign_coords(
        heights=ds_hyg.coords["heights"].where(
            ds_hyg.coords["heights"] != 9.0, other=8.5
        )
    )

#%% helper functions
# add wind speed and direction to data
def add_wind_stats(
    ds
):
    """Add horizontal wind speed and meteorological wind direction."""
    ds["Wspd"] = wind_speed(
        ds["u"] * units("m/s"),
        ds["v"] * units("m/s"),
    ).metpy.dequantify()
    ds["Wdir"] = wind_direction(
        ds["u"] * units("m/s"),
        ds["v"] * units("m/s"),
    ).metpy.dequantify()
    return ds

def threshold_correction_gill(
    ds
):
    """
    Physical threshols for gill 2D wind data. 
    Use the same as for the metek 3D data

    Parameters
    ----------
    ds : xr.Dataset
        datset containing u and v component

    Returns
    -------
    ds : xr.Dataset
        same dataset with threshold corrected u and v.

    """
    wspeed = np.sqrt(ds["u"] ** 2 + ds["v"] ** 2)
    mask_horwind = wspeed < 30
    ds["u"] = ds["u"].where(mask_horwind)
    ds["v"] = ds["v"].where(mask_horwind)
    return ds



# threshold correction hyrovue
def threshold_correction_hygrovue(
    ds
):
    """
    Physical threshold control for Hygrovue temperature / RH data.
    Thresholds are adapted to the HEFEX III glacier environment.

    Keeps:
      AirTC  :  -30 … +20 °C  (campaign mean ± 20 K applied afterwards)
      RH     :    0 … 100 %   (we dont allow slight super-saturation from sensor noise)
    """
    if "AirTC" in ds.data_vars:
        mask_T = (ds["AirTC"] > -30) & (ds["AirTC"] < 20)
        ds["AirTC"] = ds["AirTC"].where(mask_T)
        Tmean = ds["AirTC"].mean(dim="time")
        ds["AirTC"] = ds["AirTC"].where(np.abs(ds["AirTC"] - Tmean) < 20)

    if "RH" in ds.data_vars:
        mask_RH = (ds["RH"] >= 0) & (ds["RH"] <= 100)
        ds["RH"] = ds["RH"].where(mask_RH)

    return ds

# rel. humidity calculation (for smartflux only)
def calc_hum(
        ds
):

    Rv = 461.5   #J/(kg*K)
    Rd = 287.15  #J/(kg*K)
    
    #water vapour pressure (Tair is in °C)
    if "e" not in ds.data_vars:
        ds["e"] = (ds["rho_v"] * 0.001 * Rv * (ds["Tair"]+273.15))
    #water vapour mixing ratio
    if "wv" not in ds.data_vars:
        ds["wv"] = mixing_ratio(ds["e"]*units.Pa, ds["p"]*units.hPa)
    #specific humidity
    if "q" not in ds.data_vars:
        ds["q"] = specific_humidity_from_mixing_ratio(
                                  ds["wv"]*units("kg/kg"))
    #relative humidity
    if "RH" not in ds.data_vars:
        ds["RH"] = relative_humidity_from_specific_humidity( 
                       ds["p"]*units("hPa"), 
                       ds["Tair"]*units("degC"),
                       ds["q"]) * 100
    #dry air density
    if "rho_d" not in ds.data_vars:
        numerator = (ds["p"]*100 - (ds["e"]))
        denominator = (Rd * (ds["Tair"]+273.15))
        ds["rho_d"] =  numerator/denominator  

    # dequantify
    ds = ds.metpy.dequantify()

    # drop the unneccessary variables
    ds = ds.drop_vars(["e", "wv"])
    
    return ds

#%% threshold corrections 
# (only to be 100% sure but actually no outliers were found)

#gill
gill_1s = threshold_correction_gill(gill_1s)

#hygrovues
ds_hyg = threshold_correction_hygrovue(ds_hyg)

#%% ---- 4. Resample all datasets, merge and calculate wind speed/dir. ----

#variables which can be dropped now
drop_vars = ["Compass", "Xtilt", "Ytilt", "Zorient", "Status",
                   "Pitch", "Roll", "Wspd", "Wdir", "Wdir_corr"]

ds_list = [metek_3D, smartflux_3D, gill_1s, ds_hyg]
for i,ds in enumerate(ds_list):
    
    drop = [var for var in drop_vars if var in ds.data_vars]
    ds_list[i] = ds.drop_vars(drop)
    
#back to single datasets
metek_3D, smartflux_3D, gill_1s, ds_hyg = ds_list


for window in ["10min", "30min", "1h"]:

    print(f"\nAssembling {window} dataset …")

    # --- resample datasets ---
    metek_avg = metek_3D.resample(time = window, label = "right", 
                                  closed = "right").mean()
    smartflux_avg = smartflux_3D.resample(time = window, label = "right", 
                                  closed = "right").mean()
    gill_avg = gill_1s.resample(time = window, label = "right", 
                                  closed = "right").mean()
    hyg_avg = ds_hyg.resample(time = window, label = "right", 
                                  closed = "right").mean()
   
    #  wind speed / direction from averaged u, v 
    metek_avg     = add_wind_stats(metek_avg)
    smartflux_avg = add_wind_stats(smartflux_avg)
    gill_avg      = add_wind_stats(gill_avg)
    
    # RH and other moisture variables for smartflux data
    smartflux_avg = calc_hum(smartflux_avg)


    # build a common time axis 
    all_times = xr.concat(
        [metek_avg.time, smartflux_avg.time, gill_avg.time, hyg_avg.time],
        dim="time",
    ).drop_duplicates(dim="time").sortby("time")

    # reindex to common time axis 
    metek_avg     = metek_avg.reindex(time=all_times)
    smartflux_avg = smartflux_avg.reindex(time=all_times)
    gill_avg      = gill_avg.reindex(time=all_times)
    hyg_avg       = hyg_avg.reindex(time=all_times)

    # merge
    ds_merged = xr.merge(
        [metek_avg, smartflux_avg, gill_avg, hyg_avg],
        join="outer")


    # save
    filename = f"tower_{window}_v2.nc"
    output_path = path_l2_out / filename
    ds_merged.to_netcdf(output_path)
    print(f"saved {filename}")
    

# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 13:53:48 2026

@author: leopo
"""

import xarray as xr
from pathlib import Path 
import re 
import os
os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\tower")
from coordinate_rotation_xr_functions import *

#%% read data
folder_L1 = Path(r"D:\HEFEXIII\Tower\CR3000_l1")
folder_L2 = Path(r"D:\HEFEXIII\Tower\L2\daily_files")

#L1 data
ds_L1 = xr.open_dataset(folder_L1 / r"metek_L1_20Hz_orig.nc")

#L2 data
# Date pattern
date_pattern = r"\d{4}-\d{2}-\d{2}"

file_pattern = f"metek_L2_20Hz_{date_pattern}.nc"

#windows = ["1min", "5min", "2h", "whole_data"]
windows = ["30min"]

matched_files = sorted(
    f for f in folder_L2.glob("metek_L2_20Hz*.nc")
    if re.fullmatch(file_pattern, f.name) and "_spikes" not in f.name
)

# combine to one dataset
ds_L2 = xr.open_mfdataset(
    matched_files,
    combine="by_coords",   
    parallel=False,         
).compute()

#gill
ds_gill = xr.open_dataset(folder_L1 / r"gill_L1_1s_orig.nc")

#%% rotate L1 data only with gill to have it north facing
#apply threshold correction to 3D sonic Roll and Pitch angle
ds_L1 = correct_roll_pitch(ds_L1, 
                        threshold_pitch=10,
                        threshold_roll=10)

#clean compass data from 2D sonics
comp_mean = clean_compass_return_mean(ds_gill)

#extend compass data to same timesteps as 3D sonic data
compass_highfreq = comp_mean.interp(time = ds_L1.time)
ds_L1["Compass"] = compass_highfreq

u,v = ds_L1["u"], ds_L1["v"]

#around z
u, v = correct_zaxis(u, v, ds_L1["Compass"])


#back in dataset
ds_L1["u"] = u
ds_L1["v"] = v
#%% calculate wind direction
ds_L2 = calc_wdir(ds_L2)
ds_L1 = calc_wdir(ds_L1)

#%% draw random samples of observations, all directions equally
def draw_random(ds, n_random, wdir_var="wdir", n_bins=36, random_state=None):
    """
    Draws a random sample from ds such that the wind direction distribution
    in the sample is approximately uniform across all directions (0–360°).

    Stratified sampling: the full 0–360° range is divided into equal bins,
    and n_random // n_bins samples are drawn from each bin. If a bin has
    fewer observations than required, all observations in that bin are taken.

    Parameters
    ----------
    ds           : xr.Dataset
        Input dataset. Must contain wdir_var along the time dimension.
    n_random     : int
        Total number of samples to draw (approximately, depending on bin fill).
    wdir_var     : str
        Name of the wind direction variable. Default "wdir".
    n_bins       : int
        Number of directional bins spanning 0–360°. Default 36 (= 10° bins).
    random_state : int or None
        Seed for reproducibility. Default None.

    Returns
    -------
    ds_sampled : xr.Dataset
        Sampled dataset, sorted by time.
    """
    rng = np.random.default_rng(random_state)

    n_per_bin = n_random // n_bins
    bin_edges = np.linspace(0, 360, n_bins + 1)

    wdir = ds[wdir_var].values
    # squeeze out any height dimension if present
    if wdir.ndim > 1:
        wdir = wdir.squeeze()

    selected_indices = []

    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = np.where((wdir >= low) & (wdir < high))[0]

        if len(in_bin) == 0:
            continue

        n_draw = min(n_per_bin, len(in_bin))
        chosen = rng.choice(in_bin, size=n_draw, replace=False)
        selected_indices.extend(chosen.tolist())

    selected_indices = sorted(selected_indices)
    ds_sampled = ds.isel(time=selected_indices)

    return ds_sampled

#%% draw sample
ds_L1_sub = ds_L1[["u", "v", "w", "wdir"]].sel(heights = 5)
ds_L2_sub = ds_L2[["u", "v", "w", "wdir"]].sel(heights = 5)

ds_sample_L1 = draw_random(ds_L1_sub, n_random = 100000)
ds_sample_L2 = draw_random(ds_L2_sub, n_random = 100000)


#%% circular plots
plot_wind_circ(ds_sample_L1["w"], ds_sample_L1["wdir"], title = "L1 w - 3 m, n = 100000")
plot_wind_circ(ds_sample_L2["w"], ds_sample_L2["wdir"], title = "L2 w - 3 m, n = 100000")

#%% normal plots
plot_sector_windcomponent(ds_sample_L1["w"], ds_sample_L1["wdir"], title = "L1 w - 5 m, n = 100000",
                          label = "w (m/s)")
plot_sector_windcomponent(ds_sample_L2["w"], ds_sample_L2["wdir"], title = "L2 w - 5 m, n = 100000",
                          label = "w (m/s)")
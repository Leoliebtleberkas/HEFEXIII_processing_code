# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 16:18:32 2025

@author: leopo
"""

import numpy as np
import xarray as xr
import pandas as pd
import os
from pathlib import Path
import warnings
from metpy.calc import (mixing_ratio, specific_humidity_from_mixing_ratio, 
                        relative_humidity_from_specific_humidity)
from metpy.units import units

os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\helper_functions")
from postprocess_plots import plot_despiking_corrections


#functions
def threshold_correction(
        ds, 
):
    
    #threshold adapted from Aubinet et al. 2012
    #|u| < 30 m/s
    #|w| < 5 m/s
    #|T - Tm| < 20 K , T_m monthly mean, here campaign mean
    
    #define masks
    #hor wind
    wspeed = np.sqrt(ds["u"]**2 + ds["v"]**2)
    mask_horwind = (wspeed < 30)
    #vertical wind
    mask_w = np.abs(ds["w"]) < 5
    #temperature
    mask_t = ds["Ts"] < 20
    
    #apply 
    ds["u"] = ds["u"].where(mask_horwind)
    ds["v"] = ds["v"].where(mask_horwind)
    ds["w"] = ds["w"].where(mask_w)
    ds["Ts"] = ds["Ts"].where(mask_t)
    #temperature average
    Tmean = ds["Ts"].mean(dim = "time")
    mask_t1 = np.abs(ds["Ts"] - Tmean) < 20
    ds["Ts"] = ds["Ts"].where(mask_t1)
    
    #specific humidity
    if "q" in ds.data_vars:
        mask_q = (ds["q"] < 0.015) & (ds["q"] > 0)
        ds["q"] = ds["q"].where(mask_q)
    #density moist air
    if "rho_v" in ds.data_vars:
        mask_rhov = (ds["rho_v"] < 8) & (ds["rho_v"] > 0)
        ds["rho_v"] = ds["rho_v"].where(mask_rhov)
    #pressure
    if "p" in ds.data_vars:
        mask_p = (ds["p"] > 700) & (ds["p"] < 800)
        ds["p"] = ds["p"].where(mask_p)
    #air temperature 
    if "Tair" in ds.data_vars:
        mask_Tair = ds["Tair"] < 20
        ds["Tair"] = ds["Tair"].where(mask_Tair)
        #temperature average
        Tmean = ds["Tair"].mean(dim = "time")
        mask_t1 = np.abs(ds["Tair"] - Tmean) < 20
        ds["Tair"] = ds["Tair"].where(mask_t1)
    
    
    return ds


#LiCOR moisture correction 
def corr_licor_moisture(
    ds,
    ref_path=Path(r"D:\HEFEXIII\Tower\CR3000_l1\hygrovue_L1_5s_orig.nc"),
    ref_var="RH",
    ref_height=2,
    avg_window="30min",
    Rv=461.5,
    Rd=287.15,
):
    """
    Cleans moisture variables in daily smartflux datasets using a multi-stage
    quality control approach.

    Stage 1 — physical plausibility:
        Sets rho_v, e, wv, q, RH to NaN where RH is outside [0, 100].

    Stage 2 — reference comparison:
        Computes window averages (label/closed = "right") of ds["RH"] and the
        reference sensor RH. Where the window average of ds["RH"] is lower than
        the window average of the reference sensor, all observations of the
        moisture variables within that window are set to NaN.
        Windows with no data in ds are left unchanged (not masked).

    Parameters
    ----------
    ds : xr.Dataset
        Daily dataset to clean. Must contain rho_v, Tair, p.
    ref_path : str or Path
        Path to the campaign-long reference dataset (.nc).
    ref_var : str
        Variable name of RH in the reference dataset. Default "RH".
    ref_height : int or float
        Height level to select from the reference dataset. Default 2.
    avg_window : str
        Pandas-compatible offset string for the averaging window (e.g. "1min",
        "30min"). label and closed are both set to "right". Default "30min".
    Rv : float
        Specific gas constant for water vapour [J/(kg*K)]. Default 461.5.
    Rd : float
        Specific gas constant for dry air [J/(kg*K)]. Default 287.15.

    Returns
    -------
    ds : xr.Dataset
        Dataset with rho_v, e, wv, q, RH added and quality-controlled.
    """
    moisture_vars = ["rho_v", "e", "wv", "q", "RH"]

    # --- safety check ---
    if not Path(ref_path).exists():
        warnings.warn(
            f"corr_licor_moisture_v2: reference file not found at '{ref_path}'. "
            "Skipping moisture correction, returning ds unchanged.",
            UserWarning,
        )
        return ds

    # ------------------------------------------------------------------ #
    # 1. compute derived moisture variables and write them into ds         #
    # ------------------------------------------------------------------ #
    e  = ds["rho_v"] * 0.001 * Rv * (ds["Tair"] + 273.15)
    wv = mixing_ratio(e * units.Pa, ds["p"] * units.hPa)
    q  = specific_humidity_from_mixing_ratio(wv * units("kg/kg"))
    RH = relative_humidity_from_specific_humidity(
             ds["p"]    * units("hPa"),
             ds["Tair"] * units("degC"),
             q,
         ) * 100

    ds = ds.assign(
        e  = e,
        wv = wv.metpy.dequantify(),
        q  = q.metpy.dequantify(),
        RH = RH.metpy.dequantify(),
    )

    # ------------------------------------------------------------------ #
    # 2. Stage 1 — physical plausibility                                  #
    # ------------------------------------------------------------------ #
    phys_mask = (ds["RH"] >= 0) & (ds["RH"] <= 100)

    for var in moisture_vars:
        if var in ds.data_vars:
            ds = ds.assign({var: ds[var].where(phys_mask)})

    # ------------------------------------------------------------------ #
    # 3. Stage 2 — window comparison against reference sensor             #
    # ------------------------------------------------------------------ #
    day_start = pd.Timestamp(ds.time.values[0]).normalize()
    day_end   = day_start + pd.Timedelta("1D")

    ref_ds = xr.open_dataset(ref_path).sel(time=slice(day_start, day_end))
    RH_ref = ref_ds[ref_var].sel(heights=ref_height)
    ref_ds.close()

    resample_kwargs = dict(label="right", closed="right")

    # window averages
    RH_ds_avg  = ds["RH"].squeeze("heights").resample(time=avg_window, **resample_kwargs).mean()
    RH_ref_avg = RH_ref.resample(time=avg_window, **resample_kwargs).mean()

    # merge onto common time axis
    df_ds  = RH_ds_avg.to_series().rename("RH_ds")
    df_ref = RH_ref_avg.to_series().rename("RH_ref")
    df     = pd.concat([df_ds, df_ref], axis=1)

    print("Fenster gesamt:", len(df))
    print("Fenster wo ds < ref:", (df["RH_ds"] < df["RH_ref"]).sum())
    print("Fenster mit NaN in RH_ds:", df["RH_ds"].isna().sum())
    print("Fenster mit NaN in RH_ref:", df["RH_ref"].isna().sum())

    # window-level mask: keep where ds >= ref OR ds has no data
    window_ok_series = (df["RH_ds"] >= df["RH_ref"]) | df["RH_ds"].isna()

    # assign each original timestep its window label, then look up the flag
    ds_time_index  = pd.DatetimeIndex(ds.time.values)
    ds_time_series = pd.Series(ds_time_index, index=ds_time_index)

    window_labels = ds_time_series.resample(
        avg_window, label="right", closed="right"
    ).transform("last")

    # missing windows → True (no data, leave unchanged)
    ts_ok = window_labels.map(window_ok_series).fillna(True)

    window_mask = xr.DataArray(
        ts_ok.values,
        coords={"time": ds.time},
        dims=["time"],
    ).expand_dims("heights").assign_coords(heights=ds.heights).astype(bool)

    print("Zeitstempel maskiert durch Stage 2:", int((~window_mask).sum().values))

    for var in moisture_vars:
        if var in ds.data_vars:
            ds = ds.assign({var: ds[var].where(window_mask)})

    return ds




def despiking_fixedwindow(ds, window = "15min", 
              n_start = 5, increase_per_loop = 0.3, max_iter = 20, 
              drop_std = False,
              output_path_plot = None):
    
    #make sure ds is a dataset
    if isinstance(ds, xr.DataArray):
        ds = ds.to_Dataset()
        
    #save original variables for later
    vars_orig = list(ds.data_vars)
    
    #empty dict for storing nan counting
    nan_counter = {}
    
    #set initital value for n * std as limit
    n = float(n_start)
    increase_per_loop = float(increase_per_loop)
    
    #iterative despiking
    for i in range(1, max_iter+1):
        
        #set up counter for nans
        nan_counter[n] = {}
        
        #resample to avg period and calculate period mean and std
        ds_mean = ds.resample(time = window).mean()
        ds_std = ds.resample(time = window).std() * n
        
        #rename variables
        ds_mean = ds_mean.rename({var: f"{var}_mean" for var in vars_orig})
        ds_std = ds_std.rename({var: f"{var}_std" for var in vars_orig})
        
        #reindex to original ds
        ds_mean = ds_mean.reindex(time = ds.time, method = "ffill")
        ds_std = ds_std.reindex(time = ds.time, method = "ffill")
        
        #back to old ds
        ds = ds.assign(**ds_mean, **ds_std)
        
        #save raw data for plot --> only if plot is wanted otherwise save RAM
        if output_path_plot is not None:
            ds_raw = ds.copy(deep = True)
        
        #set up masks
        u_mask = (ds["u"] >= ds["u_mean"] - ds["u_std"]) & (ds["u"] <= ds["u_mean"] + ds["u_std"]) 
        v_mask = (ds["v"] >= ds["v_mean"] - ds["v_std"]) & (ds["v"] <= ds["v_mean"] + ds["v_std"]) 
        w_mask = (ds["w"] >= ds["w_mean"] - ds["w_std"]) & (ds["w"] <= ds["w_mean"] + ds["w_std"])
        temp_mask = (ds["Ts"] >= ds["Ts_mean"] - ds["Ts_std"]) & (ds["Ts"] <= ds["Ts_mean"] + ds["Ts_std"])
            
        #stop criterion for loop
        any_new_nans = False
        
        #loop over variables
        var_list = ["u", "v", "w", "Ts"]
        mask_list = [u_mask, v_mask, w_mask, temp_mask]
        additional_mask = {}
        #include specific humidity if measured
        if "q" in ds.data_vars:
            q_mask = ((ds["q"] >= ds["q_mean"] - ds["q_std"]) & 
                      (ds["q"] <= ds["q_mean"] + ds["q_std"]))
            additional_mask["q"] = q_mask
            
        #include density of moist air if measured
        if "rho_v" in ds.data_vars:
            rho_v_mask = ((ds["rho_v"] >= ds["rho_v_mean"] - ds["rho_v_std"]) & 
                      (ds["rho_v"] <= ds["rho_v_mean"] + ds["rho_v_std"]))
            additional_mask["rho_v"] = rho_v_mask
        #include mass mixing ratio of water if measured
        if "wv" in ds.data_vars:
            wv_mask = ((ds["wv"] >= ds["wv_mean"] - ds["wv_std"]) & 
                      (ds["wv"] <= ds["wv_mean"] + ds["wv_std"]))
            
            additional_mask["wv"] = wv_mask
            
        if "p" in ds.data_vars:
            p_mask = ((ds["p"] >= ds["p_mean"] - ds["p_std"]) &
                      (ds["p"] <= ds["p_mean"] + ds["p_std"]))
            
            additional_mask["p"] = p_mask
            
        if "RH" in ds.data_vars:
            RH_mask = ((ds["RH"] >= ds["RH_mean"] - ds["RH_std"]) &
                       (ds["RH"] <= ds["RH_mean"] + ds["RH_std"]))
            additional_mask["RH"] = RH_mask
            
        for var in ["q", "rho_v", "wv", "p", "RH"]:
            if var in ds.data_vars:
                var_list.append(var)
                mask_list.append(additional_mask[var])
        
            
        for var, mask in zip(var_list, mask_list):
            
            before_nan = ds[var].isnull()
            ds[var] = ds[var].where(mask)
            after_nan = ds[var].isnull()
            
            #count produced nans only
            new_nans = (after_nan & ~before_nan).sum(dim="time")
            
            print(f"{var}, std*{n}: {new_nans} produced")
            print(f"{var}, max. values: {ds[var].max(dim = 'time')}")
            
            nan_counter[n][var] = new_nans
            
            #check stop criterion
            if (new_nans > 0).any():
                any_new_nans = True
        
        #optional plots for visual validation
        if output_path_plot:
            ds_raw = ds_raw.sel(time = "2025-08-28")#slice("2025-08-15", "2025-08-16"))
            ds_despiked = ds.sel(time = "2025-08-28")#slice("2025-08-15", "2025-08-16"))
            for h in ds.heights:
                nan_dict_height = {}
                nan_dict_height = {var: nan_counter[n][var].sel(heights = h).item() for var in nan_counter[n]}
                plot_despiking_corrections(
                        ds_raw.sel(heights = h), 
                        ds_despiked = ds_despiked.sel(heights = h), 
                        nan_dict = nan_dict_height, 
                        variables = vars_orig, n_std = n,
                        orig_data_len = len(ds_raw.time),
                        sensor_name = f"metek_{str(h.item()).replace('.', '')}m_{n}std", 
                        output_path = output_path_plot, window = window, 
                        background_step = 5
                )
        
        #drop mean and std variables    
        vars_to_drop = [v for v in ds.data_vars
                        if v.endswith("_mean") or v.endswith("_std")]
        ds = ds.drop_vars(vars_to_drop)
        
        #stop conditions
        if not any_new_nans:
            print(f"no new NaNs produced with {n} * std. Despiking finished!")
            break
        
        #update n
        n =  round(n_start + i * increase_per_loop, 1)
    return ds, nan_counter



def despiking(ds, window="15min",
              n_start=5, increase_per_loop=0.3, max_iter=20,
              drop_std=False,
              output_path_plot=None, plot_date="2025-08-28"):

    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset()

    vars_orig = list(ds.data_vars)
    nan_counter = {}
    n = float(n_start)
    increase_per_loop = float(increase_per_loop)

    # --- window handling ---
    heights = ds["heights"].values
    if isinstance(window, dict):
        valid_keys = {h: w for h, w in window.items() if any(np.isclose(h, ds_h) for ds_h in heights)}
        dropped_keys = set(window.keys()) - set(valid_keys.keys())
        if dropped_keys:
            print(f"WARNING: The following heights from window dict are not in ds.heights and will be ignored: {dropped_keys}")
        if not valid_keys:
            print("WARNING: No keys in window dict match ds.heights. Falling back to default window of 15min for all heights.")
            window_per_height = {h: "15min" for h in heights}
        else:
            window_per_height = {h: valid_keys.get(h, "15min") for h in heights}
    else:
        window_per_height = {h: window for h in heights}

    # --- initialize spike flags as False (no spike) ---
    # base variable list for flagging
    var_list_base = ["u", "v", "w", "Ts", "q", "rho_v", "wv", "p"]
    # one boolean DataArray per variable, same shape as data, all False
    spike_flags = {var: xr.zeros_like(ds[var], dtype=bool) for var in var_list_base
                   if var in ds.data_vars}
    spike_flags = {var: xr.zeros_like(ds[var], dtype=bool) 
                   for var in var_list_base if var in ds.data_vars}

    # iterative despiking
    for i in range(1, max_iter + 1):

        nan_counter[n] = {}

        ds_mean_list = []
        ds_std_list = []

        for h in heights:
            ds_h = ds.sel(heights=h)
            w = window_per_height[h]

            window_td = pd.Timedelta(w)
            dt = pd.Timedelta(ds.time.diff("time").median().values)
            n_samples = int(window_td / dt)

            mean_h = ds_h.rolling(time=n_samples, center=True, min_periods=1).mean()
            std_h  = ds_h.rolling(time=n_samples, center=True, min_periods=1).std() * n

            ds_mean_list.append(mean_h.expand_dims(heights=[h]))
            ds_std_list.append(std_h.expand_dims(heights=[h]))

        ds_mean = xr.concat(ds_mean_list, dim="heights")
        ds_std  = xr.concat(ds_std_list,  dim="heights")

        ds_mean = ds_mean.rename({var: f"{var}_mean" for var in vars_orig})
        ds_std  = ds_std.rename( {var: f"{var}_std"  for var in vars_orig})

        ds = ds.assign(**ds_mean, **ds_std)

        if output_path_plot is not None:
            ds_raw = ds.copy(deep=True)

        # masks
        u_mask    = (ds["u"]  >= ds["u_mean"]  - ds["u_std"])  & (ds["u"]  <= ds["u_mean"]  + ds["u_std"])
        v_mask    = (ds["v"]  >= ds["v_mean"]  - ds["v_std"])  & (ds["v"]  <= ds["v_mean"]  + ds["v_std"])
        w_mask    = (ds["w"]  >= ds["w_mean"]  - ds["w_std"])  & (ds["w"]  <= ds["w_mean"]  + ds["w_std"])
        temp_mask = (ds["Ts"] >= ds["Ts_mean"] - ds["Ts_std"]) & (ds["Ts"] <= ds["Ts_mean"] + ds["Ts_std"])

        any_new_nans = False
        var_list  = ["u", "v", "w", "Ts"]
        mask_list = [u_mask, v_mask, w_mask, temp_mask]
        additional_mask = {}

        if "q" in ds.data_vars:
            q_mask = ((ds["q"] >= ds["q_mean"] - ds["q_std"]) & (ds["q"] <= ds["q_mean"] + ds["q_std"]))
            additional_mask["q"] = q_mask
        if "rho_v" in ds.data_vars:
            rho_v_mask = ((ds["rho_v"] >= ds["rho_v_mean"] - ds["rho_v_std"]) & (ds["rho_v"] <= ds["rho_v_mean"] + ds["rho_v_std"]))
            additional_mask["rho_v"] = rho_v_mask
        if "rho_ideal" in ds.data_vars:
            rho_ideal_mask = ((ds["rho_ideal"] >= ds["rho_ideal_mean"] - ds["rho_ideal_std"]) & (ds["rho_ideal"] <= ds["rho_ideal_mean"] + ds["rho_ideal_std"]))
            additional_mask["rho_ideal"] = rho_ideal_mask
        if "wv" in ds.data_vars:
            wv_mask = ((ds["wv"] >= ds["wv_mean"] - ds["wv_std"]) & (ds["wv"] <= ds["wv_mean"] + ds["wv_std"]))
            additional_mask["wv"] = wv_mask
        if "p" in ds.data_vars:
            p_mask = ((ds["p"] >= ds["p_mean"] - ds["p_std"]) & (ds["p"] <= ds["p_mean"] + ds["p_std"]))
            additional_mask["p"] = p_mask
        if "RH" in ds.data_vars:
            RH_mask = ((ds["RH"] >= ds["RH_mean"] - ds["RH_std"]) &
                       (ds["RH"] <= ds["RH_mean"] + ds["RH_std"]))
            additional_mask["RH"] = RH_mask

        for var in ["q", "rho_v", "rho_ideal", "wv", "p", "RH"]:
            if var in ds.data_vars:
                var_list.append(var)
                mask_list.append(additional_mask[var])

        for var, mask in zip(var_list, mask_list):
            before_nan = ds[var].isnull()
            ds[var] = ds[var].where(mask)
            after_nan = ds[var].isnull()

            new_nans = (after_nan & ~before_nan).sum(dim="time")
            print(f"{var}, std*{n}: {new_nans} produced")
            print(f"{var}, max. values: {ds[var].max(dim='time')}")
            nan_counter[n][var] = new_nans

            # --- accumulate spike flags ---
            # new spikes in this iteration = newly set NaNs that are not already flagged
            if var in spike_flags:
                spike_flags[var] |= (after_nan & ~before_nan)

            if (new_nans > 0).any():
                any_new_nans = True

        # optional plots
        if output_path_plot and plot_date in ds_raw.time.dt.strftime("%Y-%m-%d").values:
            print("Produce example plots...")
            ds_raw_plot     = ds_raw.sel(time=plot_date)
            ds_despiked_plot = ds.sel(time=plot_date)
            for h in ds.heights:
                h_val = float(h)
                nan_dict_height = {var: nan_counter[n][var].sel(heights=h).item() for var in nan_counter[n]}
                plot_despiking_corrections(
                    ds_raw_plot.sel(heights=h),
                    ds_despiked=ds_despiked_plot.sel(heights=h),
                    nan_dict=nan_dict_height,
                    variables=[v for v in vars_orig if v in nan_dict_height],
                    n_std=n,
                    orig_data_len=len(ds_raw_plot.time),
                    sensor_name=f"metek_{str(h.item()).replace('.', '')}m_{n}std",
                    output_path=output_path_plot, window=window_per_height[h_val],
                    background_step=5
                )

        print("remove mean and std variables before next iteration")
        vars_to_drop = [v for v in ds.data_vars if v.endswith("_mean") or v.endswith("_std")]
        ds = ds.drop_vars(vars_to_drop)

        if not any_new_nans:
            print(f"no new NaNs produced with {n} * std. Despiking finished!")
            break

        n = round(n_start + i * increase_per_loop, 1)

    # --- build spike dataset from accumulated flags ---
    # contains original values only where a spike was detected, NaN elsewhere
    ds_spikes = xr.Dataset(
        {var: ds[var].where(spike_flags[var]) for var in spike_flags},
        coords=ds.coords
    )

    return ds, ds_spikes


#fill completely missing observation gaps with NaN
def make_time_regular(
        ds
):
    #original time
    time = ds.time.values.astype("datetime64[ns]")
    dt = np.median(np.diff(time))

    t0 = time[0]
    #whole number indizes for calculating new and regular time
    k1 = np.round((time - t0) / dt).astype(np.int64)
    #correct k
    k = k1.copy()
    for i in range(1, len(k)):
        if k[i] <= k[i-1]:
            k[i] = k[i-1] + 1
       
    #artificial time in regular steps mapped to existing time
    time_mapped = t0 + k*dt

    #replace original time by mapped time --> df has regular time, gaps still exist
    ds = ds.assign_coords(time = time_mapped)
    
    #detect gaps
    gap_idx = np.where(np.diff(k) > 1)[0]

    #fill gaps in k
    missing_k = []
    for i in gap_idx:
        missing_k.extend(range(k[i]+1, k[i+1]))
    missing_k = np.array(missing_k, dtype=np.int64)

    #calculate missing timesteps 
    time_fill = t0 + missing_k * dt

    #final filled and regular timedata
    time_final = np.concat([time_mapped, time_fill])
    time_final = np.sort(time_final)

    #reindex the data --> has no regular time, gaps filled with nan
    ds = ds.reindex(time = time_final)
    
    return ds



def remove_fragmentary_data(
        ds, window="15min", remove_threshold=0.2
):
    # --- window handling (analog zu despiking) ---
    heights = ds["heights"].values
    if isinstance(window, dict):
        valid_keys = {h: w for h, w in window.items() if any(np.isclose(h, ds_h) for ds_h in heights)}
        dropped_keys = set(window.keys()) - set(valid_keys.keys())
        if dropped_keys:
            print(f"WARNING: The following heights from window dict are not in ds.heights and will be ignored: {dropped_keys}")
        if not valid_keys:
            print("WARNING: No keys in window dict match ds.heights. Falling back to default window of 15min for all heights.")
            window_per_height = {h: "15min" for h in heights}
        else:
            window_per_height = {h: valid_keys.get(h, "15min") for h in heights}
    else:
        window_per_height = {h: window for h in heights}

    # --- process each height separately with its own window ---
    result_list = []
    for h in heights:
        w = window_per_height[h]
        ds_h = ds.sel(heights=h)
        group_list = []

        for label, group in ds_h.resample(time=w, label="right", closed="right"):
            nan_portion = group.isnull().sum(dim="time") / group.sizes["time"]

            wind_vars = ["u", "v", "w"]
            other_vars = [v for v in group.data_vars if v not in wind_vars]

            # treat wind components jointly
            wind_nan = max(
                (nan_portion[v].values for v in wind_vars if v in group.data_vars),
                default=0.0,
            )
            if wind_nan > remove_threshold:
                for v in wind_vars:
                    if v in group.data_vars:
                        group[v] = group[v].where(False)

            # treat remaining variables independently
            for var in other_vars:
                if nan_portion[var].values > remove_threshold:
                    group[var] = group[var].where(False)

            group_list.append(group)

        result_list.append(xr.concat(group_list, dim="time").expand_dims("heights"))

    ds = xr.concat(result_list, dim="heights")
    ds = ds.sortby("time")
    return ds


def check_nan_freq(
        ds, window="15min", savepath=None
):
    # --- window handling (analog zu despiking) ---
    heights = ds["heights"].values
    if isinstance(window, dict):
        valid_keys = {h: w for h, w in window.items() if any(np.isclose(h, ds_h) for ds_h in heights)}
        dropped_keys = set(window.keys()) - set(valid_keys.keys())
        if dropped_keys:
            print(f"WARNING: The following heights from window dict are not in ds.heights and will be ignored: {dropped_keys}")
        if not valid_keys:
            print("WARNING: No keys in window dict match ds.heights. Falling back to default window of 15min for all heights.")
            window_per_height = {h: "15min" for h in heights}
        else:
            window_per_height = {h: valid_keys.get(h, "15min") for h in heights}
    else:
        window_per_height = {h: window for h in heights}

    # --- compute nan fraction per height with its own window ---
    result_list = []
    for h in heights:
        w = window_per_height[h]
        ds_h = ds.sel(heights=h)
        nan_fractions = {}
        for var in ds_h.data_vars:
            nan_fractions[var] = ds_h[var].isnull().astype(float).resample(time=w).mean()
        result_list.append(xr.Dataset(nan_fractions).expand_dims("heights"))

    nan_ds = xr.concat(result_list, dim="heights")

    if savepath is not None:
        nan_ds.to_netcdf(savepath)

    return nan_ds 

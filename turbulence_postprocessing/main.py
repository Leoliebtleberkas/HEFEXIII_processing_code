# -*- coding: utf-8 -*-
"""
Created on Thu Nov 20 11:45:27 2025

@author: leopo
"""

#set to right working directory
#check working directory
import os 
print(os.getcwd())

#set to right working directory
os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\turbulence_postprocessing")
#%%import packages
import xarray as xr
import numpy as np
import pandas as pd
import re
import warnings
from pathlib import Path
import json
from postprocess_helpers import (fill_gaps, double_rotation, 
                         calc_cov, make_time_regular,
                         fluxes_calculation, stationarity,
                         )
from functions import get_fluctuations
from MRD_functions import multiresolution
from spectral_analysis import spectra_eps
from structure_functions import structure_functions_epsilon
from autocorrelation import autocorrelation
print(os.getcwd())
from flux_correction_FUNCTIONS import correct_fluxes, add_dynamic_sensible_heat

#helper functions
os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\helper_functions")
from planarfit_xr_functions import execute_planar_fit
from quality_control import remove_fragmentary_data
from postprocess_plots import plot_timeseries_multiple, plot_freq_spectra_timecolors
from calculation_functions import (water_vapour_pressure_from_moistdensity,
                                   specific_humidity_from_mixing_ratio,
                                   dry_air_density,
                                   mixing_ratio_from_watervapour)

#%% turbulence postprocessing workflow
# count nans
def nan_counter(ds):
    for h in ds.heights:
        ds_h = ds.sel(heights = h)
        print(f"height: {h.values}")
        for var in ds_h.data_vars:
            nansum = ds_h[var].isnull().sum().values
            print(var)
            print(f"sum NaN:{nansum}")
            print(f"NaN percentage: {100*nansum / len(ds_h[var])}")
            
def inf_counter(ds):
    for h in ds.heights:
        ds_h = ds.sel(heights = h)
        print(f"height: {h.values}")
        for var in ds_h.data_vars:
            da = ds_h[var]
            
            # Inf-Maske sicher erstellen (funktioniert immer, auch wenn .isinf() mal fehlt)
            try:
                inf_mask = da.isinf()  # DataArray-Methode
            except AttributeError:
                inf_mask = xr.apply_ufunc(np.isinf, da)
                
            infsum = inf_mask.sum().item()
            print(var)
            print(f"sum NaN:{infsum}")
            print(f"NaN percentage: {100*infsum / len(ds_h[var])}")

def main_postprocess(
        ds, config
):
    """Function to postprocess the data from sonic anemometers.
    originally written by Samuele Mosso, University of Innsbruck, 
    adapted by Leopold Schlagbauer, University of Innsbruck
        INPUT:
            ds:  to be an xarray dataset, with the variables u,v,w and tc, and dimensions time and heights.
            If only one height is present, provide a dimension heights with length one, since the height is needed for
            spectral cutoff determination.
            config: configuration dictionary with following entries:
                'window': window size for averaging, in the form 'nmin' with n integer
                'avg_method': 'detrend' or 'block' for linear detrending or block averaging
                'gap_filling': gap filling method, only 'interp' supported for now
                'spectra': boolean, compute the spectra
                'strfun': boolean, compute the 2nd order structure functions
                'autocorr': boolean, compute the autocorrelation functions
                'MRD': boolean, compute the multiresolution flux decompositions

        OUTPUT: a dictionary with the following keys:
            'stats': dataset with the statistics like reynolds stress tensor ecc.
            'spectra': dataset with the spectra
            'strfun': dataset with the second order structure functions
            'autocorr': dataset with the autocorrelation functions
            'MRD': dataset with the multiresolution flux decompositions
    """
  
    #print("NaNs raw data: ")
    #nan_counter(ds)
    #add artificial height dimension if not present
    if "heights" not in ds.coords:
        ds = ds.assign_coords(heights=[1])
        warnings.warn(
            "Dimension heights was not present, added with fake value, \
                this will cause an imprecise"
            " determination of the cutoff in spectral frequency"
        )
            
    # time always first dimension
    if list(ds.dims)[0] == 'time':
        ds = ds
    else:
        # rearrange
        new_order = ['time'] + [d for d in ds.dims if d != 'time']
        ds = ds.transpose(*new_order)
        warnings.warn(f"time was not first Dimension. \
                      Rearranged to {new_order}.")

            
    #rename variables if necessary
    if config["var_rename"] != "no":
        ds = ds.rename(config["var_rename"])
            
    results = {}
    
    #check for and add missing timesteps --> will increase number of nans if 
    need_regular_time = config.get("need_regular_time", False)
    if need_regular_time:
        ds = make_time_regular(ds)
        
    #safety check if there are windows with to many missing data points
    ds = remove_fragmentary_data(ds, window = config["window"],
                                 remove_threshold=0.1)
    
    # gap_filling
    ds, nan_perc = fill_gaps(ds, config, )
    #print("NaNs after gap filling: ")
    #nan_counter(ds)

    #rotation method
    # double rotation
    if config["rotation"] == "double_rotation":
        ds, rotation = double_rotation(ds, config)
    # planar fit
    elif config["rotation"] == "planar_fit":
        rotate_vars = ["u", "v", "w", "Ts"]
        if "q" in ds.data_vars:
            rotate_vars = ["u", "v", "w", "Ts", "q"]
        uvw_raw = ds[rotate_vars].copy()
        #ds_planeonly is without y-rotation, ds is with all 3 rotations
        #rotation is dictionary with all 3 rotation angles
        ds_planeonly, ds, rotation = execute_planar_fit(uvw_raw, 
                                       averaging_intervall = config["window"], 
                                       plot_path = config["plot_output"])
    # in case no rotation needed anymore
    elif config["rotation"] == False:
        print("Proceed without rotation, only valid if data already rotated!")
        ds = ds
        rotation = None
    
    # fluxes calculation
    fluxes, fluctuations = fluxes_calculation(ds, config)
    #results["fluxes"] = fluxes
    #results["fluxes_orig"] = fluxes_orig
    
    output_fluctuations = config.get("output_fluctuations", None)
    if output_fluctuations:
        data_vars = ["u", "v", "w", "tc"]
        units = ["m s^-1", "m s^-1", "m s^-1", "°C"]
        if "q" in ds.data_vars:
            data_vars = ["u", "v", "w", "tc", "q"]
            units = ["m s^-1", "m s^-1", "m s^-1", "°C", "kg*kg^-1"]
        savepath = Path(output_fluctuations) / f"fluctuations_{config['window']}.png"
        plot_timeseries_multiple(
                fluctuations, data_vars, units, figsize = (12, 6), colors = [None], 
                labels = [None], savepath = savepath
        )
        #compare to total observation
        savepath_obs = Path(output_fluctuations) / f"totobs_{config['window']}.png"
        plot_timeseries_multiple(
                ds, data_vars, units, figsize = (12, 6), colors = [None], 
                labels = [None], savepath = savepath_obs
        )

    # stationarity
    stat = stationarity(ds, config)
    # merge
    statistics_list = [fluxes, rotation, stat, nan_perc]
    #only merge if not None
    statistics = xr.merge([ds for ds in statistics_list if ds is not None])

    # spectra
    if config["spectra"]:
        spectra, epsilon, slopes = spectra_eps(ds, config, fluxes.meanU)
        statistics = xr.merge([statistics, epsilon, slopes])
        results["spectra"] = spectra

    # structure functions
    if config["strfun"]:
        strfun, epsilon = structure_functions_epsilon(ds, config, fluxes.meanU)
        statistics = xr.merge([statistics, epsilon])
        results["strfun"] = strfun

    # autocorrelation
    if config["autocorr"]:
        autocorr, intlen = autocorrelation(ds, config, fluxes.meanU)
        statistics = xr.merge([statistics, intlen])
        results["autocorr"] = autocorr

    # MRDs
    if config["MRD"]:
        mrd = multiresolution(ds, config)
        results["MRD"] = mrd

    # put to nan the zeros in empty data
    statistics = statistics.where(statistics.meanU > 0)
    fluxes = fluxes.where(fluxes.meanU > 0)
    
    #flux corrections
    #if any(v in ds.data_vars for v in ["q", "rho_v", "wv"]): 
    #    print("Do flux corrections for H and LE...")
    #    fluxes = correct_fluxes(fluxes)
    
    results["fluxes"] = fluxes

    # create results dictionary
    results["stats"] = statistics
   
    return results

#%% setup and call all possibilities
folder_L3_secwise = Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files")
folder_L3         = Path(r"D:\HEFEXIII\Tower\L3\no_sectorwise\daily_files")
folder_L2         = Path(r"D:\HEFEXIII\Tower\L2\daily_files_qc")

windows    = ["30min"]#, "1min"]
test_date  = "2025-08-25"
date_pattern = r"\d{4}-\d{2}-\d{2}"
savepath   = Path(r"D:\HEFEXIII\Tower\turbulence_processed")

# --- define the three processing runs ---

run_configs = [
    {
        "folder":        folder_L2,
        "ending":        "DR",
        "file_patterns": {
            
            "smartflux": ("metek_L2_20Hz_smartflux", "20Hz"),
            "metek":     ("metek_L2_20Hz",     "20Hz"),
        },
        "config_tmpl":   "config_{w}_smartflux_DR.txt",
    },
    
    {
        "folder":        folder_L3_secwise,
        "ending":        "PF_secwise",
        "file_patterns": {
            "metek":     ("metek_L3_20Hz_30min",     "20Hz"),
            "smartflux": ("smartflux_L3_20Hz_30min", "20Hz"),
        },
        "config_tmpl":   "config_{w}_smartflux.txt",
    },
    ]
'''    
    {
        "folder":        folder_L2,
        "ending":        "DR",
        "file_patterns": {
            "metek":     ("metek_L2_20Hz",     "20Hz"),
            "smartflux": ("metek_L2_20Hz_smartflux", "20Hz"),
        },
        "config_tmpl":   "config_{w}_smartflux_DR.txt",
    }
    
    ]

,
    {
        "folder":        folder_L3,
        "ending":        "PF",
        "file_patterns": {
            #"metek":     ("metek_L3_20Hz_30min",     "20Hz"),
            "smartflux": ("smartflux_L3_20Hz_30min", "20Hz"),
        },
        "config_tmpl":   "config_{w}_smartflux.txt",
    },
    {
        "folder":        folder_L2,
        "ending":        "DR",
        "file_patterns": {
            #"metek":     ("test_L2_20Hz",     "20Hz"),
            "smartflux": ("metek_L2_20Hz_smartflux", "20Hz"),
        },
        "config_tmpl":   "config_{w}_smartflux_DR.txt",
    },
]
'''

#%% processing function
def process_turbulence(folder, ending, file_patterns, config_tmpl,
                       windows, savepath, date_pattern, test_date=None):

    for w in windows:
        os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\turbulence_postprocessing")
        c_file = config_tmpl.format(w=w)
        with open(c_file, "r") as f:
            config = json.load(f)

        for sensor_key, (file_prefix, freq) in file_patterns.items():

            # find matching daily files
            if test_date is not None:
                matched_files = sorted(
                    f for f in folder.glob(f"{file_prefix}_{test_date}.nc")
                )
            else:
                pattern = f"{file_prefix}_{date_pattern}.nc"
                matched_files = sorted(
                    f for f in folder.glob(f"{file_prefix}_*.nc")
                    if re.fullmatch(pattern, f.name)
                )

            if not matched_files:
                print(f"[{sensor_key} | {w}] No files found, skipping.")
                continue

            print(f"[{sensor_key} | {w}] {len(matched_files)} file(s) found.")

            spectra_list = []
            fluxes_list  = []

            for f in matched_files:

                date_str = re.search(date_pattern, f.name).group()
                ds_day   = xr.open_dataset(f)
                ds_day["time"] = ds_day.time.dt.round("1ms")
                
                #remove the 00:00 starting timestep if existing
                #we are resampling with (...closed = "right, label = "right)
                # 00:00 should therefore always be the last value of the day
                window_td = pd.to_timedelta(config["window"])
                t0 = pd.Timestamp(ds_day.time.values[0])

                # if first timestap is 00:00 -->drop
                if t0.value % window_td.value == 0:
                    print(f"Dropping boundary point at {t0} (belongs to previous window)")
                    ds_day = ds_day.isel(time=slice(1, None))
                    

                # compute moisture variables if base variables are present
                if all(v in ds_day.data_vars for v in ["p", "rho_v", "Tair"]):
                    print("calculate moisture variables!")
                    if "e" not in ds_day.data_vars:
                        ds_day["e"] = water_vapour_pressure_from_moistdensity(
                            ds_day["rho_v"], ds_day["Tair"])
                    if "wv" not in ds_day.data_vars:
                        ds_day["wv"] = mixing_ratio_from_watervapour(
                            ds_day["e"], ds_day["p"])
                    if "q" not in ds_day.data_vars:
                        ds_day["q"] = specific_humidity_from_mixing_ratio(ds_day["wv"])
                    if "rho_d" not in ds_day.data_vars:
                        ds_day["rho_d"] = dry_air_density(
                            ds_day["p"], ds_day["e"], ds_day["Tair"])

                if "q_calc" in ds_day.data_vars and "q" not in ds_day.data_vars:
                    ds_day = ds_day.rename({"q_calc": "q"})

                duration = (ds_day.time.max() - ds_day.time.min()).values
                if duration < np.timedelta64(pd.to_timedelta(config["window"]), "ns"):
                    print(f"Skipping {f.name}...less data than avg. window available")
                    ds_day.close()
                    continue

                results    = main_postprocess(ds_day, config)

                fluxes_day = results["stats"]

                if ("wq" in fluxes_day.data_vars) and ("wrho_v" in fluxes_day.data_vars):
                    print(f"applying SND and WPL correction for {date_str}")
                    #if all needed mositure variables already present: use daily files
                    if all(v in ds_day.data_vars for v in ["rho_v", "rho_ideal"]):
                        ds_moisture = ds_day
                    #otherwise it will be loaded internally
                    else:
                        ds_moisture = None
                    fluxes_day = correct_fluxes(fluxes_day, ds_moisture = ds_moisture,
                                                window=w, date_str=date_str)
                else:
                    print(f"no moisture variables for {date_str}, "
                          f"calculating H with 1m smartflux density")
                    fluxes_day["H"] = add_dynamic_sensible_heat(
                        fluxes_day["wT"], date_str=date_str, window=w)
                    
                #close daily file when its not needed anymore --> save RAM
                ds_day.close()

                fluxes_list.append(fluxes_day)
                spectra_list.append(results["spectra"])

            if not fluxes_list:
                print(f"[{sensor_key} | {w}] No valid days processed, skipping concat.")
                continue

            ds_fluxes  = xr.concat(fluxes_list,  dim="time")
            ds_spectra = xr.concat(spectra_list, dim="time")

            if "smartflux" in file_prefix:
                filename_fluxes  = f"fluxes_{w}_smart_{ending}_{date_str}.nc"
                filename_spectra = f"spectra_{w}_smart_{ending}_{date_str}.nc"
            else:
                filename_fluxes  = f"fluxes_{w}_{ending}_{date_str}.nc"
                filename_spectra = f"spectra_{w}_{ending}_{date_str}.nc"

            ds_fluxes.to_netcdf(savepath  / f"{w}_avg" / filename_fluxes)
            ds_spectra.to_netcdf(savepath / f"{w}_avg" / filename_spectra)
            print(f"[{sensor_key} | {w}] saved {filename_fluxes} and {filename_spectra}")


#%% run all configurations
for run in run_configs:
    print(f"\n{'='*60}")
    print(f"Processing: folder={run['folder'].name}  ending={run['ending']}")
    print(f"{'='*60}")
    process_turbulence(
        folder        = run["folder"],
        ending        = run["ending"],
        file_patterns = run["file_patterns"],
        config_tmpl   = run["config_tmpl"],
        windows       = windows,
        savepath      = savepath,
        date_pattern  = date_pattern,
        test_date     = test_date,
    )
#%% call for all data and every averaging intervall
folder_L3_secwise = Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files")
folder_L3 = Path(r"D:\HEFEXIII\Tower\L3\no_sectorwise\daily_files")
folder_L2 = Path(r"D:\HEFEXIII\Tower\L2\daily_files_qc")

#select correct folder
folder = folder_L3_secwise

#windows = ["30min"]
windows = ["30min", "1min"]

#file ending for results
ending = "PF_secwise"

# file patterns for the two sensor types, also needs to contain the data frequency
#for planar fit
file_patterns = {
    "metek": ("metek_L3_20Hz_30min", "20Hz"),
    "smartflux": ("smartflux_L3_20Hz_30min", "20Hz"),
}
#for double rotation
#file_patterns = {
#    "metek": ("metek_L2_20Hz", "20Hz"),
#    "smartflux": ("metek_L2_20Hz_smartflux", "20Hz"),
#}

date_pattern = r"\d{4}-\d{2}-\d{2}"

#test date if needed
#test_date = None
test_date = "2025-08-28"

for w in windows:
    os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\turbulence_postprocessing")
    c_file = f"config_{w}_smartflux.txt"
    with open(c_file, "r") as f:
        config = json.load(f)

    for sensor_key, (file_prefix, freq) in file_patterns.items():

        # find all daily files for this sensor and window
        if test_date is not None:
            matched_files = sorted(
                f for f in folder.glob(f"{file_prefix}_{test_date}.nc")
            )
        else:
            pattern = f"{file_prefix}_30min_{date_pattern}.nc"
            matched_files = sorted(
                f for f in folder_L2.glob(f"{file_prefix}_30min_*.nc")
                if re.fullmatch(pattern, f.name)
            )

        if not matched_files:
            print(f"{sensor_key} No files found, skipping.")
            continue

        print(f"{sensor_key} {len(matched_files)} file(s) found.")

        # empty storage lists
        spectra_list = []
        fluxes_list = []

        for f in matched_files:
            
            # extract date string from filename
            date_str = re.search(date_pattern, f.name).group()

            # read daily file
            ds_day = xr.open_dataset(f)

            # round time
            ds_day["time"] = ds_day.time.dt.round("1ms")
            
            #remove the 00:00 starting timestep if existing
            #we are resampling with (...closed = "right, label = "right)
            # 00:00 should therefore always be the last value of the day
            window_td = pd.to_timedelta(config["window"])
            t0 = pd.Timestamp(ds_day.time.values[0])

            # if first timestap is 00:00 -->drop
            if t0.value % window_td.value == 0:
                print(f"Dropping boundary point at {t0} (belongs to previous window)")
                ds_day = ds_day.isel(time=slice(1, None))
            
            #check if specific humidity or base variables for it exist and calculate if needed
            #---- ATTENTION: FUNCTIONS USE FIXED DEFAULT UNITS. ERROR IF DATA HAS DIFFERENT
            if all(v in ds_day.data_vars for v in ["p", "rho_v", "Tair"]):
                
                print("calculate moisture variables!")
    
                if "e" not in ds_day.data_vars:
                    ds_day["e"] = water_vapour_pressure_from_moistdensity(ds_day["rho_v"], 
                                                                          ds_day["Tair"])
                if "wv" not in ds_day.data_vars:
                    ds_day["wv"] = mixing_ratio_from_watervapour(ds_day["e"],
                                                                 ds_day["p"])
                if "q" not in ds_day.data_vars:
                    ds_day["q"] = specific_humidity_from_mixing_ratio(ds_day["wv"])
                if "rho_d" not in ds_day.data_vars:
                    ds_day["rho_d"] = dry_air_density(ds_day["p"], 
                                                      ds_day["e"], ds_day["Tair"])

            # rename q_calc to q if only q_calc existing
            if "q_calc" in ds_day.data_vars and "q" not in ds_day.data_vars:
                ds_day = ds_day.rename({"q_calc": "q"})

            # get rid of days where total data is less than the chosen window
            duration = (ds_day.time.max() - ds_day.time.min()).values
            if duration < np.timedelta64(pd.to_timedelta(config["window"]), "ns"):
                print(f"Skipping {f.name}...less data than avg. window available")
                ds_day.close()
                continue

            # store data_vars before processing for filename decision later
            data_vars = ds_day.data_vars

            results = main_postprocess(ds_day, config)
            ds_day.close()

            # apply flux corrections per day
            fluxes_day = results["stats"]

            if ("wq" in fluxes_day.data_vars) and ("wrho_v" in fluxes_day.data_vars):
                print(f"applying SND and WPL correction for {date_str}")
                fluxes_day = correct_fluxes(fluxes_day, window=w, date_str=date_str)
            else:
                print(f"no moisture variables for {date_str}, "
                      f"calculating H with 1m smartflux density")
                fluxes_day["H"] = add_dynamic_sensible_heat(
                    fluxes_day["wT"], date_str=date_str, window=w
                )

            # save to lists
            fluxes_list.append(fluxes_day)
            spectra_list.append(results["spectra"])

        if not fluxes_list:
            print(f"[{sensor_key} | {w}] No valid days processed, skipping concat.")
            continue

        # concatenate results
        ds_fluxes = xr.concat(fluxes_list, dim="time")
        ds_spectra = xr.concat(spectra_list, dim="time")

        '''
        # remove potential duplicate timestamps at day boundaries
        _, idx_f = np.unique(ds_fluxes.time.values, return_index=True)
        ds_fluxes = ds_fluxes.isel(time=idx_f)
        _, idx_s = np.unique(ds_spectra.time.values, return_index=True)
        ds_spectra = ds_spectra.isel(time=idx_s)
        '''

        # determine output filenames
        savepath = Path(r"D:\HEFEXIII\Tower\turbulence_processed")
        
        #ending for rotation method
        if ending is None:
            if config["rotation"] == "double_rotation":
                ending = "DR"
            elif config["rotation"] == "planar_fit":
                ending = "PF"
            else:
                ending = "PF"
                print("No rotation method given, save files with suffix _PF")

        if "smartflux" in file_prefix:
            filename_fluxes = f"fluxes_{w}_smart_{ending}_{date_str}.nc"
            filename_spectra = f"spectra_{w}_smart_{ending}_{date_str}.nc"
        else:
            filename_fluxes = f"fluxes_{w}_{ending}_{date_str}.nc"
            filename_spectra = f"spectra_{w}_{ending}_{date_str}.nc"

        ds_fluxes.to_netcdf(savepath / f"{w}_avg" / filename_fluxes)
        ds_spectra.to_netcdf(savepath / f"{w}_avg" / filename_spectra)
        print(f"[{sensor_key} | {w}] saved {filename_fluxes} and {filename_spectra}")

        
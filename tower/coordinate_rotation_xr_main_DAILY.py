# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 16:52:36 2026

@author: leopo


The script can be divided in two parts:
1. rotate wind data of meteks and gill in a horizontal north-facing coordinate system 
   using tilt sensors and compasses and save that uncleaned. This data will be
   uses for planar fit rotation and turbulence postprocessing, where quality 
   control is done in a more accurate way (after the planar fit rotation)
   
2. apply quality control to copies of the rotated data and save that in high res.,
   10min, 30min and 1h averaged versions for general analysis and comparison to 
   model outputs. In the end of this script, one dataset is created, containing 
   all important data of all sensors, which is
       - Metek u-sonics: u,v,w,Ts
       - Metek u-sonic combined with smartflux: u,v,w,Ts,Tair,p,q,RH,wv,rho_v
       - gill 2-D sonic: u,v
       - Hygrovue: AirTC, RH
   
"""



from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd
from metpy.calc import wind_direction
from metpy.units import units
import os
os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\tower")
from coordinate_rotation_xr_functions import *
#from coordinate_rotation_testing import *
# ----1. Coordinate Rotation Wind Data -----
#%%read data
filepath = Path(r"D:\HEFEXIII\Tower\CR3000_l1")
metek_20Hz = r"metek_L1_20Hz_orig_biascorrected.nc"
metek_20Hz_smartflux = r"Smartflux_20Hz_l0_red.nc"
gill_1s = r"gill_L1_1s_orig.nc"

#3D sonics
metek_20Hz = xr.open_dataset(filepath / metek_20Hz)
metek_20Hz_smartflux = xr.open_dataset(filepath / metek_20Hz_smartflux)

#2D sonics
gill_1s = xr.open_dataset(filepath / gill_1s)

#%% add 0.5m 3D sonic inclinometer data to 1 m 3D sonic 
'''
1 m 3D sonic did not provide inclinometer data because in the combination
with the smartflux where it was logged, the output settings were overwritten.
Sensors were put up as aligned as possible and sensor tilting during the campaign 
was due to the rotation of the whole tower, which affected all sensors equally.
Error for horizontal-normal flow should be small, for turbulence processing 
(planar fit or DR methods) it should not matter anyways, as the data are rotated
into a mean streamline system
'''
metek_1m_interp = (
    metek_20Hz[["Pitch", "Roll"]]
    .sel(heights=0.5)
    .interp(time=metek_20Hz_smartflux.time)
    .ffill(dim="time")
    .bfill(dim="time")
    .expand_dims({"heights": metek_20Hz_smartflux.heights.values})
    .assign_coords(heights=metek_20Hz_smartflux.heights.values)
)

metek_20Hz_smartflux = metek_20Hz_smartflux.assign({
    "Pitch": metek_1m_interp["Pitch"],
    "Roll":  metek_1m_interp["Roll"],
})

#%% call rotation function

#time_sel = slice("2025-08-08", "2025-08-12")
#time_sel = slice("2025-08-15 13:00", "2025-08-15 18:00")
#ds_sub = metek_20Hz.sel(time = time_sel)

#ds_list = main_rotation(ds_sub, ds_2D = gill_1s, filename = "metek_L2_20Hz",
#                        savepath = Path(r"D:\HEFEXIII\Tower\L2\daily_files"))


stor_dict = {}
for ds, filename in zip([metek_20Hz, metek_20Hz_smartflux], 
                        ["metek_L2_20Hz", "metek_L2_20Hz_smartflux"]):

    ds_list = main_rotation(ds, ds_2D = gill_1s, 
                  filename = filename,
                  savepath = Path(r"D:\HEFEXIII\Tower\L2\daily_files"))
    stor_dict[filename] = ds_list

#%% separate the two datasets
list_metek = stor_dict["metek_L2_20Hz"]
list_smartflux = stor_dict["metek_L2_20Hz_smartflux"]

#%%
#example for testing
ds_rot = list_smartflux[22]

#%% calculate wind direction for testing
ds_rot = calc_wdir(ds_rot)

#%% visual testing
var = "w"
for h in ds_rot.heights:
    plot_wind_circ_freq(ds_rot[var].sel(heights = h), ds_rot["wdir"].sel(heights = h),
                   title = f"{var}, {h.values} m")
    wind_hist(ds_rot["wdir"].sel(heights = h), label = f"{h.values}")
    
#%% testing with surface normal w
ds_test = calculate_surface_normal_w(ds_rot, alpha = -10, gamma = -6)

ds_test["w_normal"].mean(dim = "time", skipna = True)


#%% ----- 2nd Step: Quality Control -----
# will be done following Aubinet 2012 and Vickers and Mahrt 1997
# 1. physical thresholds
# 2. iterative despiking where values outside 5*std around a running mean are removed. 
#    For the running mean an appropriate time window needs to be chosen, which 
#    "shoud comprise most of the variance" (Aubinet et al. 2012). Therefore we will use
#    the averaging windows which were determined with MRD: 1min for 0.5+1 and 30 min for 3, 5 and 8.5 m 
os.chdir(Path(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\helper_functions"))
from quality_control import *
from postprocess_plots import plot_nan_freq


#%%read data again if not already present (dont need to execute if first part of script was already run)
savepath_qc = Path(r"D:\HEFEXIII\Tower\L2\daily_files")

filenames = ["metek_L2_20Hz", "metek_L2_20Hz_smartflux"]

stor_dict = {}

for filename in filenames:
    files = sorted(savepath_qc.glob(f"{filename}_????-??-??.*"))
    
    if not files:
        print(f"No data found for: '{filename}'")
        stor_dict[filename] = []
        continue
    
    ds_list = []
    for f in files:
        ds = xr.open_dataset(f).load()
        ds_list.append(ds)
        print(f"Eingelesen: {f.name}")
    
    stor_dict[filename] = ds_list

#%% main despiking function
def despiking_main(
    ds, w_threshold = None, remove_threshold = 0.1, avg_window = "15min",
    n_start = 5, output_path_despike = None, 
    output_path_nanfreq = None,
    plot_output_nanfreq = None
):
    #get the date string
    datestr = pd.Timestamp(ds.time.values[0]).strftime("%Y-%m-%d")
    
    #check for bug remove later
    print(ds.heights.values)
    
    #1. threshold correction
    ds = threshold_correction(ds)
    
    #1.b) additional threshold for 0.5 m w-component
    # often has periods with some values > 3, which are obvious error values for unknown reason
    # they mostly occur in periods there already a lot of observations are missing
    # They are not filtered by despiking because they are too many per window and therefore
    # impact the standard deviation --> narrower threshold at this height
    # also 3.5 m/s should be justified that close to the surface
    if w_threshold is not None:
    
        # dictionary or single value
        if isinstance(w_threshold, dict):
            threshold_per_height = w_threshold
        else:
            threshold_per_height = {h: w_threshold for h in ds.heights.values}
        
        for h, thr in threshold_per_height.items():
            # check if height exists
            if thr is None:
                continue
            if not any(np.isclose(h, ds.heights.values)):
                print(f"Warnung: Höhe {h} nicht im Dataset, wird übersprungen.")
                continue
            #actual cleaning
            mask = np.abs(ds.sel(heights=h)["w"]) <= thr
            ds["w"].loc[dict(heights=h)] = ds["w"].sel(heights=h).where(mask)
            
            n_removed = (~mask).sum().item()
            print(f"w bei {h}m: {n_removed:,} Werte außerhalb ±{thr} m/s auf NaN gesetzt "
                  f"({n_removed/len(mask.time)*100:.2f}%)")

    #for LIcor moisture data: additional cleaning based on reference humidity from Hygrovue
    #error periods not captured by despiking alone, also clean with the condition
    #that window mean should have higher RH than 2m hygrovue (because closer to ice)
    #if ("rho_v" in ds.data_vars) & correct_moisture:
    #    print("will apply additional moisture correction to LIcor/smartflux setup")
    #    ds = corr_licor_moisture(ds)
    
    #2. check for and add completely missing timesteps --> will increase number of nans if 
    ds = make_time_regular(ds)
    
    #3. intervalls with less than 90% data --> NaN
    ds = remove_fragmentary_data(ds, window = avg_window,
                                 remove_threshold=remove_threshold) 
    print("data for windows with less than 90% of data set to NaN")
    
    #4. despiking
    ds, ds_spikes = despiking(ds, window = avg_window, n_start = n_start,
                              output_path_plot = output_path_despike,
                              plot_date = datestr)
    
    #calculate the frequency of nans
    ds_nan = check_nan_freq(ds, window = avg_window, 
                            savepath = output_path_nanfreq)
    
    #plot nan freq
    plot_nan_freq(ds_nan, savepath = plot_output_nanfreq)
    
    print("nan frequency calculated, stored and plotted, finish quality control")
    
    #free some storage
    del ds_nan
    
    return ds, ds_spikes
#%% save air density for later
rho_ideal_list = []
for ds in stor_dict["metek_L2_20Hz_smartflux"]:
    rho_ideal_list.append(ds["rho_ideal"])
    
rho_ideal = xr.concat(rho_ideal_list, dim = "time")

#%% settings for the height depending averaging windows and function call
avg_window = {
    0.5: "15min",
    1.0: "15min",
    3.0: "15min",
    5.0: "15min",
    8.5: "15min"
}

w_threshold = {
    0.5: 3.5,
    1.0: None,
    3.0: None,
    5.0: None,
    8.5: None
}


#variables which should be dropped before qc
drop_vars = ["Pitch", "Roll", "Compass", "wdir"]

#decide if additional moisture correction is needed for LIcor/smartflux
#(it is for HEFEX III) --> set to False if not needed
#correct_moisture = True

#save the data here:
savepath_qc = Path(r"D:\HEFEXIII\Tower\L2\daily_files_qc")

#loop over the storage dictionary (campbell logged and smartflux logged data separately)
for filename, ds_list in stor_dict.items():
    
    for i, ds in enumerate(ds_list):
        
        #get the date string
        datestr = pd.Timestamp(ds.time.values[0]).strftime("%Y-%m-%d")
        
        #kick out compass, tilt angles, wind direction
        ds = ds.drop_vars([v for v in drop_vars if v in ds.data_vars])
        
        #path definition
        output_nandata = Path(fr"D:\HEFEXIII\Tower\L2\nan_freq\{filename}_NaN.nc")
        output_nanplots = Path(r"D:\HEFEXIII\plots\tower\overview_general\data_eval")
        
        ds_clean, ds_spikes = despiking_main(ds, w_threshold = w_threshold, avg_window=avg_window,
                                  output_path_nanfreq = output_nandata,
                                  plot_output_nanfreq = output_nanplots)
        
        #back to storage list
        ds_list[i] = ds_clean
        
        #save the daily files
        ds_clean.to_netcdf(savepath_qc /fr"{filename}_{datestr}.nc" )
        ds_spikes.to_netcdf(savepath_qc / fr"{filename}_{datestr}_spikes.nc")
        
        print(f"despiking finished for {datestr}...proceed")
        
      
    #save in storage dict
    stor_dict[filename] = ds_list  


#%% read test file
folder = Path(r"D:\HEFEXIII\Tower\L2\daily_files_qc")
ds_test = xr.open_dataset(folder / r"metek_L2_20Hz_smartflux_2025-08-11.nc")


#%% test function for qc workflow
#get the date string
def qc_workflow(
    ds, avg_window, n_start = 5, output_path = None, w_threshold = None
):
    
    
    datestr = pd.Timestamp(ds.time.values[0]).strftime("%Y-%m-%d")
    
    #kick out compass, tilt angles, wind direction
    ds = ds.drop_vars([v for v in drop_vars if v in ds.data_vars])
    
    #check for bug remove later
    print(ds.heights.values)
    
    #1. threshold correction
    ds = threshold_correction(ds)
    
    #1.b) additoinal threshold for 0.5 m w component
    # often has large w values (>4-5 m/s) for unknown reason, which are errors
    # but are not captured by despiking
    if w_threshold is not None:
        mask_w_05 = np.abs(ds.sel(heights=0.5)["w"]) <= w_threshold

        ds["w"].loc[dict(heights=0.5)] = ds["w"].sel(heights=0.5).where(mask_w_05)

    #for LIcor moisture data: additional cleaning based on reference humidity from Hygrovue
    #error periods not captured by despiking alone, also clean with the condition
    #that window mean should have higher RH than 2m hygrovue (because closer to ice)
    #if ("rho_v" in ds.data_vars) & correct_moisture:
    #    print("will apply additional moisture correction to LIcor/smartflux setup")
    #    ds = corr_licor_moisture(ds)
    
    #2. check for and add completely missing timesteps --> will increase number of nans if 
    ds = make_time_regular(ds)
    
    #3. intervalls with less than 90% data --> NaN
    ds = remove_fragmentary_data(ds, window = avg_window,
                                 remove_threshold=0.1) 
    print("data for windows with less than 90% of data set to NaN")
    
    #4. despiking
    ds, ds_spikes = despiking(ds, window = avg_window, n_start = n_start,
                              output_path_plot = output_path,
                              plot_date = datestr)
    
    
    
    #calculate the frequency of nans
    #ds_nan = check_nan_freq(ds, window = avg_window, 
    #                        savepath = Path(fr"D:\HEFEXIII\Tower\L2\nan_freq\{filename}_NaN.nc"))
    
    #plot nan freq
    #plot_nan_freq(ds_nan, savepath = Path(r"D:\HEFEXIII\plots\tower\overview_general\data_eval"))
    
    print("nan frequency calculated, stored and plotted, finish quality control")
    
    #free some storage
    #del ds_nan
    
    #back to storage list
    #ds_list[i] = ds
    
    #save the daily files
    #ds.to_netcdf(savepath_qc /fr"{filename}_{datestr}.nc" )
    #ds_spikes.to_netcdf(savepath_qc / fr"{filename}_{datestr}_spikes.nc")
    
    print(f"despiking finished for {datestr}...proceed")
    return ds


#%% settings for the height depending averaging windows
avg_window = {
    0.5: "15min",
    1.0: "15min",
    3.0: "15min",
    5.0: "15min",
    8.5: "15min"
}

output_path = Path(r"D:\HEFEXIII\plots\tower\despiking\15min_2008_5std_fillna_w35")

#variables which should be dropped before qc
drop_vars = ["Pitch", "Roll", "Compass", "wdir"]

ds_qc = qc_workflow(ds_test, avg_window, n_start = 5,
                    output_path = output_path,
                    w_threshold = 3.5)

      
        
        
#%%        
        
        #1. threshold correction
        ds = threshold_correction(ds)
        
        #1.b) additoinal threshold for 0.5 m w component
        # often has large w values (>4-5 m/s) for unknown reason, which are errors
        # but are not captured by despiking
        if w_threshold is not None:
            mask_w_05 = np.abs(ds.sel(heights=0.5)["w"]) <= w_threshold

            ds["w"].loc[dict(heights=0.5)] = ds["w"].sel(heights=0.5).where(mask_w_05)

        #for LIcor moisture data: additional cleaning based on reference humidity from Hygrovue
        #error periods not captured by despiking alone, also clean with the condition
        #that window mean should have higher RH than 2m hygrovue (because closer to ice)
        #if ("rho_v" in ds.data_vars) & correct_moisture:
        #    print("will apply additional moisture correction to LIcor/smartflux setup")
        #    ds = corr_licor_moisture(ds)
        
        #2. check for and add completely missing timesteps --> will increase number of nans if 
        ds = make_time_regular(ds)
        
        #3. intervalls with less than 90% data --> NaN
        ds = remove_fragmentary_data(ds, window = avg_window,
                                     remove_threshold=0.1) 
        print("data for windows with less than 90% of data set to NaN")
        
        #4. despiking
        ds, ds_spikes = despiking(ds, window = avg_window, n_start = n_start,
                                  output_path_plot = output_path,
                                  plot_date = datestr)
        
        #calculate the frequency of nans
        ds_nan = check_nan_freq(ds, window = avg_window, 
                                savepath = Path(fr"D:\HEFEXIII\Tower\L2\nan_freq\{filename}_NaN.nc"))
        
        #plot nan freq
        plot_nan_freq(ds_nan, savepath = Path(r"D:\HEFEXIII\plots\tower\overview_general\data_eval"))
        
        print("nan frequency calculated, stored and plotted, finish quality control")
        
        #free some storage
        del ds_nan
        
        #back to storage list
        ds_list[i] = ds
        
        #save the daily files
        ds.to_netcdf(savepath_qc /fr"{filename}_{datestr}.nc" )
        ds_spikes.to_netcdf(savepath_qc / fr"{filename}_{datestr}_spikes.nc")
        
        print(f"despiking finished for {datestr}...proceed")
        
      
    #save in storage dict
    stor_dict[filename] = ds_list


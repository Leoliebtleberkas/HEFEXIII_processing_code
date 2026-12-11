# -*- coding: utf-8 -*-
"""
Created on Tue Feb 24 08:52:07 2026

@author: leopo

functions needed for 3D wind component coordinate rotations
"""

#import packages
from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd
from matplotlib import pyplot as plt
from metpy.units import units
from metpy.calc import wind_direction, wind_speed
#%%helpers
def false_ratio(
        ds, h, threshold_pitch = 10, threshold_roll = 10
):
    '''
    function for identifying error values of pitch and roll angles based on thresholds.
    thresholds have to be identified, e.g. by plotting and visually identifying!
    prints the percentage of identified error values

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing "Pitch" and "Roll" angles and a heights coordinate.
        Function wont work if one is missing
    threshold_pitch : float or int, optional
        threshold in degrees for pitch angle error values. The default is 10.
    threshold_roll : float or int, optional
        threshold in degrees for roll angle error values. The default is 10.

    Returns
    -------
    None. Prints the percentage of error values only

    '''
    for h in ds.heights:
        dsh = ds.sel(heights = h)
        outliers_pitch = dsh["Pitch"].where(
            np.abs(dsh["Pitch"]) >= threshold_pitch).dropna(dim = "time")
        outliers_roll = dsh["Roll"].where(
            np.abs(dsh["Roll"]) >= threshold_roll).dropna(dim = "time")
        perc_pitch = len(outliers_pitch) / len(dsh["Pitch"])
        perc_roll = len(outliers_roll) / len(dsh["Roll"])
        print(f"height {h.values}: false ratio Pitch, {threshold_pitch}° threshold: {perc_pitch}")
        print(f"height {h.values}: false ratio roll, {threshold_roll}° threshold: {perc_roll}")


def correct_roll_pitch(
        ds, threshold_pitch = 10, threshold_roll = 10
):
    '''
    threshold based cleaning of pitch and roll angles of met. sensors. 
    was used for metek-uSonics from HEFEXIII 

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing variables "Pitch" and "Roll".
    threshold_pitch : float or int, optional
        threshold in degrees for pitch angle error values. These values
        will be removed and filled with forward and backward fill. The default is 10.
    threshold_roll : float or int, optional
        threshold in degrees for roll angle error values. These values
        will be removed and filled with forward and backward fill. The default is 10.

    Returns
    -------
    ds : xr.Dataset
        dataset with cleaned pitch and roll angles

    '''
    
    ds["Pitch"] = ds["Pitch"].where(np.abs(ds["Pitch"]) <= threshold_pitch, np.nan)
    ds["Roll"] = ds["Roll"].where(np.abs(ds["Roll"]) <= threshold_roll, np.nan)
    
    #backwards fill
    ds["Pitch"] = ds["Pitch"].bfill(dim = "time")
    ds["Pitch"] = ds["Pitch"].ffill(dim = "time")
    ds["Roll"] = ds["Roll"].bfill(dim = "time")
    ds["Roll"] = ds["Roll"].ffill(dim = "time")
    return ds

def clean_compass_return_mean(
        ds, threshold_low = 90, threshold_upper = 120
):
    '''
    function for cleaning compass data and returning the average over height, 
    in case of multiple observation heights. Was used for gill compasses of HEFEXIII

    Parameters
    ----------
    ds : xr.Dataset
        dataset containing "Compass" variable with heights coordinate.
    threshold_low : float or int
        lower boundary for valid values. Default is 90
    threshold_upper : float or int
        upper boundary for valid values. Default is 120

    Returns
    -------
    comp_mean : xr.Dataset
        cleaned compass data, averaged over all observation heights.

    '''
    ds["Compass"] = ds["Compass"].where((ds["Compass"] >= threshold_low) & 
                                        (ds["Compass"] <= threshold_upper), np.nan) 

    #calculate mean compass
    comp_mean = ds["Compass"].mean(dim = "heights")
    
    return comp_mean

def calc_wdir(
        ds
):
    '''
    function for calculating wind direction

    Parameters
    ----------
    ds : xr.Dataset
        dataset containing u and v wind component in m/s.

    Returns
    -------
    ds : xr.Dataset
        dataset with new variable "Wdir" containing wind direction in °.

    '''
    ds["wdir"] = wind_direction(ds["u"] * units("m/s"), 
                           ds["v"] * units("m/s")).metpy.dequantify()
    
    return ds

def calc_wspeed(
        ds
):
    '''
    function for calculating wind speed.    

    Parameters
    ----------
    ds : xr.Dataset
        dataset with new variable "Wspd" containing wind speed in m/s.

    Returns
    -------
    ds : TYPE
        DESCRIPTION.

    '''
    ds["Wspd"] = wind_speed(ds["u"] * units("m/s"), 
                           ds["v"] * units("m/s"))
    
    return ds

#%% ---- main coordinate rotation functions ----
#three distinct functions, less confusion, all after Aubinet 2012 
#1. rotation around z-axis, correct offset from north-south (=yaw angle, R01)
def correct_zaxis(
        u, v, angle, degree = True
):
    '''
    
    Parameters
    ----------
    u : array-like
        raw u component wind data.
    v : array-like
        raw v component wind data.
    angle : int or float
        angle for rotation around z-axis, can be in radian or degree.
    degree : Boolean, optional
        if True treat the given angle as value in degree, otherwise as radian.
        The default is True.

    Returns
    -------
    u_rot : array-like
        rotated u-component.
    v_rot : array-like
        rotated v-component.

    '''
    if degree:
        #in radian and negative because counter-clockwise rotation
        angle = np.deg2rad(angle)
    #calculation
    u_rot = u * np.cos(angle) + v * np.sin(angle)
    v_rot = -1 * u * np.sin(angle) + v * np.cos(angle)
    return u_rot, v_rot
   
   
#2. rotation around y-axis, offset from vertical in y-dir 
def correct_yaxis(
        u, w, angle, degree = True
):
    '''
    
    Parameters
    ----------
    u : array-like
        raw u component wind data.
    w : array-like
        raw w component wind data.
    angle : int or float
        angle for rotation around y-axis, can be in radian or degree.
    degree : Boolean, optional
        if True treat the given angle as value in degree, otherwise as radian.
        The default is True.

    Returns
    -------
    u_rot : array-like
        rotated u-component.
    w_rot : array-like
        rotated w-component.

    '''
    if degree:
        #in radian
        angle = np.deg2rad(angle)
    #calculation
    u_rot = u * np.cos(angle) + w * np.sin(angle)
    w_rot = -1 * u * np.sin(angle) + w * np.cos(angle)
    return u_rot, w_rot

#3. rotation around x-axis, offset from vertical in x-dir
def correct_xaxis(
        v, w, angle, degree = True
):
    '''
    
    Parameters
    ----------
    v : array-like
        raw v component wind data.
    w : array-like
        raw w component wind data.
    angle : int or float
        angle for rotation around x-axis, can be in radian or degree.
    degree : Boolean, optional
        if True treat the given angle as value in degree, otherwise as radian.
        The default is True.

    Returns
    -------
    v_rot : array-like
        rotated v-component.
    w_rot : array-like
        rotated w-component.

    '''
    if degree:
        #in radian
        angle = np.deg2rad(angle)
    #calculation
    v_rot = v * np.cos(angle) + w * np.sin(angle)
    w_rot = -1 * v * np.sin(angle) + w * np.cos(angle)
    return v_rot, w_rot


def main_rotation(
        ds_3D, ds_2D, filename, threshold_pitch = 10, threshold_roll = 10, 
        savepath = None, storage_list = None
):
    
    #define a storage for daily files
    if storage_list is None:
        storage_list = []
        
    #loop over day --> more convenient
    for date, ds in ds_3D.resample(time = "1D", label = "left", closed = "right"):
        
        #save date string for later use
        datestr = pd.Timestamp(date).strftime("%Y-%m-%d")
        
        #select same day from gill 2D data/compass data
        ds_compass = ds_2D.sel(time = datestr)
        
    
        #apply threshold correction to 3D sonic Roll and Pitch angle
        ds = correct_roll_pitch(ds, 
                                threshold_pitch=threshold_pitch,
                                threshold_roll=threshold_roll)
        
        #clean compass data from 2D sonics
        comp_mean = clean_compass_return_mean(ds_compass)
    
        #extend compass data to same timesteps as 3D sonic data
        compass_highfreq = comp_mean.interp(time = ds.time)
        ds["Compass"] = compass_highfreq
        
        #apply rotations
        #Metek 3D sonic uses same Roll/Pitch convention as equations in Aubinet et al. 2012
        #need to give the inverse of the observed angle (i.e. * (-1))
        #because we want correct/reverse the observed tilt
        
        u,v,w = ds["u"], ds["v"], ds["w"]
        
        #around z
        u, v = correct_zaxis(u, v, ds["Compass"])
        #around y
        u, w = correct_yaxis(u, w, -1*ds["Roll"])
        #around z
        v, w = correct_xaxis(v, w, -1*ds["Pitch"])
        
        #back in dataset
        ds["u"] = u
        ds["v"] = v
        ds["w"] = w
        
        #put in storage list
        storage_list.append(ds)
        
        #save rotated data
        if savepath is not None:
            ds.to_netcdf(savepath / fr"{filename}_{datestr}.nc")
            print(f"Rotation for {datestr} completed...next")
            
        else: 
            print("Succesful rotation but no Path for saving the data given" \
                  "Will not continue, but cou can check returned data!")
            return storage_list
            break
        
    return storage_list


#%% visualization functions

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
    
    
def plot_sector_windcomponent(
    velocity, direction, title, label, figsize = (8, 4), ax = None,
    savepath = None
):
    if ax is None:
        fig, ax = plt.subplots(figsize = figsize)
        
    ax.scatter(direction, velocity)
    
    ax.set_ylabel(label)
    ax.set_xlabel("direction (°)")
    
    ax.set_title(title)
    
    if savepath is None:
        plt.show()
    else:
        plt.savefig(savepath, bbox_inches = "tight")
                                  
    
def plot_wind_circ_freq(
        velocity, direction, title, levels=levels,
        label="w", figsize=(8, 8), fontsize=12,
        dir_bins=72, spd_bins=50  # 72 bins = 5° pro bin
):
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})

    # Bins definieren
    dir_edges = np.linspace(0, 360, dir_bins + 1)
    spd_edges = np.linspace(levels[0], levels[-1], spd_bins + 1)

    # 2D-Histogramm
    H, _, _ = np.histogram2d(direction, velocity, bins=[dir_edges, spd_edges])

    # Gitter für pcolormesh
    dir_mid = np.deg2rad((dir_edges[:-1] + dir_edges[1:]) / 2)
    dir_rad_edges = np.deg2rad(dir_edges)

    # H hat shape (dir_bins, spd_bins) → transpose für pcolormesh (spd, dir)
    H = np.ma.masked_where(H == 0, H)  # leere Zellen transparent

    mesh = ax.pcolormesh(
        dir_rad_edges, spd_edges, H.T,
        cmap="YlOrRd", shading="flat"
    )

    # Colorbar
    plt.colorbar(mesh, ax=ax, pad=0.1, label="Häufigkeit")

    # Achsen
    ax.set_theta_zero_location("N")   # 0° oben (Norden)
    ax.set_theta_direction(-1)         # Uhrzeigersinn (meteorologische Konvention)
    ax.set_rticks(levels)
    ax.set_rlabel_position(-22.5)
    ax.grid(True)
    ax.set_title(title, pad=15, fontsize=fontsize)

    plt.show()
    
#histogram wind direction
def wind_hist(
        wind_dir, label, bins = 36,
        title = "Direction Distribution", savepath = None
):
    fig, ax = plt.subplots(figsize = (10, 3))
    
    ax.hist(wind_dir, bins = bins,
               label = label) 
    
    
    plt.legend()
    plt.title(f"{label} {title}")
    
    #save
    plt.tight_layout()
    
    if savepath:
        plt.savefig(Path(r"D:\HEFEXIII\plots\tower\winddirhist_check") / 
                    f"{title.replace(" ", "")}_{label}_xr.png")
        plt.close()
    else:
        plt.show()
        
def plot_angles(
        ds
):
    
    nrows = len(ds.heights)
    
    fig, axs = plt.subplots(nrows = nrows, ncols = 2, figsize = (10, 12))
    
    for i, h in enumerate(ds.heights):
        ds_h = ds.sel(heights = h)
        for j, var in enumerate(["Pitch", "Roll"]):
            ax = axs[i,j]
            ax.scatter(ds.time, ds_h[var], s = 0.1)
            
            ax.set_title(f"{var} - {h.values} m")
            
    plt.show()
    
    
#%% testing

# rotate into surface normal plane and calculate normal w component
def calculate_surface_normal_w(
        ds, alpha = 10, gamma = 6, wdir_min = 180, wdir_max = 200
):
    '''
    Selects observations within a wind direction range and calculates
    the wind component normal to the slope surface.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing variables "u", "v", "w", "wdir".
    alpha : float
        Direction the slope faces in degrees. Default is 10.
    gamma : float
        Slope inclination angle in degrees. positive means slope is descending
        towards north when looking from west (= turns anticlockwise)
        Default is 6.
    wdir_min : float
        Minimum wind direction for subsetting. Default is 180.
    wdir_max : float
        Maximum wind direction for subsetting. Default is 200.

    Returns
    -------
    ds_sub : xr.Dataset
        Subset dataset with additional variable "w_normal".
    '''
    
    # subset by wind direction
    # wdir kann über mehrere heights variieren → Mittelwert über heights für die Maske
    wdir_mean = ds["wdir"].mean(dim="heights")
    mask = (wdir_mean >= wdir_min) & (wdir_mean <= wdir_max)
    ds_sub = ds.sel(time=mask)
    
    
    u,v,w = ds_sub["u"], ds_sub["v"], ds_sub["w"]
    
    #around z
    u, v = correct_zaxis(u, v, alpha)
    #around x
    v, w = correct_xaxis(v, w, gamma)
    
    #back in dataset
    ds_sub["u"] = u
    ds_sub["v"] = v
    ds_sub["w_normal"] = w
    
    return ds_sub
        


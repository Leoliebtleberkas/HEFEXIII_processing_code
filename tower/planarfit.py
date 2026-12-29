# -*- coding: utf-8 -*-
"""
Created on Mon Feb  9 10:43:21 2026

@author: leopo

planarfit_windowmean: calculate sector-wise planar fit, where sector of 
the respective window is determined by mean wind direction of the window.
All Samples of one window get the same plane (b0, P) and yaw-angle.
"""

#import packages
import xarray as xr
import numpy as np
import pandas as pd
import re
from pathlib import Path
from matplotlib import pyplot as plt
from metpy.calc import wind_direction
from metpy.units import units
import os
os.chdir(r"C:\Users\leopo\PhD\glacier_space\HEFEXIII_processing_code\helper_functions")
#from helper_functions import despiking
from quality_control import (threshold_correction, despiking, 
                             remove_fragmentary_data, check_nan_freq)
from postprocess_plots import plot_nan_freq
from calculation_functions import (water_vapour_pressure_from_moistdensity,
                                   specific_humidity_from_mixing_ratio,
                                   dry_air_density,
                                   mixing_ratio_from_watervapour)

#%% if needed: wind sectors for sectorwise planar fit 
# --> matches flow distribution and topography at HEF
sectors = {
    "0.5": [(5, 95), (95, 145), (145, 235), (235, 5)],
    "1": [(5, 95), (95, 145), (145, 235), (235, 5)],
    "1.0": [(5, 95), (95, 145), (145, 235), (235, 5)],
    "3.0": [(5, 95), (95, 145), (145, 235), (235, 5)],
    "5.0": [(5, 95), (95, 145), (145, 235), (235, 5)],
    "8.5": [(5, 95), (95, 145), (145, 235), (235, 5)],
}

#%% plot functions for 3d-plane
# Define an event handler function. It takes an event object. This function will 
# be called whenever the event occurs.
def on_move(event):   
    # event ... only argument of the function
    
    # Checking whether the event occurs within the axes (ax) of the plot.
    if event.inaxes == ax:   
        # Updates the viewing angle of the 3D plot (ax) to its current elevation 
        # (elev) and azimuth (azim). This effectively maintains the current viewing 
        # perspective when the plot is being interactively rotated.
        ax.view_init(elev=ax.elev, azim=ax.azim)   
        
        # This line triggers the canvas to redraw itself. It ensures that any 
        # changes made to the plot (such as updating the viewing angle) are reflected 
        # in the displayed plot.
        fig.canvas.draw_idle()


# Function for plotting the the planar fit plane and all the values that 
# contributed to the computation of the plane. It will open a number of  
# interactive figures equal to the number of sonics present at the station  
# under investigation. Once the interactive figures are opened, they can be 
# easily saved as png files.
def plot_pf_plane(ds_unrot_wind, b0, b1, b2, output_path):
    # df_unrot_wind ... pandas data frame containing all the unrotated mean wind components in a sequence of u, v, w
    # b0, b1, b2 ... b coefficients

    # Linear regression plane
    u = ds_unrot_wind["u"].values
    v = ds_unrot_wind["v"].values
    w = ds_unrot_wind["w"].values
    u_plane = np.linspace(u.min(), u.max(), len(u))
    v_plane = np.linspace(v.min(), v.max(), len(v))
    u_plane, v_plane = np.meshgrid(u_plane, v_plane)
    w_plane = b0 + b1 * u_plane + b2 * v_plane
            
    # Create a 3D plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
             
    # Plot the scatter plot
    ax.scatter(u, v, w, c='b', marker='o', label='Data Points', s = 1)
        
    # Plot the regression plane
    ax.plot_surface(u_plane, v_plane, w_plane, alpha=0.4, cmap='viridis', label='Regression Plane')
        
    # Set the initial elevation and azimut angles
    ax.view_init(elev=0, azim=180)
        
    # Add the points to the plane
    for i in range(len(ds_unrot_wind.time)):
        u_point, v_point, w_point = u[i], v[i], w[i]
        ax.plot([u_point, u_point], [v_point, v_point],
                [w_point, b0 + b1 * u_point + b2 * v_point], 
                color='red', linewidth=0.5)
            
    # Get the limits for each axis
    x_limits = ax.get_xlim()
    y_limits = ax.get_ylim()
    z_limits = ax.get_zlim()
        
    # Determine the maximum range among all axes
    max_range = max([
        x_limits[1] - x_limits[0],
        y_limits[1] - y_limits[0],
        z_limits[1] - z_limits[0]
    ])
        
    # Set the same scale for all three axes
    mid_x = np.mean(x_limits)
    mid_y = np.mean(y_limits)
    mid_z = np.mean(z_limits)
        
    ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
    ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
    ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
        
    # This line connects the on_move function to the 'motion_notify_event' event 
    # of the figure canvas (fig.canvas). This means that whenever the mouse is 
    # moved over the plot, the on_move function will be called, allowing for 
    # interactive manipulation of the plot.
    fig.canvas.mpl_connect('motion_notify_event', on_move)
        
    # Add labels with overlines and units
    ax.set_xlabel(r'$\overline{u}$ [m s$^{-1}$]')
    ax.set_ylabel(r'$\overline{v}$ [m s$^{-1}$]')
    ax.set_zlabel(r'$\overline{w}$ [m s$^{-1}$]')
                
    #make directory and save
    #output_path = Path(output_path)
    #output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
        
#%% PLANAR FIT AFTER WILZCAK 2001

#1. DEFINITIONS:
#   - Rotation angle around y = alpha
#   - Rotation angle around x = beta
#   - Rotation angle around z = gamma  

#2. BASIC PRINCIPLE:
#   rotate the 3-D wind vector in a "mean streamline coordinate system" 
#   = into a plane which is parallel to the mean streamlines/sfc parallel
#   u_p = P*(u_m - c) with 
#   - u_p = wind vector in mean streamline coordinate system, not rotated in mean wind
#   - u_m = measured wind vector
#   - P = partial rotation matrix, which rotates u_m so that new z-axis perpendicular to streamlines
#   - c = mean instrument offset error

# ---> vertical wind should average to zero over long period, need to find P for that
#      leads to linear regression equation: 
#      w_m = c3 - p31/p33 * u_m - p32/p33 * v_m = b0 + b1 * u_m + b2 * v_m
# ---> need to find b0,b1,b2 to get p31, p32, p33 which give beta and gamma, e.g.:
#      tan(beta) = -p32/p33, sin(alpha) = p31 (see Wilzcak 2001 for equations) 

#      use alpha, beta to rotate wind data in mean streamline coordinate system
#      for single averaging intervalls: rotate into intervall mean wind
#      ---> alpha = arctan(v_p/u_p)   

#3. REQUIREMENTS:
#   Method only applicable to data when Anemometer is not moved. 
#   ---> Solved that by creating the L2 dataset
#   For determination of b0, b1, b2: 
#   neglect small wind speeds < 1 m/s ---> can lead to unrealistically large pitch


#%%

def planar_fit_coefficients(uvw0):
    """ Function to determine regression coeff_tempicients b for calculating 
        rotation angles using planar fit method (Wilczak et al. 2001)

        INPUT:
        uvw0m ... avg wind components (xarray dataset)
                 u - 1st column, v - 2nd column, w - 3rd column

        OUTPUT:
        bb ... b coefficients from solving set of equations (eq. 48)
    """


    # b coefficients (solve eq. 48)
    if "time" in uvw0.coords:
        nn = len(uvw0.time)
    else:
        nn = 1
    su  = uvw0["u"].sum().values
    sv  = uvw0["v"].sum().values
    sw  = uvw0["w"].sum().values
    suv = (uvw0["u"] * uvw0["v"]).sum().values
    suw = (uvw0["u"] * uvw0["w"]).sum().values
    svw = (uvw0["v"] * uvw0["w"]).sum().values
    su2 = (uvw0["u"]**2).sum().values
    sv2 = (uvw0["v"]**2).sum().values

    lhs = np.array([[nn, su, sv],
                    [su, su2, suv],
                    [sv, suv, sv2]])
    rhs = np.array([sw, suw, svw])
    bb = np.linalg.solve(lhs, rhs)

    return bb


def get_rotation_matrix(
        bb
):
    '''
    Parameters
    ----------
    bb : XARRAY DATASET with dimension "heights"
        the coefficients (from eq.48 Wilzcak et al. 2001)

    Returns
    -------
    P : XARRAY DATASET with dimension "heights"
        The partial rotation matrices for every height.
    alpha : FLOAT
        rotation angle around y.
    beta : FLOAT
        rotation angle around x.
    '''
    
    
    b0, b1, b2 = bb[0], bb[1], bb[2]

    #get coefficients of partial rotation matrix P
    denom = np.sqrt(b1**2 + b2**2 + 1)
    p31 = -1 * b1 / denom
    p32 = -1 * b2 / denom
    p33 = 1 / denom

    #angles
    tanbeta = -1 * p32 / p33
    sinbeta = -1 * p32 / np.sqrt(p32**2 + p33**2)
    cosbeta = p33 / np.sqrt(p32**2 + p33**2)
    sinalpha = p31
    cosalpha = np.sqrt(p32**2 + p33**2)

    #angles in return arrays
    alpha = np.rad2deg(np.arcsin(sinalpha))
    print(f"rotation angle around y, alpha: {alpha}°")
    beta = np.rad2deg(np.arcsin(sinbeta))
    print(f"rotation angle around x, beta: {beta}°")
    
    # p coefficients (eq. 42)
    denom = np.sqrt(bb[1]**2 + bb[2]**2 + 1)
    p31 = -bb[1] / denom
    p32 = -bb[2] / denom
    p33 = 1 / denom
    pp = np.array([p31, p32, p33])

    #rotation matrix C (around x)
    C = np.array([[1,       0,            0],
                  [0, cosbeta, -1 * sinbeta],
                  [0, sinbeta,      cosbeta]])
    #rotation matrix D (around y)
    D = np.array([[     cosalpha, 0, sinalpha],
                  [            0, 1,        0],
                  [-1 * sinalpha, 0, cosalpha]])
    
    #partial rotation matrix P
    P = np.matmul(np.transpose(D), np.transpose(C))
    
    return P, alpha, beta

def get_gamma_rotation_M(
        u_mean, v_mean
):
    
    #rotation angle around z (gamma)
    gamma = np.arctan2(v_mean, u_mean)
    
    #rotation matrix around z 
    if np.isscalar(gamma):
        M = np.zeros((1, 3, 3))
        M[0, 0, 0] = np.cos(gamma)
        M[0, 0, 1] = np.sin(gamma)
        M[0, 1, 0] = -np.sin(gamma)
        M[0, 1, 1] = np.cos(gamma)
        M[0, 2, 2] = 1
        
    else:
        gamma = np.asarray(gamma)
        M = np.zeros((len(gamma), 3, 3))
        M[:, 0, 0] = np.cos(gamma)
        M[:, 0, 1] = np.sin(gamma)
        M[:, 1, 0] = np.sin(gamma) * (-1)
        M[:, 1, 1] = np.cos(gamma)
        M[:, 2, 2] = 1
    
    return gamma, M


#%% window-wise planar fit

# minimum number of windows needed to solve for b0, b1, b2
# (only the mathematical minimum, a robust plane needs far more windows)
MIN_WINDOWS = 3

def window_statistics(ds_h, window):
    """ Mean wind per averaging window (t0, t0 + window], as in main.py.

    Returns
    -------
    raw   : (3, n_samples) unrotated u, v, w
    edges : list of (start, end) sample indices of the windows
    times : window labels (right edge)
    means : (3, n_windows) mean over all samples --> wind direction and yaw
    means0: (3, n_windows) mean over samples with speed > 1 m/s --> coefficients
    """
    raw = np.vstack([ds_h[k].values for k in ["u", "v", "w"]])
    labels = ds_h.time.dt.round("1ms").dt.ceil(window).values
    times, start = np.unique(labels, return_index=True)   # time has to be sorted
    edges = list(zip(start, np.append(start[1:], labels.size)))

    spd = np.sqrt((raw**2).sum(axis=0))
    fast = spd > 1

    means = np.full((3, times.size), np.nan)
    means0 = np.full((3, times.size), np.nan)
    for i, (s, e) in enumerate(edges):
        block = raw[:, s:e]
        for j in range(3):
            if np.isfinite(block[j]).any():
                means[j, i] = np.nanmean(block[j])
        if fast[s:e].any():
            means0[:, i] = block[:, fast[s:e]].mean(axis=1)

    return raw, edges, times, means, means0


def windows_in_sector(means, sector):
    """ Boolean mask of the windows whose mean wind direction lies in the sector """
    start, end = sector[0], sector[1]

    if start == end:
        raise ValueError("sector has zero width!!!")

    #calculate wind direction of the window mean wind
    wdir = wind_direction(means[0]*units("m/s"),
                          means[1]*units("m/s")).m_as("degree")

    #select windows - first limit included, second excluded
    if start < end:
        return (wdir >= start) & (wdir < end)
    else:
        return (wdir >= start) | (wdir < end)


def print_window_count(stats, sectors):
    print("\n" + "="*60)
    print("number of windows per sector (by mean wind direction)")
    print("="*60)
    for height, (raw, edges, times, means, means0) in stats.items():
        print(f"height {height}: {times.size} windows in total")
        assigned = 0
        for sec in sectors[height]:
            in_sec = windows_in_sector(means, sec)
            usable = in_sec & np.isfinite(means0).all(axis=0)
            assigned += in_sec.sum()
            print(f"  sector {str(sec):>10}: {in_sec.sum():5d} windows, "
                  f"{usable.sum():5d} usable for the fit")
        print(f"  not assigned     : {times.size - assigned:5d} windows")
    print("="*60 + "\n")


def planar_fit_windowmean(
        ds_h, stats, sectors_h, height, output_plot = None
):
    """ Planar fit for one height. Returns uvw3 (3, n_samples) in the original
        time order. Windows without a fitted sector stay NaN.
    """
    raw, edges, times, means, means0 = stats
    uvw3 = np.full_like(raw, np.nan)

    for sec in sectors_h:
        print(f"execute planar fit for sector {sec}")
        in_sec = windows_in_sector(means, sec)
        fit = in_sec & np.isfinite(means0).all(axis=0)

        if fit.sum() < MIN_WINDOWS:
            print(f"WARNING: only {fit.sum()} usable windows in sector {sec}"
                  f" --> skip, {in_sec.sum()} windows stay NaN")
            continue

        #get planar fit coefficients b0, b1, b2 from the window means
        uvw0m = xr.Dataset(
            {k: ("time", means0[j, fit]) for j, k in enumerate(["u", "v", "w"])},
            coords={"time": times[fit]}
        )
        bb = planar_fit_coefficients(uvw0m)
        b0, b1, b2 = bb[0], bb[1], bb[2]

        #plot the plane through unrotated data, use a sample of 500 points
        if output_plot:
            sec_name = f"{sec[0]}-{sec[1]}"
            plot_file = output_plot / (f"planarfit_{str(height).replace('.', '')}"
                                       f"_sector{sec_name}_xr.png")
            candidates = np.concatenate(
                [np.arange(*edges[i]) for i in np.where(fit)[0]])
            candidates = candidates[np.sqrt((raw[:, candidates]**2).sum(axis=0)) > 1]
            random_idx = np.random.choice(candidates,
                                          size=min(500, candidates.size),
                                          replace=False)
            plot_pf_plane(ds_h.isel(time=random_idx), b0, b1, b2, plot_file)

        #get partial rotation matrix P (x and y axis rotation)
        P, alpha, beta = get_rotation_matrix(bb)

        #one yaw angle per window, from the mean of ALL samples of the window
        offset = np.array([0.0, 0.0, b0])
        uvw2_mean = np.matmul(P, means[:, in_sec] - offset[:, None])
        gamma, M = get_gamma_rotation_M(uvw2_mean[0], uvw2_mean[1])

        #rotate every window of this sector as a whole
        for MM, i in zip(M, np.where(in_sec)[0]):
            s, e = edges[i]
            #substract systematic offset, rotate around x and y, then around z
            block = np.matmul(P, raw[:, s:e] - offset[:, None])
            uvw3[:, s:e] = np.matmul(MM, block)

        print(f" planar fit for height {height} and sector {sec} done")

    return uvw3

#%% helpers
def merge_to_dataset(
        uvw3, uvw_raw
):
    
    ds_uvw3 = xr.Dataset(
        {"u": (("time",), uvw3[0, :]),
         "v": (("time",), uvw3[1, :]),
         "w": (("time",), uvw3[2, :])
         },
        coords={"time": uvw_raw.time}
        )
    
    return ds_uvw3

#%% main function which executes planar fit step by step and saves data
def execute_planar_fit(ds, averaging_intervall = "30min", sectors = None,
                       output_plot = None, datapath = None, ret = None,
                       calculate_moisture_variables = False):

    if not sectors:
        raise ValueError("planarfit_windowmean needs wind sectors")
    if averaging_intervall in [None, "whole_data"]:
        raise ValueError("planarfit_windowmean needs an averaging intervall")

    #window means for all heights first --> overview of windows per sector
    stats = {}
    for h in ds.heights:
        ds_h = ds[["u", "v", "w"]].sel(heights = h)
        stats[str(h.values)] = window_statistics(ds_h, averaging_intervall)
    print_window_count(stats, sectors)

    if output_plot:
        os.makedirs(output_plot, exist_ok=True)

    #storage lists
    uvw3_list_height = []
    heights_list = list(ds.heights.values)
    for h in ds.heights:
        ds_h = ds[["u", "v", "w"]].sel(heights = h)
        print(f"sectorwise planar fit for height {h.values}\n"
              f" sectors are: {sectors[str(h.values)]}")

        uvw3 = planar_fit_windowmean(ds_h, stats[str(h.values)],
                                     sectors[str(h.values)],
                                     height=h.values,
                                     output_plot = output_plot)

        uvw3_list_height.append(merge_to_dataset(uvw3, ds_h))

    #concatenate lists to dataset again
    #uvw2_all = xr.concat(uvw2_list_height, dim=pd.Index(heights_list, name="heights"))
    uvw3_all = xr.concat(uvw3_list_height, dim=pd.Index(heights_list, name="heights"))
    
    #reindex to original time
    #uvw2_all = uvw2_all.reindex(time = ds.time)
    uvw3_all = uvw3_all.reindex(time = ds.time)
    
    #add temperature if it existed in original dataset
    if "Ts" in ds.data_vars:
        uvw3_all["Ts"] = ds["Ts"]
    #additional moisture variables
    additional_variables = ["q", "rho_v", "p", "wv", "Tair", "rho_ideal"]
    for var in additional_variables:
        if var in ds.data_vars:
            uvw3_all[var] = ds[var]

    #get frequency for saving 
    seconds = ds.time.diff("time").median().values / np.timedelta64(1, "s")
    freq_str = f"{round(1/seconds)}Hz"
    
    # calculate additional moisture variables if not already present
    # ---- ATTENTION: FUNCTIONS USE FIXED DEFAULT UNITS. ERROR IF DATA HAS DIFFERENT
    if all(v in uvw3_all.data_vars for v in ["p", "rho_v", "Tair"]):
        
        if "e" not in uvw3_all.data_vars:
            uvw3_all["e"] = water_vapour_pressure_from_moistdensity(
                uvw3_all["rho_v"], uvw3_all["Tair"]
            )
        if "wv" not in uvw3_all.data_vars:
            uvw3_all["wv"] = mixing_ratio_from_watervapour(
                uvw3_all["e"], uvw3_all["p"]
            )
        if "q" not in uvw3_all.data_vars:
            uvw3_all["q"] = specific_humidity_from_mixing_ratio(uvw3_all["wv"])
        
        if "rho_d" not in uvw3_all.data_vars:
            uvw3_all["rho_d"] = dry_air_density(
                uvw3_all["p"], uvw3_all["e"], uvw3_all["Tair"]
            )
     

    # save data
    if datapath:
        os.makedirs(datapath, exist_ok=True)
    
        # assign every sample to a day: a day covers (00:00, 24:00], so the
        # sample at exactly midnight belongs to the previous day (consistent
        # with the averaging windows in window_statistics)
        day = (uvw3_all.time.dt.round("1ms") - np.timedelta64(1, "ms")).dt.date
    
        # iterate over unique days
        for date, daily_data in uvw3_all.groupby(day):
            # format date as YYYY-MM-DD string to append to filename
            date_str = date.strftime("%Y-%m-%d")
    
            if averaging_intervall:
                filename = f"metek_L3_{freq_str}_{averaging_intervall}_{date_str}.nc"
                # use smartflux prefix if additional variables are present in dataset
                if any(v in uvw3_all.data_vars for v in additional_variables):
                    filename = f"smartflux_L3_{freq_str}_{averaging_intervall}_{date_str}.nc"
            else:
                filename = f"metek_L3_{freq_str}_fixedsystem_{date_str}.nc"
                if any(v in uvw3_all.data_vars for v in additional_variables):
                    filename = f"smartflux_L3_{freq_str}_fixedsystem_{date_str}.nc"
    
            # write daily subset to netCDF file
            daily_data.to_netcdf(datapath / filename)
            print(f"saving of {filename} done!")
        
        #partial rotation (=without z-axis rotation)
        #filename = "metek_L3_partial_30Hz_orig.nc"
        #filepath = datapath / filename
        
        #if not filepath.exists():
        #    uvw2_all.to_netcdf(filepath)
        #else: 
        #    print(f"xy-rotated data already existing --> skip saving")
            
    if ret:
        return uvw3_all
    else:
        del uvw3_all
                
#%%execute planar fit
filepath = Path(r"D:\HEFEXIII\Tower\L2\daily_files_qc")

# Date pattern
date_pattern = r"\d{4}-\d{2}-\d{2}"

file_patterns = {
    "metek_20Hz":     f"metek_L2_20Hz_{date_pattern}.nc",
    "smartflux_20Hz": f"metek_L2_20Hz_smartflux_{date_pattern}.nc",
}


#windows = ["1min", "5min", "2h", "whole_data"]
windows = ["30min"]

for key, pattern in file_patterns.items():
    # find matching data, exclude _spikes
    matched_files = sorted(
        f for f in filepath.glob("metek_L2_20Hz*.nc")
        if re.fullmatch(pattern, f.name) and "_spikes" not in f.name
    )

    if not matched_files:
        print(f"[{key}] No data found.")
        continue

    print(f"[{key}] {len(matched_files)} data found:")
    for f in matched_files:
        print(f"  {f.name}")

    # combine to one dataset
    data = xr.open_mfdataset(
        matched_files,
        combine="by_coords",   
        parallel=False,         
    ).compute()

    print(f"[{key}] Dataset loaded: {data.dims}\n")
#for file in [smartflux_20Hz, metek_20Hz]:
    #data = xr.open_dataset(filepath / file)
    
    #data = data.sel(heights = 0.5)
    #data = data.drop_vars("q")
    variables = ["u", "v", "w", "Ts"]
    additional_variables = ["Tair", "p", "rho_v", "rho_ideal", "q", "wv", "e"]
    
    
    for v in additional_variables:
        if v in data.data_vars:
            variables.append(v)
    
    ds = data[variables]#.astype("float32")
    for averaging_intervall in windows:

        execute_planar_fit(ds, averaging_intervall = averaging_intervall, 
                           sectors = sectors,
                           output_plot = Path(r"D:\HEFEXIII\plots\tower\planar_fit_planes\v2\PF_windowmean"),
                           datapath = Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files_windowmean"))


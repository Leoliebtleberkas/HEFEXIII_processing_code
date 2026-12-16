# -*- coding: utf-8 -*-
"""
Created on Thu Feb 26 14:27:01 2026

@author: leopo
"""

#import packages
import xarray as xr
import numpy as np
from pathlib import Path

#%%constants
Lv = 2.5e6     #J/(kg*K)
cp = 1004.67   #J/kg
Rd = 287.15    #J(kg*K)
Rv = 461.5     #J/(kg*K)  

#%%flux correction functions
#sensible heat flux
def SND_correction(
        meanT, moisture_flux, inC = True
):
    
    if inC:
        meanT = meanT+273.15
        
    corr = -0.51 * meanT * moisture_flux
    
    return corr


#latent heat flux
def WPL_correction(
        rho_v_mean, rho_d_mean, meanT, wT, wrho_v, mu = 1.6077, inC = True
):
    
    if inC:
        meanT = meanT+273.15
        
    sigma = rho_v_mean / rho_d_mean
    
    corr = (rho_v_mean/meanT)*wT + mu*sigma*wrho_v + mu*sigma*(rho_v_mean/meanT)*wT
    
    return corr

#gas constant of moist air with specific humidity in kg/kg
def calc_gas_constant(
        q
):
    '''
    calculates gas constant of moist air

    Parameters
    ----------
    q : float
        specific humidity in kg/kg.

    Returns
    -------
    R : float
        calculated gas constant [J/(kg*K)] of moist air.

    '''
    R = (1 - q) * Rd + q * Rv
    
    return R

#specific heat of moist air
def calc_spec_heat(
        q
):
    '''
    
    calculates specific heat of moist air
    Parameters
    ----------
    q : float
        specific humidity in kg/kg.

    Returns
    -------
    cp_moist : float
        specific heat [J/kg] of moist air.

    '''
    cp_moist = cp * (1 + 0.84 * q)
    
    return cp_moist

#temperature dependend vaporization enthalpie 
def calc_Lv(
        T 
):
    '''
    

    Parameters
    ----------
    T : float
        temperature in °C or Kelvin.

    Returns
    -------
    Lv_t : float
        temperature dependent vaporization enthalpie [J/(kg*K)].

    '''
    #convert to Kelvin if needed
    if T.mean() < 200:
        T = T +  273.15
        
    Lv_t = Lv + (1850 - 4200) * (T - 273.15)
    
    return Lv_t


# get additional data of smartflux for flux corrections etc. for single days
def get_additional_data(
        date_str,
        folder=r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files",
        file_prefix="smartflux_L3_20Hz_30min",
        window="30min"
):
    filepath = Path(folder) / f"{file_prefix}_{date_str}.nc"
    
    if not filepath.exists():
        print(f"No smartflux file found for {date_str} --> skipping flux correction")
        return None
    
    ds_moisture = xr.open_dataset(filepath)
    print(f"Additional data for flux corrections loaded for {date_str}...")
    
    return ds_moisture



#dynamic sensible heat flux
def calc_dynamic_sensible_heat(
        wT, air_density, cp = 1004.67
):
    H = air_density * cp * wT
    
    return H

#dynamic latent heat flux from w'q' in m/s * g/kg or m/s * kg/kg
def calc_dynamic_latent_heat(
        wq, air_density, Lv = 2.5e6
):
    LE = air_density * Lv * wq
    
    return LE

#main flux correction function
def correct_fluxes(
        ds_flux, window, date_str, ds_moisture = None, var_moisture_flux = "wq", var_temperature_flux = "wT",
        var_WPL_moisture = "wrho_v", var_total_air_density = "rho_ideal"
        ):
    
    if ds_moisture is None:
        #load dataset with moisture variables
        ds_moisture = get_additional_data(date_str=date_str, window=window)
        
        # no smartflux file available for this day --> skip correction
        if ds_moisture is None:
            return ds_flux
        
        ds_moisture = ds_moisture.sel(time=slice(ds_flux.time[0], ds_flux.time[-1]))
    
    #unit check
    if ds_moisture["rho_v"].mean() > 1:
        ds_moisture["rho_v"] = ds_moisture["rho_v"] / 1000
    
    #calculate needed mean values
    #ds_moisture["rho"] = ds_moisture["p"]*100 / ((ds_moisture["Tair"]+273.15) * Rd)
    if var_total_air_density is None:
        var_total_air_density = "rho"
        ds_moisture[var_total_air_density] = ds_moisture["rho_v"] + ds_moisture["rho_d"] 
        
    rho_v_mean = ds_moisture["rho_v"].resample(time = window, label = "right", 
                                           closed = "right").mean() 
    rho_d_mean = ds_moisture["rho_d"].resample(time = window, label = "right", 
                                           closed = "right").mean()
    rho_mean = ds_moisture[var_total_air_density].resample(time = window, 
                                                       label = "right", 
                                                       closed = "right").mean()
    
    
    #calculate flux corrections
    #do it twice 
    #1. SND
    corr_wT = SND_correction(ds_flux["meanT"], ds_flux[var_moisture_flux])
    ds_flux["wT_corr"] = ds_flux[var_temperature_flux] + corr_wT
    #1. WPL
    corr_wq = WPL_correction(rho_v_mean, rho_d_mean, 
                             ds_flux["meanT"], ds_flux["wT_corr"], 
                             ds_flux[var_WPL_moisture]/1000)

    ds_flux["wq_corr"] = ds_flux["wq"] + corr_wq/rho_d_mean
    
    #2. SND
    corr_wT2 = SND_correction(ds_flux.meanT, ds_flux["wq_corr"])
    ds_flux["wT_corr2"] = ds_flux["wT_corr"] + corr_wT2
    #2. WPL
    corr_wq2 = WPL_correction(rho_v_mean, rho_d_mean, 
                              ds_flux["meanT"], ds_flux["wT_corr2"], 
                              ds_flux["wq_corr"]*rho_d_mean)
    ds_flux["wq_corr2"] = ds_flux["wq_corr"] + corr_wq2/rho_d_mean
    
    #in dynamic fluxes
    ds_flux["H"] = calc_dynamic_sensible_heat(wT = ds_flux[var_temperature_flux],
                                              air_density = rho_mean)
    ds_flux["LE"] = calc_dynamic_latent_heat(wq = ds_flux[var_moisture_flux],
                                             air_density = rho_mean)
    
    ds_flux["H_corr"] = calc_dynamic_sensible_heat(wT = ds_flux["wT_corr2"],
                                                   air_density = rho_mean)
    ds_flux["LE_corr"] = calc_dynamic_latent_heat(wq = ds_flux["wq_corr2"],
                                                  air_density = rho_mean)
    
    return ds_flux

#helper function which adds dynamic sensible heat calculated with 1m data to other levels
def add_dynamic_sensible_heat(
        wT, date_str, window, var_total_air_density = "rho_ideal",
        calc_specific_heat = False
):
    
    ds_smart = get_additional_data(date_str=date_str, window=window)
    
    if ds_smart is None:
        return xr.full_like(wT, np.nan)
    
    if calc_specific_heat:
        #check spec. humidity units
        if "q" in ds_smart.data_vars:
            if ds_smart["q"].mean() > 1:
                ds_smart["q"] = ds_smart["q"] / 1000
                
                #calculate specific heat capacity
                cp = calc_spec_heat(ds_smart["q"])
                
                cp_avg = cp.resample(time = window, label = "right",
                                     closed = "right").mean()
                cp_avg = cp_avg.reindex(time = wT.time).bfill(
                    dim = "time").ffill(dim = "time")
                cp_avg = cp_avg.squeeze()
    else:
        cp_avg = 1004.67 
    
    #check density units
    if ds_smart["rho_v"].mean() > 2:
        ds_smart["rho_v"] = ds_smart["rho_v"] / 1000
        
    if ds_smart["rho_d"].mean() > 2:
        ds_smart["rho_d"] = ds_smart["rho_d"] / 1000
        
    #check also for total air density (if exists)
    if var_total_air_density is not None:
        if ds_smart[var_total_air_density].mean() > 2:
            ds_smart[var_total_air_density] = ds_smart[var_total_air_density] / 1000
            
        rho = ds_smart[var_total_air_density]
        
    else:
        #calculate from moist and dry air_density
        rho = ds_smart["rho_v"] + ds_smart["rho_d"]
    
    
    #resample to window
    rho_avg = rho.resample(time = window, label = "right", closed = "right").mean()
    rho_avg = rho_avg.reindex(time = wT.time).bfill(dim = "time").ffill(dim = "time")
    rho_avg = rho_avg.squeeze()
    
    
    #calculate dynamic heat flux
    H = wT * rho_avg * cp_avg
    
    return H
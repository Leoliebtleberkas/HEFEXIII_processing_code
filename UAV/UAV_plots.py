# -*- coding: utf-8 -*-
"""
Created on Tue Sep  1 19:05:38 2026

@author: leopo
"""
#import
from matplotlib import pyplot as plt
import numpy as np

#%% helper: bin to height
def bin_profile(data_vals, alt_vals, bin_size):
    """Bin a 1D profile into height intervals, return (binned_data, bin_centers)."""
    bin_edges = np.arange(
        np.floor(alt_vals.min() / bin_size) * bin_size,
        np.ceil(alt_vals.max() / bin_size) * bin_size + bin_size,
        bin_size
    )
    bin_centers = bin_edges[:-1] + bin_size / 2
    binned = np.full(len(bin_centers), np.nan)
    for k, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
        mask = (alt_vals >= lo) & (alt_vals < hi) & np.isfinite(data_vals) & np.isfinite(alt_vals)
        if mask.sum() > 0:
            binned[k] = np.nanmean(data_vals[mask])
    return binned, bin_centers


#%%plot function to evaluate profiles
def plot_uav_profiles_bin(
        ds, var_dict, uav_color_dict, uav_marker_dict,
        figsize=(8, 12), nrows=2, ncols=2,
        fontsize=14, output_path=None, ncols_legend=None,
        sharey=True, xlim_dict=None, bin_dict=None
):
    """
    bin_dict : dict or None
        Dictionary with var: bin_size entries.
        bin_size can be a number (e.g. 10) or None (no binning).
        Special case: if "dir" is in var_dict, u and v are binned first
        and dir is recomputed from the binned components.
    """

    n_time = ds.dims.get("time", 0)
    if n_time > 1:
        raise ValueError("only possible to plot one time step")

    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, sharey=sharey)

    if len(var_dict) != len(axs.flatten()):
        raise ValueError("number of plotted variables has to agree with number of subplots!")

    if bin_dict is None:
        bin_dict = {var: None for var in var_dict}

    for i, var in enumerate(var_dict.keys()):

        ax = axs.flatten()[i]
        bin_size = bin_dict.get(var, None)

        for location in uav_color_dict.keys():

            # get AGL height for this location 
            agl_vals = ds["agl"].sel(location=location).values
            valid = np.isfinite(agl_vals)
            
            # skip location if no valid data
            if not np.any(valid):
                continue

            if var == "dir" and bin_size is not None:
                u_data = ds["u"].sel(location=location).values[valid]
                v_data = ds["v"].sel(location=location).values[valid]
                agl_valid = agl_vals[valid]

                #recompute wind direction
                u_binned, y = bin_profile(u_data, agl_valid, bin_size)
                v_binned, _ = bin_profile(v_data, agl_valid, bin_size)
                plot_vals = (np.degrees(np.arctan2(u_binned, v_binned)) + 180) % 360

            else:
                plot_vals = ds[var].sel(location=location).values[valid]
                agl_valid = agl_vals[valid]

                if bin_size is not None:
                    plot_vals, y = bin_profile(plot_vals, agl_valid, bin_size)
                else:
                    y = agl_valid

            if np.any(np.isfinite(plot_vals)):
                if location == "F309":
                    linestyle = "dashed"
                    marker = ">"
                    s = 10
                else:
                    linestyle = "solid"
                    marker = "."
                    s = 25

                if var == "dir":
                    ax.scatter(plot_vals, y, color=uav_color_dict[location],
                               label=location, s=s,
                               marker=marker)#uav_marker_dict[location])
                else:
                    ax.plot(plot_vals, y, color=uav_color_dict[location],
                            label=location, linewidth=3, linestyle=linestyle)

            ax.set_xlabel(var_dict[var], fontsize=fontsize)
            if var == "dir":
                ax.set_xticks([90, 180, 270, 360])
                ax.set_xlim(0, 360)

            ax.tick_params(axis="both", labelsize=fontsize - 2)

    if ncols_legend is None:
        ncols_legend = len(ds.location)

    fig.subplots_adjust(top=0.8)
    axs.flatten()[0].legend(fontsize=fontsize, loc="lower left", ncols=ncols_legend,
                            bbox_to_anchor=(0, 1.0), bbox_transform=axs.flatten()[0].transAxes,
                            frameon=False)

    axs.flatten()[0].set_ylabel("height (m AGL)", fontsize=fontsize)

    if xlim_dict:
        for j, var in enumerate(var_dict.keys()):
            if var in xlim_dict and xlim_dict[var] is not None:
                axs.flatten()[j].set_xlim(0, xlim_dict[var])

    for ax in axs.flatten():
        ax.grid(axis="y")

    if output_path is None:
        plt.show()
    else:
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()




def plot_uav_profiles(
        ds, var_dict, uav_color_dict, figsize = (8, 12), nrows = 2, ncols = 2,
        fontsize = 14, output_path = None, ncols_legend = None,
        sharey = True, agl = True, xlim_dict = None
):
    #only works for one time step
    n_time = ds.dims.get("time", 0)

    if n_time > 1:
        raise ValueError("only possible to plot one time step")
        
    fig, axs = plt.subplots(nrows=nrows, ncols = ncols, figsize = figsize,
                            sharey = sharey)
    
    #number of plot vars has to agree with number of subplots
    if len(var_dict) != len(axs.flatten()):
        raise ValueError("number of plottet variables has to agree with number of subplots!")
    
    for i,var in enumerate(var_dict.keys()):
        
        ax = axs.flatten()[i]
        
        for location in uav_color_dict.keys():
            
            plot_data = ds[var].sel(location = location).dropna(dim="alt")
            
            #alt. AMSL
            y = plot_data.alt
            
            #plot only if other values than NaN
            if plot_data.size > 0:
                
                #plot above surface
                if agl:
                    y = y - y[0]
                
                #actual plot
                ax.plot(plot_data, y, color = uav_color_dict[location],
                        label = location, linewidth = 2)
                
            #settings
            ax.set_xlabel(var_dict[var], fontsize = fontsize)
            #fixed ticks for wind direction
            if var == "dir":
                ax.set_xticks([90, 180, 270, 360])
                ax.set_xlim(0, 360)
                
            ax.tick_params(axis = "both", labelsize = fontsize-2)
            
    #external legend
    if ncols_legend is None:
        ncols_legend = len(ds.location)
        
    fig.subplots_adjust(top=0.8)
    axs.flatten()[0].legend(fontsize = fontsize, loc = "lower left", ncols = ncols_legend, 
                  bbox_to_anchor=(0, 1.0), bbox_transform = axs.flatten()[0].transAxes, 
                  frameon = False)
    
    #ylabel
    if agl:
        ylabel = r"height (m AGL)"
    else:
        ylabel = r"alt. (m AMSL)"
        
    axs.flatten()[0].set_ylabel(ylabel, fontsize = fontsize)
    
    #axis limits
    if xlim_dict:
        #wind speed
        if xlim_dict["spd"] is not None:
            axs.flatten()[0].set_xlim(0, xlim_dict["spd"])
        #wind direction
        if xlim_dict["dir"] is not None:
            axs.flatten()[1].set_xlim(0, xlim_dict["dir"])
        #temperature
        if xlim_dict["temp"] is not None:
            axs.flatten()[2].set_xlim(0, xlim_dict["temp"])
        #spec. humidity
        if xlim_dict["qv"] is not None:
            axs.flatten()[3].set_xlim(0, xlim_dict["qv"])
        
    #grid on
    for ax in axs.flatten():
        ax.grid(axis = "y")
    
    if output_path is None:
        plt.show()
        
    else:
        plt.savefig(output_path, bbox_inches = "tight")
        plt.close()
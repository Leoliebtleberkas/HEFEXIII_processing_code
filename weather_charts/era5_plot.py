"""
ERA5 Plotting Script
Reads ERA5 NetCDF files and creates weather maps for the DACH region.

Modular structure:
  - load_data()         : load and merge NetCDF files
  - get_field()         : extract a single variable at a given time and level
  - setup_map()         : create a Cartopy map with country borders
  - add_filled_contour(): filled contour plot (main variable)
  - add_contour_lines() : black contour lines with labels (second variable)
  - add_wind_quiver()   : wind arrows + reference arrow (third variable)
  - add_marker()        : mark a single coordinate point with a label
  - add_timestamp()     : timestamp label top-left
  - plot_weather_map()  : high-level function combining all of the above

Usage example at the bottom of this file.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import xarray as xr
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Directory containing the ERA5 NetCDF files
DATA_DIR   = r"D:\HEFEXIII\era5"

# Directory for saving plots
OUTPUT_DIR = Path(r"D:\HEFEXIII\plots\weather_charts\era5\europe")

# Figure size in inches
FIG_SIZE = (12, 8)

# Base font size – all text elements are defined relative to this
FONTSIZE = 12

# LambertConformal for the map (good proportions for DACH, no N-S squishing),
# PlateCarree for the data (regular lat/lon grid).
# Gridlines with draw_labels=True work correctly in recent Cartopy versions
# even with LambertConformal – labels appear only at the left and bottom edges.
MAP_PROJ  = ccrs.LambertConformal(central_longitude=11.5, central_latitude=47.5)
DATA_PROJ = ccrs.PlateCarree()

# Default marker location and label
DEFAULT_MARKER_LON   = 10.7713   # HEF longitude
DEFAULT_MARKER_LAT   = 46.8018   # HEF latitude
DEFAULT_MARKER_LABEL = "HEF"

# ---------------------------------------------------------------------------
# Color maps per variable
# ---------------------------------------------------------------------------

CMAPS = {
    "z"    : "viridis",
    "gph"  : "viridis",
    "t"    : "RdBu_r",
    "t_c"  : "RdBu_r",   # temperature in °C
    "u"    : "RdBu_r",
    "v"    : "RdBu_r",
}

# Human-readable labels and units per variable
VAR_LABELS = {
    "z"    : ("Geopotential",         "m²/s²"),
    "gph"  : ("Geopotential Height",  "m"),
    "t"    : ("Temperature",          "°C"),
    "u"    : ("U-wind",               "m/s"),
    "v"    : ("V-wind",               "m/s"),
}

# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------

def load_data(data_dir=DATA_DIR):
    """
    Load all ERA5 NetCDF files from data_dir and merge them into one dataset.

    Returns
    -------
    xr.Dataset
    """
    nc_files = sorted(Path(data_dir).glob("era5_europe_*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No ERA5 NetCDF files found in {data_dir}")

    print(f"Loading {len(nc_files)} file(s):")
    for f in nc_files:
        print(f"  {f.name}")

    ds = xr.open_mfdataset(nc_files, combine="by_coords")

    # Rename valid_time → time for convenience
    if "valid_time" in ds.dims and "time" not in ds.dims:
        ds = ds.rename({"valid_time": "time"})

    print(f"Dataset loaded. Time steps: {ds.time.values}")
    return ds


# ---------------------------------------------------------------------------
# 2. Field extraction
# ---------------------------------------------------------------------------

def get_field(ds, variable, time, level_hpa):
    """
    Extract a 2-D field from the dataset for a given time and pressure level.
    Temperature is automatically converted from K to °C.

    Parameters
    ----------
    ds        : xr.Dataset
    variable  : str    variable name, e.g. "t", "gph", "u", "v"
    time      : str    ISO format "YYYY-MM-DDTHH:MM" or datetime object
    level_hpa : int    pressure level in hPa

    Returns
    -------
    xr.DataArray  2-D field (latitude × longitude)
    """
    # gph is computed on-the-fly from z to avoid NaN issues caused by
    # multi-file merging. Redirect the lookup to "z" and scale afterwards.
    source_var = "z" if variable == "gph" else variable

    if source_var not in ds:
        available = list(ds.data_vars)
        raise KeyError(f"Variable '{source_var}' not found. Available: {available}")

    # Identify the pressure-level dimension name
    level_dim = None
    for dim in ["pressure_level", "level", "plev"]:
        if dim in ds[source_var].dims:
            level_dim = dim
            break
    if level_dim is None:
        raise ValueError(f"No pressure-level dimension found for '{source_var}'.")

    # Support both "time" and "valid_time"
    time_dim = "time" if "time" in ds[source_var].dims else "valid_time"

    field = ds[source_var].sel(
        {level_dim: level_hpa}, method="nearest"
    ).sel({time_dim: time}, method="nearest")

    # Convert temperature from Kelvin to Celsius
    if variable == "t":
        field = field - 273.15
        field.attrs["units"] = "°C"
        field.attrs["long_name"] = "Temperature"

    # Compute geopotential height from geopotential z [m²/s²]
    if variable == "gph":
        field = field / 9.80665
        field.attrs["units"] = "m"
        field.attrs["long_name"] = "Geopotential Height"

    return field


# ---------------------------------------------------------------------------
# 3. Map setup
# ---------------------------------------------------------------------------

def setup_map(ax=None, extent=None):
    """
    Create (or configure) a Cartopy axes with country borders, coastlines
    and gridlines. Both map and data use PlateCarree for a fully rectangular,
    distortion-free layout within the DACH domain.

    Parameters
    ----------
    ax     : existing GeoAxes or None (creates a new figure+axes)
    extent : [lon_min, lon_max, lat_min, lat_max] in degrees

    Returns
    -------
    fig, ax
    """
    if ax is None:
        fig, ax = plt.subplots(
            figsize=FIG_SIZE,
            subplot_kw={"projection": MAP_PROJ}
        )
    else:
        fig = ax.get_figure()

    if extent is not None:
        ax.set_extent(extent, crs=DATA_PROJ)

    # Country borders and coastlines
    ax.add_feature(cfeature.BORDERS,   linewidth=1.0, edgecolor="gray", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="black", zorder=3)

    # Land and ocean background
    ax.add_feature(cfeature.LAND,  facecolor="whitesmoke", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="lightcyan",  zorder=0)

    # Gridlines with labels strictly at left and bottom edges only.
    # x_inline=False / y_inline=False prevents Cartopy from placing labels
    # inside the plot area with LambertConformal.
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

    gl = ax.gridlines(
        crs=DATA_PROJ,
        draw_labels=True,
        x_inline=False,
        y_inline=False,
        linewidth=0.5,
        color="gray",
        alpha=0.6,
        linestyle="--",
        zorder=4,
    )
    gl.top_labels    = False
    gl.right_labels  = False
    gl.left_labels   = True
    gl.bottom_labels = True
    gl.xformatter    = LongitudeFormatter()
    gl.yformatter    = LatitudeFormatter()
    gl.xlocator      = mticker.FixedLocator(range(0, 25, 2))
    gl.ylocator      = mticker.FixedLocator(range(36, 58, 2))
    gl.xlabel_style  = {"size": FONTSIZE, "rotation": 0}
    gl.ylabel_style  = {"size": FONTSIZE}

    return fig, ax


def crop_to_data(ax, lons, lats, n=500):
    """
    Restrict the map to the largest rectangle (in map projection coordinates)
    that is completely covered by the regular lat/lon data grid, so that no
    empty corners are visible. Intended for mid-latitude Northern Hemisphere
    domains with a Lambert Conformal projection.
    """
    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
    lon_line = np.linspace(lon_min, lon_max, n)
    lat_line = np.linspace(lat_min, lat_max, n)

    def project(lon, lat):
        xyz = ax.projection.transform_points(DATA_PROJ, lon, lat)
        return xyz[:, 0], xyz[:, 1]

    west_x, _ = project(np.full(n, lon_min), lat_line)
    east_x, _ = project(np.full(n, lon_max), lat_line)
    x0, x1 = west_x.max(), east_x.min()

    # only the parts of the southern/northern edge within [x0, x1] matter
    south_x, south_y = project(lon_line, np.full(n, lat_min))
    north_x, north_y = project(lon_line, np.full(n, lat_max))
    y0 = south_y[(south_x >= x0) & (south_x <= x1)].max()
    y1 = north_y[(north_x >= x0) & (north_x <= x1)].min()

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


# ---------------------------------------------------------------------------
# 4. Filled contour (main variable)
# ---------------------------------------------------------------------------

def add_filled_contour(ax, field, levels=20, cmap=None, vmin=None, vmax=None):
    """
    Add a filled contour plot. Uses extend='both' so the colorbar is open
    at both ends (values outside the range are clipped, not hidden).

    Parameters
    ----------
    ax     : GeoAxes
    field  : xr.DataArray (2-D)
    levels : int or array-like
    cmap   : colormap name (auto-detected if None)
    vmin   : minimum value for color scale
    vmax   : maximum value for color scale

    Returns
    -------
    QuadContourSet
    """
    var_name = field.name if field.name else ""
    if cmap is None:
        cmap = CMAPS.get(var_name, "viridis")

    lons = field.longitude.values if "longitude" in field.coords else field.lon.values
    lats = field.latitude.values  if "latitude"  in field.coords else field.lat.values

    data = field.values

    # Build discrete levels and norm so extend="both" works cleanly.
    # Levels are rounded to the nearest 0.5 and guaranteed to be at least
    # 0.5 apart, preventing overly dense contours.
    if isinstance(levels, int):
        v_min = vmin if vmin is not None else np.nanmin(data)
        v_max = vmax if vmax is not None else np.nanmax(data)
        # Round bounds outward to nearest 0.5
        v_min = np.floor(v_min * 2) / 2
        v_max = np.ceil(v_max  * 2) / 2
        # Choose step so we get roughly `levels` levels, but minimum 0.5
        raw_step = (v_max - v_min) / levels
        step = max(0.5, np.ceil(raw_step * 2) / 2)   # round up to nearest 0.5
        level_arr = np.arange(v_min, v_max + step * 0.5, step)
    else:
        level_arr = np.asarray(levels)

    norm = mcolors.BoundaryNorm(level_arr, ncolors=plt.get_cmap(cmap).N, extend="both")

    cf = ax.contourf(
        lons, lats, data,
        levels=level_arr,
        cmap=cmap,
        norm=norm,
        extend="both",
        transform=DATA_PROJ,
        zorder=1,
    )
    return cf


# ---------------------------------------------------------------------------
# 5. Contour lines (second variable)
# ---------------------------------------------------------------------------

def add_contour_lines(ax, field, levels=10, color="black", linewidth=1.0,
                      fontsize=None, fmt="%.0f", smooth=2):
    """
    Add black contour lines with numeric labels.

    Parameters
    ----------
    ax        : GeoAxes
    field     : xr.DataArray (2-D)
    levels    : int or array-like
    color     : line color
    linewidth : line width
    fontsize  : label font size (defaults to FONTSIZE)
    fmt       : number format string for labels
    smooth    : float  sigma for Gaussian smoothing (0 = no smoothing).
                A value of 1-2 gives natural-looking lines at 0.25° resolution.

    Returns
    -------
    QuadContourSet
    """
    from scipy.ndimage import gaussian_filter

    if fontsize is None:
        fontsize = FONTSIZE

    # Robust coordinate lookup
    lon_name = "longitude" if "longitude" in field.coords else "lon"
    lat_name = "latitude"  if "latitude"  in field.coords else "lat"
    lons = field[lon_name].values
    lats = field[lat_name].values

    data = field.values
    if smooth and smooth > 0:
        data = gaussian_filter(data, sigma=smooth)

    cs = ax.contour(
        lons, lats, data,
        levels=levels,
        colors=color,
        linewidths=linewidth,
        transform=DATA_PROJ,
        zorder=2,
    )
    ax.clabel(cs, inline=True, fontsize=fontsize, fmt=fmt)
    return cs


# ---------------------------------------------------------------------------
# 6. Wind quiver
# ---------------------------------------------------------------------------

def add_wind_quiver(ax, u_field, v_field, density=6, ref_speed=10,
                    arrow_color="black"):
    """
    Add wind vectors as a quiver plot. Reference arrow is placed near the
    top-right corner with its label centered above the arrow.

    Parameters
    ----------
    ax         : GeoAxes
    u_field    : xr.DataArray  U-component (2-D)
    v_field    : xr.DataArray  V-component (2-D)
    density    : int   plot every nth grid point
    ref_speed  : float reference arrow speed in m/s
    arrow_color: str

    Returns
    -------
    Quiver object
    """
    lons = u_field.longitude.values if "longitude" in u_field.coords else u_field.lon.values
    lats = u_field.latitude.values  if "latitude"  in u_field.coords else u_field.lat.values

    lon_sub = lons[::density]
    lat_sub = lats[::density]
    u_sub   = u_field.values[::density, ::density]
    v_sub   = v_field.values[::density, ::density]
    lon2d, lat2d = np.meshgrid(lon_sub, lat_sub)

    qv = ax.quiver(
        lon2d, lat2d, u_sub, v_sub,
        transform=DATA_PROJ,
        color=arrow_color,
        scale=200,
        width=0.003,
        headwidth=4,
        zorder=5,
    )

    # Reference arrow inside the top-right corner of the map.
    # A white rectangle patch is drawn behind both the arrow and the label.
    from matplotlib.patches import FancyBboxPatch

    # Place quiverkey inside axes
    ax.quiverkey(
        qv,
        X=0.93, Y=0.95,
        U=ref_speed,
        label=f"{ref_speed} m/s",
        labelpos="N",
        fontproperties={"size": FONTSIZE},
        coordinates="axes",
        zorder=10,
        labelsep=0.04,
    )

    # White background box covering both arrow and label (axes coordinates)
    box = FancyBboxPatch(
        (0.89, 0.935),           # bottom-left corner (axes coords)
        width=0.08, height=0.05, # wide enough for arrow + label
        boxstyle="square,pad=0.01",
        linewidth=0.5,
        edgecolor="gray",
        facecolor="white",
        alpha=1,
        transform=ax.transAxes,
        zorder=9,                # behind quiverkey (zorder 10)
    )
    ax.add_patch(box)

    return qv


# ---------------------------------------------------------------------------
# 7. Marker for a single location
# ---------------------------------------------------------------------------

def add_marker(ax,
               lon=DEFAULT_MARKER_LON,
               lat=DEFAULT_MARKER_LAT,
               label=DEFAULT_MARKER_LABEL,
               marker_color="purple",
               fontsize=None):
    """
    Mark a single coordinate point on the map with a diamond marker and label.

    Parameters
    ----------
    ax           : GeoAxes
    lon          : float  longitude in degrees East
    lat          : float  latitude in degrees North
    label        : str    text label shown next to the marker
    marker_color : str    color of the marker and label
    fontsize     : int    font size for the label (defaults to FONTSIZE)

    Returns
    -------
    None
    """
    if fontsize is None:
        fontsize = FONTSIZE

    ax.plot(
        lon, lat,
        marker="D",           # diamond
        markersize=10,
        color=marker_color,
        markeredgecolor="white",
        markeredgewidth=0.8,
        transform=DATA_PROJ,
        zorder=10,
    )
    ax.text(
        lon + 0.15, lat + 0.1,
        label,
        transform=DATA_PROJ,
        fontsize=fontsize,
        fontweight="bold",
        color=marker_color,
        zorder=11,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5),
    )


# ---------------------------------------------------------------------------
# 8. Timestamp label
# ---------------------------------------------------------------------------

def add_timestamp(ax, time):
    """
    Add a timestamp label flush with the top-left corner of the map.

    Parameters
    ----------
    ax   : GeoAxes
    time : str or np.datetime64 or datetime
    """
    if isinstance(time, str):
        dt = datetime.fromisoformat(time)
    elif isinstance(time, np.datetime64):
        dt = time.astype("M8[ms]").astype(datetime)
    else:
        dt = time

    label = dt.strftime("%d.%m.%Y %H UTC")
    ax.text(
        0.0, 1.0, label,
        transform=ax.transAxes,
        fontsize=FONTSIZE + 2,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


# ---------------------------------------------------------------------------
# 9. High-level plotting function
# ---------------------------------------------------------------------------

def plot_weather_map(
    ds,
    time,
    level_hpa,
    main_var,
    contour_var=None,
    wind=False,
    filled_levels=20,
    contour_levels=10,
    wind_density=6,
    vmin=None,
    vmax=None,
    marker=True,
    marker_lon=DEFAULT_MARKER_LON,
    marker_lat=DEFAULT_MARKER_LAT,
    marker_label=DEFAULT_MARKER_LABEL,
    contour_smooth=2,
    filename=None,
):
    """
    Create a complete weather map.

    Parameters
    ----------
    ds             : xr.Dataset
    time           : str          "YYYY-MM-DDTHH:MM"
    level_hpa      : int          pressure level in hPa
    main_var       : str          filled contour variable ("t", "gph", …)
    contour_var    : str or None  variable for black contour lines
    wind           : bool         add wind quiver
    filled_levels  : int          number of filled contour levels
    contour_levels : int          number of black contour line levels
    wind_density   : int          plot every nth wind arrow
    vmin, vmax     : float        color scale limits for main variable
    marker         : bool         show location marker (default True)
    marker_lon     : float        marker longitude
    marker_lat     : float        marker latitude
    marker_label   : str          marker label text
    contour_smooth : float        Gaussian smoothing sigma for contour lines
                                  (0 = no smoothing, 1-2 = light, 3-4 = strong)
    filename       : str or None  filename to save in OUTPUT_DIR

    Returns
    -------
    fig, ax
    """
    # --- Extract main field ---
    main_field = get_field(ds, main_var, time, level_hpa)

    # --- Derive map extent from data ---
    lons = main_field.longitude.values if "longitude" in main_field.coords else main_field.lon.values
    lats = main_field.latitude.values  if "latitude"  in main_field.coords else main_field.lat.values
    extent = [float(lons.min()), float(lons.max()),
              float(lats.min()), float(lats.max())]

    # --- Map setup ---
    fig, ax = setup_map(extent=extent)

    # --- Filled contour ---
    cf = add_filled_contour(ax, main_field, levels=filled_levels,
                            vmin=vmin, vmax=vmax)

    # --- Colorbar: match axes height exactly, open at both ends,
    #               only major ticks that match the labels ---
    var_label, unit = VAR_LABELS.get(main_var, (main_var, ""))

    # Use an axes-divider approach to pin colorbar height to the map axes
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    # axes_class must be set for GeoAxes compatibility
    from cartopy.mpl.geoaxes import GeoAxes
    cax = divider.append_axes("right", size="3%", pad=0.1, axes_class=plt.Axes)

    cbar = fig.colorbar(cf, cax=cax, extend="both")
    cbar.set_label(f"{var_label} ({unit})", fontsize=FONTSIZE)

    # Only major ticks, no minor ticks
    cbar.ax.yaxis.set_minor_locator(mticker.NullLocator())

    if main_var == "t":
        # Integer ticks only: find all integers within the actual colorbar range
        v_lo, v_hi = cbar.vmin, cbar.vmax
        int_ticks = [t for t in range(int(np.floor(v_lo)), int(np.ceil(v_hi)) + 1)
                     if v_lo <= t <= v_hi]
        cbar.set_ticks(int_ticks)
        cbar.set_ticklabels([str(t) for t in int_ticks])
    else:
        cbar.locator = mticker.MaxNLocator(nbins=10)
        cbar.update_ticks()

    cbar.ax.tick_params(labelsize=FONTSIZE, which="major")
    cbar.ax.tick_params(which="minor", length=0)

    # --- Optional: contour lines ---
    if contour_var is not None:
        contour_field = get_field(ds, contour_var, time, level_hpa)

        if contour_var == "gph":
            # Scale to 10 m units but do NOT round the data – rounding causes
            # duplicate labels when two lines have values like 589.6 and 590.4
            # (both round to 590). Instead pass explicit levels at every 10 m
            # integer so only true 10 m isolines are drawn.
            contour_field = contour_field / 10
            contour_field.attrs["long_name"] = "Geopotential Height (10 m)"
            contour_field.attrs["units"]     = "10 m"
            # Build integer levels covering the data range
            gph_min = float(np.nanmin(contour_field.values))
            gph_max = float(np.nanmax(contour_field.values))
            gph_levels = np.arange(np.ceil(gph_min), np.floor(gph_max) + 1, 1)
            # Thin to roughly contour_levels lines
            step = max(1, int(len(gph_levels) / contour_levels))
            gph_levels = gph_levels[::step]
            add_contour_lines(ax, contour_field, levels=gph_levels,
                              smooth=contour_smooth)
        else:
            add_contour_lines(ax, contour_field, levels=contour_levels,
                              smooth=contour_smooth)

    # --- Optional: wind quiver ---
    if wind:
        u_field = get_field(ds, "u", time, level_hpa)
        v_field = get_field(ds, "v", time, level_hpa)
        add_wind_quiver(ax, u_field, v_field, density=wind_density)

    # --- Optional: location marker ---
    if marker:
        add_marker(ax, lon=marker_lon, lat=marker_lat, label=marker_label)

    # --- Timestamp ---
    time_coord  = "time" if "time" in main_field.coords else "valid_time"
    actual_time = main_field[time_coord].values
    #add_timestamp(ax, actual_time)

    # --- Crop map to the area covered by data (after all plotting calls) ---
    crop_to_data(ax, lons, lats)

    fig.tight_layout()

    # --- Save ---
    if filename is not None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        save_path = OUTPUT_DIR / filename
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    return fig, ax


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    ds = load_data()


    for level in [500, 600, 700]:
        
        # Temperature (°C, filled) + Geopotential height in 10 m (contours)
        # + Wind + HEF marker
        plot_weather_map(
            ds,
            time           = "2025-08-10T00:00",
            level_hpa      = level,
            main_var       = "t",       # temperature in °C
            contour_var    = "gph",     # geopotential height ÷ 10 (10 m units)
            wind           = True,
            filled_levels  = 20,
            contour_levels = 12,
            wind_density   = 15,
            marker         = True,      # HEF marker at default coordinates
            filename       = f"era5_t_gph_wind_{level}hPa_20250810_00UTC.png",
        )
    
        plt.show()

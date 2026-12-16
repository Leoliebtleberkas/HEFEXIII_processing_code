# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 13:36:55 2026

@author: leopo

ERA5 Download Script via Copernicus Climate Data Store (CDS)
Downloads geopotential, temperature and wind (U/V) for the DACH or EUROPE region
at pressure levels 500, 600 and 700 hPa.

Data is saved as NetCDF (.nc) in a user-defined output directory.
Filename: era5_dach_YYYYMMDD.nc  (one file per day)

Requirements:
    pip install cdsapi xarray netcdf4

API key setup: save your CDS key to ~/.cdsapirc (already done):
    url: https://cds.climate.copernicus.eu/api
    key: YOUR_CDS_API_KEY
"""

import cdsapi
from pathlib import Path
import xarray as xr

# ---------------------------------------------------------------------------
# Configuration – adjust as needed
# ---------------------------------------------------------------------------

# Date(s) to download – list of "YYYY-MM-DD" strings
DATES = [
    "2025-08-09",
    "2025-08-10",
    "2025-08-23",
    "2025-08-28",
]

# Analysis times (UTC)
TIMES = ["00:00", "06:00", "12:00", "18:00"]

# DACH region – CDS format: [North, West, South, East]
AREA = [57, -10, 35, 21]          # N=55°N, W=5°E, S=45°N, E=18°E

# Pressure levels in hPa
LEVELS = ["300", "500", "600", "700"]

# Grid resolution in degrees (0.25° is ERA5's native resolution)
GRID = [0.1, 0.1]

# *** Output directory: enter the path to your desired folder ***
OUTPUT_DIR = r"D:\HEFEXIII\era5"   # <-- adjust here!
# Examples:
#   Windows : r"C:\Users\leopo\Data\ERA5"
#   macOS   : "/Users/leopo/Data/ERA5"

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def geopotential_to_height(ds):
    """Convert geopotential Z [m²/s²] to geopotential height [m]."""
    g = 9.80665
    if "z" in ds:
        ds["gph"] = ds["z"] / g
        ds["gph"].attrs["units"] = "m"
        ds["gph"].attrs["long_name"] = "Geopotential Height"
        ds["gph"].attrs["standard_name"] = "geopotential_height"
    return ds


# ---------------------------------------------------------------------------
# Download – one file per day
# ---------------------------------------------------------------------------

def download_day(client, date, out_dir):
    """Download ERA5 pressure-level data for a single day and save as NetCDF."""

    date_str = date.replace("-", "")
    nc_file  = out_dir / f"era5_europe_{date_str}.nc"

    if nc_file.exists():
        print(f"  Already exists, skipping: {nc_file.name}")
        return nc_file

    print(f"\nDownloading {date} ...")
    print(f"  Parameters : Geopotential, Temperature, U-wind, V-wind, spec. humidity")
    print(f"  Levels     : {', '.join(LEVELS)} hPa")
    print(f"  Area       : DACH (N55 W5 S45 E18)")  #EUROPE N57 W-10 S35 E21)
    print(f"  Resolution : {GRID[0]}°")
    print(f"  Output     : {nc_file}")

    client.retrieve(
        "reanalysis-era5-pressure-levels",
        {
            "product_type" : "reanalysis",
            "variable"     : [
                "geopotential",         # z  [m²/s²]
                "temperature",          # t  [K]
                "u_component_of_wind",  # u  [m/s]
                "v_component_of_wind",  # v  [m/s]
                "specific_humidity",    # q  [g/kg]
            ],
            "pressure_level": LEVELS,
            "year"          : date[:4],
            "month"         : date[5:7],
            "day"           : date[8:10],
            "time"          : TIMES,
            "area"          : AREA,
            "grid"          : GRID,
            "format"        : "netcdf",
        },
        str(nc_file),
    )

    # Add geopotential height variable and global attributes
    print("  Adding geopotential height ...")
    tmp_file = nc_file.with_suffix(".tmp.nc")

    with xr.open_dataset(str(nc_file)) as ds:
        ds = geopotential_to_height(ds)
        ds.attrs["title"]       = "ERA5 Reanalysis – DACH"
        ds.attrs["institution"] = "ECMWF"
        ds.attrs["source"]      = "Copernicus Climate Data Store (CDS)"
        ds.attrs["area"]        = "N57 W-10 S35 E21"
        ds.attrs["levels_hPa"]  = ", ".join(LEVELS)
        ds.attrs["grid_deg"]    = str(GRID[0])
        # Write to temp file while original is still open
        ds.to_netcdf(str(tmp_file))

    # Replace original with updated file
    nc_file.unlink()
    tmp_file.rename(nc_file)

    print(f"  Done: {nc_file.name}")
    return nc_file


def download_all():
    """Download ERA5 data for all dates defined in DATES."""

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = cdsapi.Client()

    print(f"ERA5 download – {len(DATES)} day(s)")
    print(f"Output directory: {out_dir}\n")

    downloaded = []
    for date in DATES:
        nc_file = download_day(client, date, out_dir)
        downloaded.append(nc_file)

    print(f"\n{'='*50}")
    print(f"All done! {len(downloaded)} file(s) saved to:")
    print(f"  {out_dir}")
    for f in downloaded:
        print(f"  → {f.name}")

    return downloaded


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    download_all()
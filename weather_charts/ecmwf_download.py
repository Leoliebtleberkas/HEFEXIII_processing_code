"""
ECMWF MARS Download Script
Downloads geopotential, temperature and wind (U/V) for the DACH region
at pressure levels 500, 600 and 700 hPa.

Data is saved as NetCDF (.nc) in a user-defined output directory.
Filename: ecmwf_dach_YYYYMMDD.nc

Requirements:
    pip install ecmwf-api-client cfgrib xarray netcdf4

Retrieve your API key at https://api.ecmwf.int/v1/key/ and save it to
~/.ecmwfapirc:
    {
        "url"   : "https://api.ecmwf.int/v1",
        "key"   : "YOUR_API_KEY",
        "email" : "your@email.com"
    }
"""

import os
import tempfile
from pathlib import Path
from ecmwfapi import ECMWFService

# ---------------------------------------------------------------------------
# Configuration – adjust as needed
# ---------------------------------------------------------------------------

# Analysis date(s): single date or range "YYYY-MM-DD/to/YYYY-MM-DD"
DATE = "2025-08-09/to/2025-08-10"
# DATE = "2026-11-01/to/2026-11-30"  # monthly download (commented out)

# Analysis times (UTC): 00, 06, 12, 18
TIMES = "00:00:00/06:00:00/12:00:00/18:00:00"

# DACH region – MARS format: North/West/South/East
AREA = "49/5/44/17"           # N=55°N, W=5°E, S=45°N, E=18°E

# Pressure levels in hPa
LEVELS = "500/600/700"

# Grid resolution in degrees (0.25° ≈ ~28 km | 0.1° ≈ ~11 km)
GRID = "0.1/0.1"

# *** Output directory: enter the path to your desired folder ***
OUTPUT_DIR = Path(r"D:\HEFEXIII\ecmwf")   # <-- adjust here!
# Examples:
#   Windows : r"C:\Users\YourName\Data\ECMWF"
#   macOS   : "/Users/YourName/Data/ECMWF"
#   Linux   : "/home/YourName/Data/ECMWF"

# ---------------------------------------------------------------------------
# Parameter codes (ECMWF GRIB parameter IDs)
# ---------------------------------------------------------------------------
# 129 = Geopotential [m²/s²]  →  gph = z / 9.80665  gives geopotential height [m]
# 130 = Temperature [K]
# 131 = U-wind component [m/s]  (east-west)
# 132 = V-wind component [m/s]  (north-south)
PARAMS = "129/130/131/132"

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


def grib_to_netcdf(grib_path, nc_path):
    """
    Read a GRIB file using cfgrib/xarray, add geopotential height,
    and save everything as a single NetCDF file.
    """
    import xarray as xr
    import cfgrib

    print("  Reading GRIB file ...")
    datasets = cfgrib.open_datasets(str(grib_path))

    if not datasets:
        raise RuntimeError("No data found in GRIB file.")

    # Merge all datasets into one
    ds_all = xr.merge(datasets, compat="override")

    # Calculate geopotential height
    ds_all = geopotential_to_height(ds_all)

    # Set global attributes
    ds_all.attrs["title"]       = "ECMWF Operational Analysis – DACH"
    ds_all.attrs["institution"] = "ECMWF"
    ds_all.attrs["source"]      = "MARS retrieval"
    ds_all.attrs["area"]        = "N549 W5 S44 E17" #"49/5/44/17" 
    ds_all.attrs["levels_hPa"]  = LEVELS
    ds_all.attrs["grid_deg"]    = GRID

    print(f"  Saving NetCDF → {nc_path}")
    ds_all.to_netcdf(str(nc_path))
    print(f"  Variables in dataset : {list(ds_all.data_vars)}")
    print(f"  Dimensions           : {dict(ds_all.dims)}")


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_analysis():
    # Create output directory if it does not exist
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build filename from date (remove hyphens)
    date_str = DATE.replace("-", "").replace("/to/", "_")
    nc_file  = out_dir / f"ecmwf_dach_{date_str}.nc"

    server = ECMWFService("mars")

    print(f"Starting download for {DATE} ...")
    print(f"  Parameters : Geopotential, Temperature, U-wind, V-wind")
    print(f"  Levels     : {LEVELS} hPa")
    print(f"  Area       : DACH (N55 W5 S45 E18)")
    print(f"  Resolution : {GRID}°")
    print(f"  Output     : {nc_file}")
    print()

    # Temporary GRIB file (deleted after conversion)
    with tempfile.NamedTemporaryFile(suffix=".grib", delete=False) as tmp:
        grib_tmp = Path(tmp.name)

    try:
        server.execute({
            "class"   : "od",
            "stream"  : "oper",
            "type"    : "an",
            "expver"  : "1",
            "levtype" : "pl",
            "levelist": LEVELS,
            "param"   : PARAMS,
            "date"    : DATE,
            "time"    : TIMES,
            "step"    : "0",
            "area"    : AREA,
            "grid"    : GRID,
            "format"  : "grib",        # download as GRIB, then convert to NetCDF
        }, str(grib_tmp),)

        print("\nDownload complete. Converting to NetCDF ...")
        grib_to_netcdf(grib_tmp, nc_file)

    finally:
        # Always clean up the temporary GRIB file
        if grib_tmp.exists():
            grib_tmp.unlink()

    print(f"\nDone! File saved to:\n  {nc_file}")
    return nc_file


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    download_analysis()

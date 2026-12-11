# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 12:00:43 2026

@author: leopo

fix_daily_boundaries.py

Reads existing daily L2/L3 NetCDF files, corrects the day boundaries so that
each day starts at 00:00:00.050 and ends at 00:00:00.000 of the following day
(consistent with resample closed='right', label='right'), and saves the
corrected files to the same folder.

Strategy:
- All daily files of a dataset are read in and sorted chronologically
- The 00:00:00.000 point at the start of each file is moved to the end of the previous file
- Results are saved as new daily files (originals are backed up with _orig suffix)
"""

import xarray as xr
import numpy as np
import pandas as pd
import re
from pathlib import Path


# ==============================================================================
# SETTINGS -- adjust as needed
# ==============================================================================

# Folders and filename patterns for L2 and L3 data
datasets = [
    {
        "folder":  Path(r"D:\HEFEXIII\Tower\L2\daily_files_qc"),
        "patterns": [
            r"metek_L2_20Hz_\d{4}-\d{2}-\d{2}\.nc",
            r"metek_L2_20Hz_smartflux_\d{4}-\d{2}-\d{2}\.nc",
        ],
    },
    {
        "folder":  Path(r"D:\HEFEXIII\Tower\L3\sectorwise_4sec\daily_files"),
        "patterns": [
            r"metek_L3_20Hz_30min_\d{4}-\d{2}-\d{2}\.nc",
            r"smartflux_L3_20Hz_30min_\d{4}-\d{2}-\d{2}\.nc",
        ],
    },
    {
        "folder":  Path(r"D:\HEFEXIII\Tower\L3\no_sectorwise\daily_files"),
        "patterns": [
            r"metek_L3_20Hz_30min_\d{4}-\d{2}-\d{2}\.nc",
            r"smartflux_L3_20Hz_30min_\d{4}-\d{2}-\d{2}\.nc",
        ],
    },
]

# Subfolder name for corrected output files (created inside each dataset's folder)
OUTPUT_SUBFOLDER = "boundary_corrected"

# Dry run: True = only show what would happen, nothing is written
DRY_RUN = False

# ==============================================================================


def fix_boundary_points(ds_list):
    """
    Moves 00:00:00.000 boundary points from the start of each file to the end
    of the previous file.

    INPUT:  list of (filename, xarray.Dataset), sorted chronologically
    OUTPUT: list of (filename, xarray.Dataset) with corrected boundaries
    """
    result = []

    for i, (fname, ds) in enumerate(ds_list):

        times = ds.time.values
        t0 = pd.Timestamp(times[0])

        # Check whether the first timestamp falls exactly on a day boundary
        is_boundary = (t0.hour == 0 and t0.minute == 0 and
                       t0.second == 0 and t0.microsecond == 0 and
                       t0.nanosecond == 0)

        if is_boundary and i > 0:
            # Isolate boundary point(s)
            boundary_mask = times == times[0]
            n_boundary = boundary_mask.sum()

            boundary_pts = ds.isel(time=np.where(boundary_mask)[0])
            ds_trimmed   = ds.isel(time=np.where(~boundary_mask)[0])

            print(f"  [{fname.name}] {n_boundary} boundary point(s) at "
                  f"{t0} --> moving to previous day")

            # Append to previous dataset
            prev_fname, prev_ds = result[-1]
            prev_ds_extended = xr.concat([prev_ds, boundary_pts], dim="time")
            result[-1] = (prev_fname, prev_ds_extended)

            result.append((fname, ds_trimmed))

        else:
            if is_boundary and i == 0:
                print(f"  [{fname.name}] Boundary point at {t0}, "
                      f"but no previous file available --> keeping as is")
            result.append((fname, ds))

    return result


def get_datestr_from_ds(ds):
    """Returns the date string of the dataset derived from its first timestamp."""
    return pd.Timestamp(ds.time.values[0]).strftime("%Y-%m-%d")


def process_pattern(folder, pattern, output_subfolder, dry_run=True):
    """Processes all files matching a given filename pattern."""

    matched = sorted(
        f for f in folder.glob("*.nc")
        if re.fullmatch(pattern, f.name)
    )

    if not matched:
        print(f"  No files found for pattern: {pattern}")
        return

    print(f"\n  {len(matched)} file(s) found for: {pattern}")

    # Read all files
    ds_list = []
    for f in matched:
        ds = xr.open_dataset(f).load()
        ds_list.append((f, ds))
        print(f"    Read: {f.name}  "
              f"({pd.Timestamp(ds.time.values[0])} -- "
              f"{pd.Timestamp(ds.time.values[-1])})")

    # Fix day boundaries
    print(f"\n  Fixing day boundaries...")
    ds_list_fixed = fix_boundary_points(ds_list)

    # Output folder: subfolder inside the source folder
    out_folder = folder / output_subfolder

    # Save corrected files
    print(f"\n  Saving corrected files to: {out_folder}")
    for orig_fname, ds_fixed in ds_list_fixed:

        # Derive new filename from corrected dataset's first timestamp
        new_datestr = get_datestr_from_ds(ds_fixed)

        # Replace date in original filename: prefix_YYYY-MM-DD.nc
        date_re = r"\d{4}-\d{2}-\d{2}"
        stem_corrected = re.sub(date_re, new_datestr, orig_fname.stem)
        new_fname = out_folder / f"{stem_corrected}.nc"

        t_start = pd.Timestamp(ds_fixed.time.values[0])
        t_end   = pd.Timestamp(ds_fixed.time.values[-1])
        print(f"    {new_fname.name}  ({t_start} -- {t_end}, "
              f"{len(ds_fixed.time)} timesteps)")

        if not dry_run:
            out_folder.mkdir(parents=True, exist_ok=True)
            ds_fixed.to_netcdf(new_fname)
            print(f"      Saved: {new_fname.name}")

    # Close datasets
    for _, ds in ds_list:
        ds.close()


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":

    if DRY_RUN:
        print("=" * 60)
        print("DRY RUN -- no files will be written!")
        print("Set DRY_RUN = False to apply changes.")
        print("=" * 60)

    for dataset in datasets:
        folder = dataset["folder"]
        print(f"\n{'=' * 60}")
        print(f"Folder: {folder}")
        print(f"{'=' * 60}")

        if not folder.exists():
            print(f"  Folder not found, skipping.")
            continue

        for pattern in dataset["patterns"]:
            process_pattern(folder, pattern,
                            output_subfolder=OUTPUT_SUBFOLDER,
                            dry_run=DRY_RUN)

    print(f"\n{'=' * 60}")
    if DRY_RUN:
        print("Dry run complete. Set DRY_RUN = False to apply changes.")
    else:
        print("Done.")
    print("=" * 60)
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 10:05:18 2026

@author: leopo
"""

import xarray as xr
from pathlib import Path
from matplotlib import pyplot as plt

#read data
folder = Path(r"D:\HEFEXIII\Tower\CR3000_l0")

ds = xr.open_dataset(folder / r"metek_L0_20Hz_SENSOR_COMPARISON.nc")

#only between 14:35 and 15:55
ds = ds.sel(time = slice("2026-06-17 14:35", "2026-06-17 15:50"))

#%%
'''
ATTENTION, HEIGHTS WERE CHANGED IN INTERCOMPARISON
intercomparison 1m = HEFEXIII 9m
intercomparison 3m = HEFEXIII 5m
intercomparison 5m = HEFEXIII 3m
intercomparison 7m = not used in HEFEXIII
'''

#--> change the heights for bias correction
mapping = {1: 9, 3: 5.5, 5: 3}

for old, new in mapping.items():
    ds["heights"] = ds["heights"].where(
        ds["heights"] != old,
        new
    )
    
ds["heights"] = ds["heights"].where(ds["heights"] != 5.5, 5)
ds = ds.sortby("heights")

#kick out the 7 m
ds = ds.sel(heights = [3,5,9])
#%% plot 
plot_vars =["u", "v", "w", "Ts"]
colors = ["k", "b", "r", "orange"]

fig, axs = plt.subplots(nrows = len(plot_vars), figsize = (10, 8))

for i, var in enumerate(plot_vars):
    
    ax = axs[i]
    for j,h in enumerate([3,5,9]):
        ds_h = ds.sel(heights = h)
        ax.plot(ds_h.time, ds_h[var], color = colors[j], label = f"{str(h)} m")
        
        ax.set_ylabel(var)
        
axs[i].legend()
plt.show()


# --> 3 m sensor had warm bias ~1°C compared to the other two meteks
# --> also there is a small bias in u and v wind components

#%% more exploration
for var in plot_vars:
    time_mean = ds[var].mean(dim = "time")
    print(f"{var}: {time_mean}")
    
#%% get the mean temperature bias of 3 m sensor

mean_3m = ds["Ts"].sel(heights = 3).mean()
mean_else = ds["Ts"].sel(heights = [5,9]).mean()

bias = mean_3m - mean_else

# --> warm bias of 0.92°C


#%% bias correction function
def correct_bias_single_height(
        ds, var, h, bias
): 
    
    ds[var] = xr.where(ds["heights"] == h, 
                       ds[var] - bias, ds[var])
    
    return ds
#%% correct the 3 m level with that in the L1 data
filepath = Path(r"D:\HEFEXIII\Tower\CR3000_l1")
metek_20Hz = r"metek_L1_20Hz_orig.nc"

ds_L1 = xr.open_dataset(filepath / metek_20Hz)
ds_L1_corr = ds_L1.copy()

#%% BIAS CORRECTIONS
''' 
add further bias corrections here if needed
'''
ds_L1_corr = correct_bias_single_height(ds_L1_corr, "Ts", 3, bias)


#%% testplot
ds_L1_avg = ds_L1.resample(time = "1h").mean()
ds_L1_corr_avg = ds_L1_corr.resample(time = "1h").mean()
fig, ax = plt.subplots()
ax.plot(ds_L1_avg.time, ds_L1_avg.sel(heights = 3)["Ts"], color = "k")
ax.plot(ds_L1_corr_avg.time, ds_L1_corr_avg.sel(heights = 3)["Ts"], color = "r")


#%% save
ds_L1_corr.to_netcdf(filepath / r"metek_L1_20Hz_orig_biascorrected.nc")



#%% check UIBK 0.5 metek
from pathlib import Path
import struct
import pandas as pd

f = Path(r"D:\HEFEXIII\Tower\20260623_uibkmetek_brown_05m_labtest")
filepath = f / "metek_23062026.dat"

# --- 1. Header einlesen (5 ASCII-Zeilen) ---
with open(filepath, "rb") as fh:
    header_lines = []
    for _ in range(5):
        header_lines.append(fh.readline().decode("ascii", errors="replace").strip())
    data_start = fh.tell()          # Byte-Position nach dem Header

# Header parsen
import csv, io
env_line, col_names, units_line, proc_line, dtypes_line = [
    next(csv.reader(io.StringIO(l))) for l in header_lines
]
print("Spalten:", col_names)
print("Typen:  ", dtypes_line)

# --- 2. Datenblock binär einlesen ---
# TOB1-Zeilenformat: Spaltenweise IEEE4 (4 Byte) + ULONG (4 Byte) für SECONDS/NANOSECONDS/RECORD
# Mapping dtype → struct-format + Byte-Größe
dtype_map = {
    "ULONG":  ("I", 4),   # unsigned 32-bit int
    "IEEE4":  ("f", 4),   # 32-bit float
    "IEEE8":  ("d", 8),   # 64-bit float (falls vorhanden)
}

fmt_chars = []
for dt in dtypes_line:
    dt = dt.strip().strip('"')
    char, _ = dtype_map.get(dt, ("f", 4))
    fmt_chars.append(char)

row_format = "<" + "".join(fmt_chars)   # little-endian
row_size   = struct.calcsize(row_format)
print(f"Zeilengröße: {row_size} Bytes, Format: {row_format}")

# --- 3. Alle Zeilen lesen ---
rows = []
with open(filepath, "rb") as fh:
    fh.seek(data_start)
    while True:
        raw = fh.read(row_size)
        if len(raw) < row_size:
            break
        rows.append(struct.unpack(row_format, raw))

# --- 4. DataFrame bauen ---
df = pd.DataFrame(rows, columns=col_names)

# Timestamp aus SECONDS (Unix-Zeit Campbell = seit 1990-01-01)
CAMPBELL_EPOCH = pd.Timestamp("1990-01-01")
df["timestamp"] = CAMPBELL_EPOCH + pd.to_timedelta(df["SECONDS"], unit="s") \
                                 + pd.to_timedelta(df["NANOSECONDS"], unit="ns")
df = df.set_index("timestamp")

print(df.head())

#%% to dataset
import xarray as xr

# --- xarray Dataset bauen ---
ds_xr = xr.Dataset(
    {
        "u":             ("time", ds["u"].values,             {"units": "m/s",    "long_name": "Wind component U (along)"}),
        "v":             ("time", ds["v"].values,             {"units": "m/s",    "long_name": "Wind component V (cross)"}),
        "w":             ("time", ds["w"].values,             {"units": "m/s",    "long_name": "Wind component W (vertical)"}),
        "T":             ("time", ds["T"].values,             {"units": "°C",     "long_name": "Acoustic temperature"}),
        "wspeed":        ("time", ds["wspeed"].values,        {"units": "m/s",    "long_name": "Wind speed (vector)"}),
        "wdir":          ("time", ds["wdir"].values,          {"units": "deg",    "long_name": "Wind direction (vector)"}),
        "wspeed_scalar": ("time", ds["wspeed_scalar"].values, {"units": "m/s",    "long_name": "Wind speed (scalar)"}),
        "wdir_scalar":   ("time", ds["wdir_scalar"].values,   {"units": "deg",    "long_name": "Wind direction (scalar)"}),
        "roll":          ("time", ds["roll"].values,          {"units": "deg",    "long_name": "Sensor roll angle"}),
        "pitch":         ("time", ds["pitch"].values,         {"units": "deg",    "long_name": "Sensor pitch angle"}),
    },
    coords={"time": ds.index},
    attrs={
        "instrument":   "Metek uSonic-3 Scientific",
        "serial":       "0118030466",
        "logger":       "CR1000X #40544",
        "location":     "UIBK lab test, 0.5 m",
        "sampling_rate": "20 Hz",
        "date":         "2026-06-23",
        "created_by":   "metek_intercomparison.py",
    }
)

# --- Speichern als NetCDF ---
out_path = f / "metek05_test_22062023.nc"
ds_xr.to_netcdf(out_path)
print(f"Gespeichert: {out_path}")
print(ds_xr)

#%% look at angles
from matplotlib import pyplot as plt

fig, axs = plt.subplots(nrows = 2, figsize = (12, 8))

axs[0].plot(ds_xr["roll"])
axs[1].plot(ds_xr["pitch"])

axs[0].set_ylabel("Roll (°)")
axs[1].set_ylabel("Pitch (°)")

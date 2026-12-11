# -*- coding: utf-8 -*-
"""
Created on Mon Feb 16 11:54:22 2026

@author: leopo
"""

#packages
import os
import zipfile
import pandas as pd
import re
from pathlib import Path 
import xarray as xr
import numpy as np
from matplotlib import pyplot as plt


#%% ----- smartflux 20 Hz data shaping -----
# one testfile
folder = Path(r"D:\HEFEXIII\Tower\Licor\raw")
testfile = r"2025-08-15T023000_smart3-00360.ghg" 
with zipfile.ZipFile(folder / testfile, 'r') as z:
    # Suche nach der .data Datei
    data_files = [f for f in z.namelist() if f.endswith(".data")]
    if not data_files:
        raise ValueError("Keine .data Datei im Archiv gefunden")

    # Öffnen als Textstream
    with z.open(data_files[0]) as f:
        lines = f.read().decode('utf-8', errors='ignore').splitlines()

# ---- Header (DATAH) finden ----
header_line = next(l for l in lines if l.startswith("DATAH"))
columns = header_line.strip().split("\t")[1:]  # erstes Feld = DATAH

# ---- DATA-Zeilen extrahieren ----
data_lines = [l.strip().split("\t")[1:] for l in lines if l.startswith("DATA")]
#kick out first line if its only the columnnames
if data_lines[0] == columns:
    data_lines = data_lines[1:]

# ---- DataFrame bauen ----
df = pd.DataFrame(data_lines, columns=columns)

# ---- Numerische Spalten konvertieren ----
df = df.apply(pd.to_numeric, errors="ignore")

# Optional: Zeitindex aus Seconds + Nanoseconds
df["timestamp"] = pd.to_datetime(df["Seconds"], unit='s') + pd.to_timedelta(df["Nanoseconds"], unit='ns')
df = df.set_index("timestamp")

#get rid off empty columns
df = df.loc[:, df.columns != '---']

print(df.head())

#%% multifile

folder = Path(r"D:\HEFEXIII\Tower\Licor\raw")

dfs = []

for ghg_file in sorted(folder.glob("*.ghg")):
    print(f"Lese: {ghg_file.name}")
    
    try:
        with zipfile.ZipFile(ghg_file, 'r') as z:
            data_files = [f for f in z.namelist() if f.endswith(".data")]
            if not data_files:
                print("  Keine .data Datei gefunden")
                continue

            with z.open(data_files[0]) as f:
                lines = f.read().decode('utf-8', errors='ignore').splitlines()

        # ---- Header finden ----
        header_line = next(l for l in lines if l.startswith("DATAH"))
        columns = header_line.strip().split("\t")[1:]

        # ---- DATA-Zeilen extrahieren ----
        data_lines = [l.strip().split("\t")[1:] 
                      for l in lines if l.startswith("DATA")]

        # doppelte Header-Zeile entfernen
        if data_lines and data_lines[0] == columns:
            data_lines = data_lines[1:]

        if not data_lines:
            continue

        # ---- DataFrame bauen ----
        df = pd.DataFrame(data_lines, columns=columns)
        df = df.apply(pd.to_numeric, errors="coerce")

        # Zeitindex
        df["timestamp"] = (
            pd.to_datetime(df["Seconds"], unit='s') +
            pd.to_timedelta(df["Nanoseconds"], unit='ns')
        )
        df = df.set_index("timestamp")
        
        # only needed variables --> uncomment if you want to have all!
        # ------
        vars_needed = ["Pressure (kPa)", "Temperature (C)", "Dew Point (C)",
                       "H2O (mmol/mol)", "H2O (g/m^3)", "H2O (mmol/m^3)",
                       "U (m/s)", "V (m/s)", "W (m/s)", "T (C)", 
                       "Diagnostic Value", "DS Diagnostic Value",
                       "CO2 Signal Strength", "Anemometer Diagnostics"]
        # ------
        
        df = df[vars_needed]

        # leere --- Spalten entfernen
        df = df.loc[:, df.columns != '---']

        dfs.append(df)

    except Exception as e:
        print(f"  Fehler in {ghg_file.name}: {e}")

#%% ---- Zusammenführen ----
if dfs:
    combined_df = pd.concat(dfs, ignore_index = False)
    
    # chronologisch sortieren
    #combined_df = combined_df.sort_index()
    
    print("Fertig.")
    print("Gesamtgröße:", combined_df.shape)
    print(combined_df.head())
else:
    print("Keine gültigen Dateien gefunden.")

#%% get mean period
dt = dfs[1180].index.to_series().diff().dropna()
print(1 / dt.mean().total_seconds())

#%% to dataset
h = 1

ds = xr.Dataset(combined_df)
ds = ds.assign_coords(heights = 1)
ds = ds.expand_dims(heights = 1)
ds = ds.rename(timestamp = "time")
ds = ds.transpose()

#correct naming
renaming_dict = {"U (m/s)": "u", 
                 "V (m/s)": "v",
                 "W (m/s)": "w", 
                 "T (C)": "Ts",
                 "H2O (mmol/mol)": "H2O (mmol mol^-1)", 
                 "H2O (mmol/m^3)": "H2O (mmol m^-3)",
                 "H2O (g/m^3)": "H2O (g m^-3)",
                 "Diagnostic Value": "diagnostic",
                 "DS Diagnostic Value": "ds_diagnostic",
                 "CO2 Signal Strength": "co2_signal_strength", 
                 "Anemometer Diagnostics": "anemometer_diagnostics"}

ds = ds.rename(renaming_dict)

#save
#savepath = Path(r"D:\HEFEXIII\Tower\Licor")
#ds.to_netcdf(savepath / "Smartflux_20Hz_orig.nc")


#%% ---- clean based on diagnostics ----
optic_path_vars = ["Dew Point (C)", "H2O (mmol mol^-1)", "H2O (g m^-3)", "H2O (mmol m^-3)"]

# ── 1. Bits aus dem Diagnostic Value extrahieren ──────────────────────────────
diag = ds["diagnostic"].values  # shape: (time, heights)

bad_pll      = (diag & (1 << 5)) == 0  # Bit 5: PLL nicht OK
bad_detector = (diag & (1 << 6)) == 0  # Bit 6: Detector-Temperatur nicht OK
bad_chopper  = (diag & (1 << 7)) == 0  # Bit 7: Chopper-Temperatur nicht OK

# ── 2. Diagnostic < 252 → Signal Strength < 80%, meaning lense is covered ──
bad_signal = diag < 252

# ── 3. Kombinierter Quality-Mask ──────────────────────────────────────────────
bad_mask = bad_pll | bad_detector | bad_chopper | bad_signal

print("Anteil schlechter Datenpunkte:")
print(f"  PLL-Fehler:         {bad_pll.mean()*100:.3f}%")
print(f"  Detector-Fehler:    {bad_detector.mean()*100:.3f}%")
print(f"  Chopper-Fehler:     {bad_chopper.mean()*100:.3f}%")
print(f"  Signal Strength<80: {bad_signal.mean()*100:.3f}%")
print(f"  Gesamt bad:         {bad_mask.mean()*100:.3f}%")

# ── 4. Nur optische Variablen maskieren ───────────────────────────────────────
bad_xr = xr.DataArray(bad_mask, dims=["time", "heights"],
                       coords={"time": ds.time, "heights": ds.heights})

ds_clean = ds.copy()
for var in optic_path_vars:
    if var in ds_clean:
        ds_clean[var] = ds_clean[var].where(~bad_xr)
    else:
        print(f"  Warnung: Variable '{var}' nicht im Dataset gefunden.")

print(f"\n{bad_mask.sum()} von {bad_mask.size} Zeitstempeln in optischen Variablen auf NaN gesetzt.")


#%% manually kick out bad periods
# Manuelle Ausschlusszeiträume für optische Variablen
bad_periods = [
    ("2025-08-10 19:45", "2025-08-10 20:30"),
    ("2025-08-10 21:00", "2025-08-10 22:40"),  
    ("2025-08-20 00:00", "2025-08-20 23:59"),
]

# Maske für manuelle Perioden erstellen
manual_mask = xr.zeros_like(ds["diagnostic"], dtype=bool)

for start, end in bad_periods:
    manual_mask |= (
        (ds["time"] >= np.datetime64(start)) &
        (ds["time"] <= np.datetime64(end))
    )

print("Manuell ausgeschlossene Datenpunkte:")
for start, end in bad_periods:
    n = int(((ds["time"] >= np.datetime64(start)) &
             (ds["time"] <= np.datetime64(end))).sum())
    print(f"  {start} – {end}: {n:,} Datenpunkte")

# Auf optische Variablen anwenden (zusätzlich zum bestehenden bad_mask)
for var in optic_path_vars:
    if var in ds_clean:
        ds_clean[var] = ds_clean[var].where(~manual_mask)
    else:
        print(f"  Warnung: Variable '{var}' nicht im Dataset gefunden.")

print(f"\nFertig. {int(manual_mask.values.sum()):,} zusätzliche Zeitstempel auf NaN gesetzt.")

#%% unit conversions and calculations
import metpy.calc as mcalc
from metpy.units import units

#constants 
Rd = 287.15 # J/(kg*K)
Rv = 461.5  # J/(kg*K)

ds_clean = ds_clean.rename({"Pressure (kPa)":"Pressure (hPa)"})
#pressure in hPa
ds_clean["Pressure (hPa)"] = ds_clean["Pressure (hPa)"] * 10

#water vapour pressure 
ds_clean["e"] = ds_clean["H2O (g m^-3)"] * 0.001 * Rv * (ds_clean["Temperature (C)"]+273.15) #in Pa!!
#water vapour mixing ratio
ds_clean["wv"] = mcalc.mixing_ratio(ds_clean["e"]*units.Pa, ds_clean["Pressure (hPa)"]*units.hPa)
#specific humidity
ds_clean["q"] = mcalc.specific_humidity_from_mixing_ratio(ds_clean["wv"]*units("kg/kg"))
#dry air density
ds_clean["rho_d"] = ((ds_clean["Pressure (hPa)"]*100 - (ds_clean["e"])) /  #dry air pressure
              (Rd * (ds_clean["Temperature (C)"]+273.15)))        #dry air constant and temp
#total air density from moist and dry air density
ds_clean["rho"] = ds_clean["H2O (g m^-3)"]*0.001 + ds_clean["rho_d"]

#total air density from ideal gas law (assume dry air)
ds_clean["rho_ideal"] = ds_clean["Pressure (hPa)"]*100 / (Rd * (ds_clean["Temperature (C)"]+273.15))

#ds_clean = ds_clean.drop_vars("Dew Point (C)")



#%% quality control for diagnostics
# visualize it first
output_dir = Path(r"D:\HEFEXIII\plots\tower\timeseries_datacheck\smartflux_diagnostics")
os.makedirs(output_dir, exist_ok=True)

def plot_daily_scatters(ds, variable, output_dir):
    """
    Erstellt für jeden Tag im Dataset einen Scatter-Plot der angegebenen Variable
    und speichert ihn als PNG.

    Parameters
    ----------
    ds         : xarray.Dataset
    variable   : str   – Name der Variable im Dataset (z.B. 'diagnostic')
    output_dir : str   – Zielordner für die PNG-Dateien
    """
    os.makedirs(output_dir, exist_ok=True)

    days = np.unique(ds['time'].values.astype('datetime64[D]'))

    for day in days:
        day_str   = str(day)
        day_start = np.datetime64(day_str, 'ns')
        day_end   = np.datetime64(day_str, 'ns') + np.timedelta64(1, 'D')

        ds_day    = ds.sel(time=slice(day_start, day_end))
        time_vals = ds_day['time'].values
        var_vals  = ds_day[variable].isel(heights=0).values

        fig, ax = plt.subplots(figsize=(14, 4))
        ax.scatter(time_vals, var_vals, s=0.3, color='steelblue', alpha=0.5, rasterized=True)
        ax.set_title(f"{variable} – {day_str}", fontsize=12)
        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel(variable)
        ax.set_xlim(time_vals[0], time_vals[-1])
        fig.autofmt_xdate()
        plt.tight_layout()

        filepath = os.path.join(output_dir, f"{variable}_{day_str}.png")
        fig.savefig(filepath)
        plt.close(fig)
    
#call 
#filepath = output_dir / r"diagnostic_raw.png"
#plot_daily_scatters(ds, "rho_ideal", output_dir)


#%% visual check
plot_daily_scatters(ds_clean, "q", output_dir)


#%%save with all additional moisture variables

savepath = Path(r"D:\HEFEXIII\Tower\Licor")
ds_clean.to_netcdf(savepath / "Smartflux_20Hz_additionalvariables.nc")

#%%save with variables for post processing/flux calculation only
rename_dict2 = {
               "Temperature (C)": "Tair",
               "H2O (g m^-3)": "rho_v",
               "Pressure (hPa)": "p"
               }

vars_postprocess = ["u", "v", "w", "Ts", "Tair", "p", "rho_v", "rho_ideal"]

ds_subset = ds_clean.rename(rename_dict2)
ds_subset = ds_subset[vars_postprocess]

savepath = Path(r"D:\HEFEXIII\Tower\CR3000_l1")
ds_subset.to_netcdf(savepath / "Smartflux_20Hz_l0_red.nc")







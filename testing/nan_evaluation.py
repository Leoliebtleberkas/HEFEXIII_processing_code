# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 09:43:41 2026

@author: leopo

QC NaN-Analyse für METEK L2 20Hz Dateien
Liest alle metek_L2_20Hz_*.nc und metek_L2_20Hz_smartflux_*.nc Dateien ein,
fügt sie zu zwei Datasets zusammen und berechnet den NaN-Anteil je Variable und Höhe.
"""

import glob
import os
import xarray as xr
import pandas as pd
import numpy as np

# ── Pfad ──────────────────────────────────────────────────────────────────────
DATA_DIR = r"D:\HEFEXIII\Tower\L2\daily_files"

# ── Dateien einlesen ──────────────────────────────────────────────────────────
# Pattern 1: normale METEK-Dateien (nicht smartflux)
files_metek = sorted(
    f for f in glob.glob(os.path.join(DATA_DIR, "metek_L2_20Hz_????-??-??.nc"))
    if "smartflux" not in os.path.basename(f)
)

# Pattern 2: SmartFlux-Dateien
files_smartflux = sorted(
    glob.glob(os.path.join(DATA_DIR, "metek_L2_20Hz_smartflux_????-??-??.nc"))
)

print(f"Gefundene METEK-Dateien:     {len(files_metek)}")
print(f"Gefundene SmartFlux-Dateien: {len(files_smartflux)}")

if not files_metek:
    raise FileNotFoundError(f"Keine METEK-Dateien gefunden in: {DATA_DIR}")
if not files_smartflux:
    raise FileNotFoundError(f"Keine SmartFlux-Dateien gefunden in: {DATA_DIR}")

# ── Datasets zusammenfügen ────────────────────────────────────────────────────
print("\nLade METEK-Dateien …")
ds_metek = xr.open_mfdataset(
    files_metek,
    combine="by_coords",
    engine="netcdf4",
)

print("Lade SmartFlux-Dateien …")
ds_smartflux = xr.open_mfdataset(
    files_smartflux,
    combine="by_coords",
    engine="netcdf4",
)

# ── Variablen-Subset ──────────────────────────────────────────────────────────
REQUIRED_VARS = ["u", "v", "w", "Ts"]
OPTIONAL_VARS = ["rho_v"]


def subset_ds(ds, label):
    """Wählt gewünschte Variablen aus; optionale werden nur hinzugefügt wenn vorhanden."""
    avail = list(ds.data_vars)
    missing_req = [v for v in REQUIRED_VARS if v not in avail]
    if missing_req:
        print(f"  [{label}] WARNUNG – fehlende Pflicht-Variablen: {missing_req}")

    keep = [v for v in REQUIRED_VARS if v in avail]
    keep += [v for v in OPTIONAL_VARS if v in avail]

    present_opt = [v for v in OPTIONAL_VARS if v in avail]
    absent_opt  = [v for v in OPTIONAL_VARS if v not in avail]
    print(f"  [{label}] Variablen im Subset:  {keep}")
    if absent_opt:
        print(f"  [{label}] Optionale nicht vorhanden: {absent_opt}")

    return ds[keep]


print("\nErstelle Subsets …")
ds_metek     = subset_ds(ds_metek,     "metek")
ds_smartflux = subset_ds(ds_smartflux, "smartflux")

# ── NaN-Analyse ───────────────────────────────────────────────────────────────
def nan_percent(ds, label):
    """
    Berechnet für jede Variable und jede heights-Koordinate den
    prozentualen NaN-Anteil entlang der time-Dimension.

    Gibt einen DataFrame zurück mit MultiIndex (variable, height).
    """
    rows = []

    for var in ds.data_vars:
        da = ds[var]

        if "heights" not in da.dims:
            # Variable ohne heights-Dimension → eine Zeile
            total  = da.sizes["time"]
            n_nan  = int(da.isnull().sum(dim="time").values)
            pct    = 100.0 * n_nan / total if total > 0 else np.nan
            rows.append({
                "dataset":  label,
                "variable": var,
                "height":   "–",
                "n_total":  total,
                "n_nan":    n_nan,
                "nan_%":    round(pct, 2),
            })
        else:
            # Variable mit heights-Dimension → eine Zeile pro Höhe
            for h in da["heights"].values:
                da_h   = da.sel(heights=h)
                total  = da_h.sizes["time"]
                n_nan  = int(da_h.isnull().sum(dim="time").values)
                pct    = 100.0 * n_nan / total if total > 0 else np.nan
                rows.append({
                    "dataset":  label,
                    "variable": var,
                    "height":   h,
                    "n_total":  total,
                    "n_nan":    n_nan,
                    "nan_%":    round(pct, 2),
                })

    return pd.DataFrame(rows)


print("\n── NaN-Analyse ──────────────────────────────────────────────────────────")

df_metek     = nan_percent(ds_metek,     "metek")
df_smartflux = nan_percent(ds_smartflux, "smartflux")
df_all       = pd.concat([df_metek, df_smartflux], ignore_index=True)

# Ausgabe
pd.set_option("display.max_rows", 200)
pd.set_option("display.float_format", "{:.2f}".format)

print("\n=== METEK ===")
print(df_metek.to_string(index=False))

print("\n=== SmartFlux ===")
print(df_smartflux.to_string(index=False))

# Optional: als CSV speichern
out_csv = os.path.join(DATA_DIR, "nan_analysis.csv")
df_all.to_csv(out_csv, index=False)
print(f"\nErgebnisse gespeichert: {out_csv}")
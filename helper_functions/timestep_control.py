# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 11:48:28 2026

@author: leopo
"""

import numpy as np
import pandas as pd

def split_by_day_rightclosed(ds):
    """
    Teilt einen Datensatz tagesweise auf, wobei 00:00:00.000 zum Vortag gehört.
    (konsistent mit resample closed='right', label='right')
    Ergebnis: Tag beginnt bei 00:00:00.050 und endet bei 00:00:00.000 des Folgetages.
    """
    # Verschiebe Zeit um 1ns nach hinten für die Tageseinteilung
    # --> 00:00:00.000 wird zu 23:59:59.999... des Vortages
    time_shifted = ds.time.values - np.timedelta64(1, 'ns')
    dates = pd.DatetimeIndex(time_shifted).normalize()  # auf Mitternacht runden
    unique_dates = sorted(set(dates))
    
    result = []
    for date in unique_dates:
        mask = dates == date
        daily = ds.isel(time=mask)
        result.append((date, daily))
    
    return result
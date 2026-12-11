# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 14:51:35 2026

@author: leopo
"""

import numpy as np 
from coordinate_rotation_xr_functions import *


#%%test case 1
#rotation around z

u = 2
v = 0
angle = 45

u_rot, v_rot = correct_zaxis(u, v, angle)

#%%test case 2
#rotation around y
u = 2
w = 0
angle = 45
#this means that the upper part of the sensor would tilt to the left, looking 
#from sensor head to sensor rod
#

u_rot, w_rot = correct_yaxis(u, w, -1 * angle)

#%%test case 3
#rotation around x
v = 2
w = 0
angle = 45
#this means that

v_rot, w_rot = correct_xaxis(v, w, -1 * angle)
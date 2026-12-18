#!/usr/bin/env python3

##############################################################################
# 1 Necessary modules
##############################################################################

# Describe this file...

##############################################################

import math
import argparse
import os
import xarray as xr
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import glob
import shutil
from datetime import datetime
import subprocess
import sys
sys.path.append('/home/aki/pyrtlib')
from pyrtlib.climatology import AtmosphericProfiles as atmp
from pyrtlib.tb_spectrum import TbCloudRTE
from pyrtlib.utils import ppmv2gkg, mr2rh

##############################################################################
# 2nd Used Functions
##############################################################################

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Preprocess radiosonde data for RTTOV-gb input format."
    )
    # Define default output path and file:
    outpath = "~/PhD_data/TB_preproc_and_proc_results/"
    outfile_py = "4campaigns_PyRTlib_R24_processed_TBs_from_rs.nc"  
    outfile_a = "4campaigns_ARMS_gb_processed_TBs_from_rs.nc"  
    outfile_r_cloudy = "4campaigns_RTTOV_gb_processed_TBs_from_rs_cloudy.nc"     
    outfile_r = "4campaigns_RTTOV_gb_processed_TBs_from_rs_clear.nc"   
    outfile = "4campaigns_3models_all_results.nc"
    outfile_a2 = "4campaigns_ARMS2_gb_processed_TBs_from_rs.nc"  
    outfile_m = "4campaigns_LBL_torchMWRT_processed_TBs_from_rs_clear.nc"  
    outfile_mc = "4campaigns_LBL_torchMWRT_processed_TBs_from_rs_cloudy.nc"  

    parser.add_argument(
        "--pyrtlib", "-p",
        type=str,
        default=os.path.expanduser(outpath+outfile_py),
        help="Where to find PyRTlib TBs"
    )  
    parser.add_argument(
        "--armsgb", "-a",
        type=str,
        default=os.path.expanduser(outpath+outfile_a),
        help="Where to find ARMS-gb TBs"
    )   
    parser.add_argument(
        "--armsgb2", "-a2",
        type=str,
        default=os.path.expanduser(outpath+outfile_a2),
        help="Where to find ARMS-gb TBs"
    )   
    parser.add_argument(
        "--rttovgb", "-r",
        type=str,
        default=os.path.expanduser(outpath+outfile_r),
        help="Where to find RTTOV-gb TBs (not processing liquid water)"
    )   
    parser.add_argument(
        "--rttovgb_cloudy", "-rc",
        type=str,
        default=os.path.expanduser(outpath+outfile_r_cloudy),
        help="Where to find RTTOV-gb TBs (cloudy)"
    )     
    parser.add_argument(
        "--mwrpysim", "-m",
        type=str,
        default=os.path.expanduser(outpath+outfile_m),
        help="Where to find MWRpySim TBs (clear sky)"
    )  
    parser.add_argument(
        "--mwrpysim_c", "-mc",
        type=str,
        default=os.path.expanduser(outpath+outfile_mc),
        help="Where to find MWRpySim TBs (cloudy)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=os.path.expanduser(outpath+outfile),
        help="Where to save summarized NetCDF of Inputs and Output TBs"
    )                     
    return parser.parse_args()

##############################################################################

def ensure_datetime_time(ds):
    if not np.issubdtype(ds["time"].dtype, np.datetime64):
        ds = ds.assign_coords(time=pd.to_datetime(ds["time"].values, unit="s"))
    return ds.sortby("time")

##############################################################################
# 3rd: Main code:
##############################################################################

if __name__=="__main__":
    args = parse_arguments()
    
    ds_py  = ensure_datetime_time(xr.open_dataset(args.pyrtlib))
    # ds_ar  = ensure_datetime_time(xr.open_dataset(args.armsgb))
    ds_ar2 = ensure_datetime_time(xr.open_dataset(args.armsgb2))
    ds_rt  = ensure_datetime_time(xr.open_dataset(args.rttovgb))
    ds_rtc  = ensure_datetime_time(xr.open_dataset(args.rttovgb_cloudy))
    ds_m  = ensure_datetime_time(xr.open_dataset(args.mwrpysim))
    ds_mc  = ensure_datetime_time(xr.open_dataset(args.mwrpysim_c))
    ds_new = ds_rt.copy()

    ###############
    # Maybe I will have to add other variables here:
    # ds_new["TBs_ARMS_gb"] = ds_ar["TBs_ARMS_gb"]
    ds_new["TBs_ARMS_gb2"] = ds_ar2["TBs_ARMS_gb2"]
    ds_new["TBs_PyRTlib_R24"] = ds_py["TBs_PyRTlib_R24"]
    ds_new["TBs_PyRTlib_R17"] = ds_py["TBs_PyRTlib_R17"]
    ds_new["TBs_PyRTlib_R98"] = ds_py["TBs_PyRTlib_R98"]
    ds_new["TBs_PyRTlib_R20"] = ds_py["TBs_PyRTlib_R20"]
    ds_new["TBs_RTTOV_gb_lw"] = ds_rtc["TBs_RTTOV_gb"]
    ds_new["TBs_RTTOV_gb_lw"].attrs["description"] = "TBs by RTTOV-gb including liquid water / clouds into RTM processing."
    ds_new["TBs_MWRpySim"] = ds_m["TBs_LBL"]
    ds_new["TBs_MWRpySim_lw"] = ds_mc["TBs_LBL"]

    # 2nd Print dataset to NetCDF
    ds_new.to_netcdf(args.output, format="NETCDF4_CLASSIC")

   
        

        


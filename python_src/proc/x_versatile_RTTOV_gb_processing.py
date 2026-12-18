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
import re
sys.path.append('/home/aki/pyrtlib')
from pyrtlib.climatology import AtmosphericProfiles as atmp
from pyrtlib.tb_spectrum import TbCloudRTE
from pyrtlib.utils import ppmv2gkg, mr2rh

##############################################################################
# 1.5: Parameter
##############################################################################

n_levels=180
batch_size=20

##############################################################################
# 2nd Used Functions
##############################################################################

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="This script processes radiosondes into TBs via RTTOV-gb"
    )
    
    # Define default output path and file:
    outpath = "~/PhD_data/TB_preproc_and_proc_results/"
    outfile = "4campaigns_RTTOV_gb_processed_TBs_from_rs.nc"    
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=os.path.expanduser(\
            outpath+"complete_Socles_FESSTVaL_vitI_vitII.nc"),
        help="NetCDF file with rs and MWR data"
    )
    parser.add_argument(
        "--rttov", "-r",
        type=str,
        default=os.path.expanduser("~/RTTOV-gb/rttov_test/test_example_k.1"),
        help="RTTOV-gb directory with input profile!"
    )    
    parser.add_argument(
        "--script", "-s",
        type=str,
        default=os.path.expanduser("~/RTTOV-gb/rttov_test/run_apschera.sh"),
        help="Shell Script to run RTTOV-gb on profiles!"
    )      
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=os.path.expanduser(outpath+outfile),
        help="Where to save summarized NetCDF of Inputs and Output TBs"
    )     
    parser.add_argument(
        "--sky",
        choices=["cloudy", "clear"],
        default="cloudy",
        help="cloudy: use Level_Liquid; clear: liquid water set to 0 (clear sky)"
    )
    args = parser.parse_args()

    # add suffix _cloudy / _clear to the output file (only once)
    root, ext = os.path.splitext(args.output)
    suffix = f"_{args.sky}"
    if not root.endswith(suffix):
        args.output = root + suffix + ext
    return args

##############################################################################
# RTTOV-gb:
##############################################################################

def write1profile2str(t_array, ppmv_array,length_value,\
        p_array, liquid_array, height_in_km=0., deg_lat=50.,\
        zenith_angle=0., clear_sky_bool=False):
    string = ""
    
    if clear_sky_bool:
        liquid_array = np.array([0.]*len(liquid_array))
    
    for value in p_array:
        string+=f"{value:8.4f}\n"
    for value in t_array:
        string+=f"{value:6.3f}\n"
    for value in ppmv_array:
        string+=f"{value:9.4f}\n"
    for value in liquid_array:
        string+=f"{value:12.6E}\n"
    string+=f"{t_array[-1]:10.4f}{p_array[-1]:10.2f}\n"
    string+=f"{height_in_km:6.3f}{deg_lat:6.1f}\n"
    string+=f"{zenith_angle:6.1f}\n"
        
    return string

##############################################################################

def check4NANs_in_time_crop_ele(ds, t_index, ele_index):
    # Extract the relevant DataArrays for the given indices
    temp_arr = ds["Level_Temperature"].values[:, t_index]
    ppmvs_arr = ds["Level_ppmvs"].values[:, t_index]
    press_arr = ds["Level_Pressure"].values[:, t_index]
    liquid_arr = ds["Level_Liquid"].values[:, t_index]
    
    # Check each array for NaN values
    if np.any(np.isnan(temp_arr)) or \
            np.any(np.isnan(ppmvs_arr)) or \
            np.any(np.isnan(press_arr)) or \
            np.any(np.isnan(liquid_arr)):
        return True
    else:
        return False
        

##############################################################################

def create_RTTOV_gb_in_profiles(ds, args, batch):
    profiles = ""
    valid_indices = []

    for i in batch:    
        for k, elevation in enumerate(ds["elevation"].values):
            if check4NANs_in_time_crop_ele(ds, i,k):
                pass
            else:
                profile1 = write1profile2str(\
                         ds["Level_Temperature"].values[:,i],\
                         ds["Level_ppmvs"].values[:,i],\
                         len(ds["Level_ppmvs"].values[:,i]),\
                         ds["Level_Pressure"].values[:,i],\
                         ds["Level_Liquid"].values[:,i],\
                         height_in_km=ds["Surface_Altitude"].values[i],\
                         deg_lat=ds["Latitude"].values[i],\
                         zenith_angle=90.-elevation,\
                         clear_sky_bool=(args.sky == "clear"))
                '''
                profile1 = write1profile2str(\
                         ds["Level_Temperature"].values[:,i],\
                         ds["Level_ppmvs"].values[:,i],\
                         len(ds["Level_ppmvs"].values[:,i]),\
                         ds["Level_Pressure"].values[:,i],\
                         ds["Level_Liquid"].values[:,i],\
                         height_in_km=ds["Surface_Altitude"].values[i],\
                         deg_lat=ds["Latitude"].values[i],\
                         zenith_angle=90.-elevation)
                '''
                profiles+=profile1
                valid_indices.append((i,k))
                              
    # After loops - save results:
    dir_name = os.path.dirname(args.input)
    outfile = str(dir_name)+"/rttov_profs/prof_plev"+str(i)+".dat"
    out = open(outfile, "w")
    out.write(profiles)
    out.close()
         
    return outfile, valid_indices
    
##############################################################################

def batch_creator(array, batch_size):
    i=0
    while i*batch_size<len(array)-1:
        if i*batch_size+batch_size<len(array)-1:
            yield range(i*batch_size,i*batch_size+batch_size)
        else:
            yield range(i*batch_size,len(array))
        i+=1

##############################################################################

def run_rttov_gb(outfile, valid_indices, args,nlevels = n_levels):

    # 1st Copy prof_plev.dat to inputs
    where2 = args.rttov+"/prof_plev.dat"
    shutil.copy(outfile, where2)
    
    # 2nd edit run script for level number:
    script_file = args.script
    nlevels = n_levels
    nprofs = len(valid_indices)
    with open(script_file, "r") as f:
        lines = f.readlines()
        # Zeile 30 (Index 29) ersetzen
    lines[28] = f"NPROF={nprofs}\n"    
    lines[29] = f"NLEVELS={nlevels}\n"
    with open(script_file, "w") as f:
        f.writelines(lines)    
        
    # 3rd run RTTOV-gb
    rttov_dir = os.path.dirname(args.script)
    subprocess.run(["bash", args.script, "ARCH=gfortran-openmp"], cwd=rttov_dir)    
    
    return 0
    
##############################################################################

# ── regular expressions for the RTTOV-gb text output ──────────────────────────
_RE_PROFILE = re.compile(r"^\s*Profile\s+(\d+)\b")              # "Profile     12"
_RE_CHANNEL = re.compile(r"^\s*Channel\s+(\d+)\s*$")            # "Channel        3" (Jacobian block)
_RE_FLOAT   = re.compile(r"[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?")   # 0.123, -1.2E-03, also glued numbers
_RE_DEC     = re.compile(r"\d\.\d+")                            # positive decimals (transmittances)


def _floats(line):
    """All decimal numbers of a line (integers such as level numbers are ignored)."""
    return [float(x.replace("D", "E").replace("d", "e")) for x in _RE_FLOAT.findall(line)]


def get_rttov_outputs(valid_indices, rttovgb_outfile=
        "/home/aki/RTTOV-gb/rttov_test/test_example_k.1/output_example_k.dat.gfortran-openmp",
        batch_size=batch_size, n_levels=n_levels, n_elev=10, batch_start=None, n_chan=14):
    """
    Read TBs, surface-to-space transmittances, level transmittances and Jacobians
    from the RTTOV-gb text output.

    valid_indices : list of (time index, elevation index), one entry per RTTOV profile (same order)
    batch_start   : first time index of this batch (None: time index % batch_size, as before)
    Returns tbs, trans (batch, chan, ele), trans_by_lev (batch, lev, chan, ele),
            jacs_by_lev (batch, lev, chan, ele, 4: p, T, ppmv, liq)
    """
    print("Reading in RTTOV-gb output from: ", rttovgb_outfile)
    tbs          = np.full((batch_size, n_chan, n_elev), np.nan)
    trans        = np.full((batch_size, n_chan, n_elev), np.nan)
    trans_by_lev = np.full((batch_size, n_levels, n_chan, n_elev), np.nan)
    jacs_by_lev  = np.full((batch_size, n_levels, n_chan, n_elev, 4), np.nan)

    t = e = ch = None            # current time index (within batch), elevation index, Jacobian channel
    mode, buf = None, []         # mode: "tb", "trans", "levtrans", "jac"
    rows10, rows4, jrows = [], [], []

    def flush_levtrans():
        """Write collected level transmittances (10-channel and 4-channel rows) of the current profile."""
        if t is None:
            return
        n10, n4 = min(len(rows10), n_levels), min(len(rows4), n_levels)
        if n10:
            trans_by_lev[t, :n10, :10, e] = np.array(rows10[:n10])
        if n4:
            trans_by_lev[t, :n4, 10:, e] = np.array(rows4[:n4])

    def flush_jac():
        if t is not None and ch is not None and jrows:
            n = min(len(jrows), n_levels)
            jacs_by_lev[t, :n, ch, e, :] = np.array(jrows[:n])

    with open(rttovgb_outfile, "r") as f:
        for line in f:
            # ── new profile ──────────────────────────────────────────────────
            m = _RE_PROFILE.match(line)
            if m:
                flush_levtrans(); flush_jac()
                rows10, rows4, jrows, mode = [], [], [], None
                p = int(m.group(1)) - 1
                if p >= len(valid_indices):
                    print(f"  WARNING: profile {p + 1} in output, but only {len(valid_indices)} profiles sent")
                    t = None
                    continue
                t_abs, e = valid_indices[p]
                t = t_abs - batch_start if batch_start is not None else t_abs % batch_size
                continue
            if t is None:
                continue

            # ── section headers ──────────────────────────────────────────────
            if "CALCULATED BRIGHTNESS TEMPERATURES" in line:
                mode, buf = "tb", []
                continue
            if "CALCULATED SURFACE TO SPACE TRANSMITTANCE" in line:
                mode, buf = "trans", []
                continue
            if "Level to surface transmittances" in line:
                mode = "levtrans"
                continue
            mc = _RE_CHANNEL.match(line)
            if mc:
                flush_jac()
                mode, ch, jrows = "jac", int(mc.group(1)) - 1, []
                continue

            # ── section contents ─────────────────────────────────────────────
            if mode in ("tb", "trans"):
                buf += _floats(line)
                if len(buf) >= n_chan:
                    (tbs if mode == "tb" else trans)[t, :, e] = buf[:n_chan]
                    mode = None
            elif mode == "levtrans":
                vals = [float(v) for v in _RE_DEC.findall(line)]
                if len(vals) == 10:
                    rows10.append(vals)
                elif len(vals) == 4:
                    rows4.append(vals)
                elif vals:
                    print(f"  WARNING level transmittance (time {t}, ele {e}): {len(vals)} values: {line.strip()!r}")
                if len(rows10) >= n_levels and len(rows4) >= n_levels:
                    mode = None
            elif mode == "jac":
                vals = _floats(line)
                if len(vals) >= 4:
                    jrows.append(vals[-4:])                    # p, T, ppmv, liq (level number dropped)
                    if len(jrows) >= n_levels:
                        flush_jac(); jrows, mode = [], None
                elif jrows:                                    # block ended early
                    flush_jac(); jrows, mode = [], None

    flush_levtrans(); flush_jac()
    print("Finished reading RTTOV-gb output from: ", rttovgb_outfile)
    return tbs, trans, trans_by_lev, jacs_by_lev
'''
def get_rttov_outputs_old(valid_indices, rttovgb_outfile=\
        "/home/aki/RTTOV-gb/rttov_test/test_example_k.1/output_example_k.dat.gfortran-openmp",\
                   batch_size=batch_size,n_levels=n_levels, n_elev =10):
    print("Reading in RTTOV-gb output from: ", rttovgb_outfile)
    
    tbs = np.full((batch_size, 14,n_elev), np.nan)
    trans = np.full((batch_size, 14,n_elev), np.nan)
    # time, channel, elevation
    trans_by_lev=np.full((batch_size,n_levels, 14, n_elev), np.nan)
    jacs_by_lev=np.full((batch_size, n_levels, 14, n_elev, 4), np.nan)
    
    switch = False
    switch_t = False
    sw_trans_by_lev=False
    sw_jacs_by_lev=False
    switch_count = 0
    switcht_count = 0
    sw_c_trans_by_lev = 0
    sw_c_jacs_by_lev = 0
    tb_string = ""
    trans_string = ""
    string_jc_by_lev=""
    string_tr_by_lev = ""
    
    file = open(rttovgb_outfile, "r")
    
    # Read in TBs: 
    for i, line in enumerate(file.readlines()):
            
        if "Profile      " in line:
            prof_idx=int(line.split(" ")[-1])-1
            ################################### 
            #print("***************************")
            #print("line_idx: ", i)
            #print("batch_size:", batch_size)
            #print("prof_idx: ", prof_idx)

            # bie profile Idex = 247 ist valid_indices zu klein...

            rs_time_idx, ele_idx = valid_indices[prof_idx] 
            #print("rs_time_idx: ",rs_time_idx, "ele_idx:",ele_idx )
            rs_time_idx = rs_time_idx%batch_size
            #print(" rs_time_idx after mod: ",rs_time_idx)
            #####################################
        
        if switch and switch_count<2:
            switch_count+= 1
            tb_string+= line
        elif "CALCULATED BRIGHTNESS TEMPERATURES (K):" in line:
            switch = True
        elif switch:
            switch = False
            liste = tb_string.split(" ")
            tbs_rs = [float(s.strip("\n")) for s in liste if s.strip() != ""]
            tb_string = ""
            switch_count = 0
            tbs[rs_time_idx, :, ele_idx] = np.array(tbs_rs)
            # print("TBs rs: ", np.array(tbs_rs))
            
        # Read in Tot Transmittances:     
        if switch_t and switcht_count<2:
            switcht_count+= 1
            trans_string+= line
        elif "CALCULATED SURFACE TO SPACE TRANSMITTANCE:" in line:
            switch_t = True
        elif switch_t:
            switch_t = False
            liste = trans_string.split(" ")
            tot_trans_by_chan = [float(s.strip("\n")) for s in liste if s.strip() != ""]
            trans_string = ""
            switcht_count = 0
            trans[rs_time_idx, :, ele_idx]=np.array(tot_trans_by_chan)
          
        # Read in Lev Transmittances:   
        if sw_trans_by_lev and sw_c_trans_by_lev<n_levels:
            sw_c_trans_by_lev+= 1
            string_tr_by_lev+= line
        elif "Level to surface transmittances for channels" in line:
            sw_trans_by_lev = True
        elif sw_trans_by_lev:
            sw_trans_by_lev = False
            liste = string_tr_by_lev.split("\n")[1:]  #.split(" ")
            for j, line in enumerate(liste):
                list_of_numbers = line.split(" ")
                trans_by_lev1 = [float(s) for s in list_of_numbers if s.strip() != "" and s.strip() != "**"]
                if len(trans_by_lev1)<4:
                    break
                elif 4<=len(trans_by_lev1)<5:
                    trans_by_lev[rs_time_idx, j,10:, ele_idx]=\
                        np.array(trans_by_lev1)
                elif 5<=len(trans_by_lev1)<6:
                    trans_by_lev[rs_time_idx, j,10:, ele_idx] =\
                        np.array(trans_by_lev1[1:])                  
                elif j<99:
                    trans_by_lev[rs_time_idx, j,:10, ele_idx] =\
                        np.array(trans_by_lev1[1:])
                else:
                    trans_by_lev[rs_time_idx, j,:10, ele_idx] =\
                        np.array(trans_by_lev1)            
            string_tr_by_lev = ""
            sw_c_trans_by_lev = 0              
        
        # Read in Jacobians somehow:       
        if "Channel        " in line:
            sw_jacs_by_lev = True
            ch_idx = int(line.split("Channel")[-1])-1
        if sw_jacs_by_lev and sw_c_jacs_by_lev<n_levels+3:
            sw_c_jacs_by_lev+= 1
            string_jc_by_lev+= line
        elif sw_jacs_by_lev:
            liste = string_jc_by_lev.split("\n")[3:n_levels+3]
            for j, line in enumerate(liste):
                werte = line.split()
                jacs_by_lev[rs_time_idx, j, ch_idx, ele_idx, :]=\
                    werte[1:]
            string_jc_by_lev=""
            sw_jacs_by_lev = False
            sw_c_jacs_by_lev= 0
            
    file.close()
    print("Finished reading RTTOV-gb output from: ", rttovgb_outfile)
    return tbs, trans, trans_by_lev, jacs_by_lev
'''
############################################################################## 

def add_rttov_variables_to_ds(
    ds,
    tbs_data,
    trans_data,
    trans_by_lev_data,
    jacs_by_lev_data,
    time_dim='time',
    n_channels_dim='N_Channels',
    n_levels_dim='N_Levels',
    elevation_dim='elevation',
    # crop_dim='Crop'
):
    # Variablen hinzufügen mit Attributen
    ds['TBs_RTTOV_gb'] = ( (time_dim, n_channels_dim, elevation_dim), tbs_data )
    ds['TBs_RTTOV_gb'].attrs = {
        "units": "K",
        "long_name": "Brightness temperatures from RTTOV-gb",
        "description": "TBs were derived with Fast RTE from radiosonde profiles."
    }

    ds['ttrans_RTTOV_gb'] = ( (time_dim, n_channels_dim, elevation_dim), trans_data )
    ds['ttrans_RTTOV_gb'].attrs = {
        "units": "dimensionless",
        "long_name": "Total Transmissivities by channel from RTTOV-gb",
        "description": "Transmissivities were derived with Fast RTE from radiosonde profiles."
    }

    ds['levtrans_RTTOV_gb'] = ( (time_dim, n_levels_dim, n_channels_dim, elevation_dim), trans_by_lev_data )
    ds['levtrans_RTTOV_gb'].attrs = {
        "units": "dimensionless",
        "long_name": "Level Transmissivities by channel from RTTOV-gb",
        "description": "Transmissivities were derived with Fast RTE from radiosonde profiles."
    }

    # Jacobian p (pressure levels)
    jac_p = jacs_by_lev_data[:, :, 0, 0, 0]
    # Jacobian_p_RTTOV_gb'
    ds['Jacobian_p_RTTOV_gb'] = ((time_dim, n_levels_dim),\
       jac_p ) 
    ds['Jacobian_p_RTTOV_gb'].attrs = {
        "units": "hPa",
        "long_name": "Pressure levels for Sensitivities from RTTOV-gb"
    }

    # Jacobian T (temperature)
    jac_t = jacs_by_lev_data[:, :, :, :, 1]
    ds['Jacobian_T_RTTOV_gb'] = ( (time_dim, n_levels_dim, n_channels_dim, elevation_dim), jac_t )
    ds['Jacobian_T_RTTOV_gb'].attrs = {
        "units": "K K-1",
        "long_name": "TB Level Sensitivities to temperature by channel from RTTOV-gb",
        "description": "Sensitivities were derived with Fast RTE from radiosonde profiles."
    }

    # Jacobian ppmv (Wasserstoff-Verschiebung)
    jac_ppmv = jacs_by_lev_data[:, :, :, :, 2]
    ds['Jacobian_ppmv_RTTOV_gb'] = ( (time_dim, n_levels_dim, n_channels_dim, elevation_dim), jac_ppmv )
    ds['Jacobian_ppmv_RTTOV_gb'].attrs = {
        "units": "K ppmv-1",
        "long_name": "TB Level Sensitivities to WV by channel from RTTOV-gb",
        "description": "Sensitivities were derived with Fast RTE from radiosonde profiles."
    }

    # Jacobian liq (liquide Wassergehalt)
    jac_liq = jacs_by_lev_data[:, :, :, :, 3]
    ds['Jacobian_liq_RTTOV_gb'] = ( (time_dim, n_levels_dim, n_channels_dim, elevation_dim), jac_liq )
    ds['Jacobian_liq_RTTOV_gb'].attrs = {
        "units": "K kg kg-1",
        "long_name": "TB Level Sensitivities to liquid water content by channel from RTTOV-gb",
        "description": "Sensitivities were derived with Fast RTE from radiosonde profiles."
    }
    return ds

##############################################################################

def derive_TBs4RTTOV_gb(ds, args, batch_size=batch_size):
    all_valid_indices = []
    all_tbs = []
    all_trans = []
    all_trans_by_lev = []
    all_jacs_by_lev = []
    n_elev = len(ds["elevation"])
    
    for m, batch in enumerate(batch_creator(ds["time"].values, batch_size)):
        print("batch: ", batch, " of total ",\
            len(ds["time"].values), " in processing")
        
        # 1st Create prof_plev file from ds:
        outfile, valid_indices = create_RTTOV_gb_in_profiles(ds, args, batch)
        all_valid_indices+=valid_indices

        # 2nd Run RTTOV-gb on them:
        run_rttov_gb(outfile, valid_indices, args)       

        # 3rd Extract RTTOV-gb TBs:
        tbs, trans, trans_by_lev, jacs_by_lev = get_rttov_outputs(valid_indices,
            batch_size=len(batch), batch_start=batch[0],
            rttovgb_outfile="/home/aki/RTTOV-gb/rttov_test/test_example_k.1/output_example_k.dat.gfortran-openmp",
            n_elev=n_elev)
            
        # Smaller Jacobian files:
        #write_jacobians_and_level_transmissions_to_file(trans_by_lev,\
        #    jacs_by_lev, batch, args,ds, valid_indices)
            
        all_tbs.append(tbs)
        all_trans.append(trans) 
        all_trans_by_lev.append(trans_by_lev)    
        all_jacs_by_lev.append(jacs_by_lev)   

    # Nach der Schleife alles zusammenfügen:
    tbs_concat = np.concatenate(all_tbs, axis=0)
    trans_concat = np.concatenate(all_trans, axis=0)
    trans_by_lev_concat = np.concatenate(all_trans_by_lev, axis=0)
    jacs_by_lev_concat = np.concatenate(all_jacs_by_lev, axis=0)
    ds = add_rttov_variables_to_ds(ds, tbs_concat, trans_concat,\
         trans_by_lev_concat, jacs_by_lev_concat)
      
    return ds

##############################################################################
# 3rd: Main code:
##############################################################################

if __name__=="__main__":
    args = parse_arguments()
    print(f"RTTOV-gb processing: sky = {args.sky}  ->  {args.output}")
    ds = xr.open_dataset(args.input)

    # 1 Derive TBs for all elevations  for RTTOV-gb
    ds_new = derive_TBs4RTTOV_gb(ds, args)
    ds_new.attrs["rttov_gb_sky"] = args.sky
    ds_new.attrs["rttov_gb_sky_note"] = ("clear: Level_Liquid set to 0 in RTTOV-gb input"
                                         if args.sky == "clear" else "cloudy: Level_Liquid used")

    # 2 Print dataset to NetCDF
    ds_new.to_netcdf(args.output, format="NETCDF4_CLASSIC")

'''
if __name__=="__main__":
    args = parse_arguments()
    ds = xr.open_dataset(args.input)
    
    # 1 Derive TBs for all elevations  for RTTOV-gb
    ds_new = derive_TBs4RTTOV_gb(ds, args)

    # 2 Print dataset to NetCDF
    ds_new.to_netcdf(args.output, format="NETCDF4_CLASSIC")
'''        

        


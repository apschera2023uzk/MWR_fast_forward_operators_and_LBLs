#!/usr/bin/env python3
"""
LBL (torchMWRT) brightness temperatures from the same radiosonde profiles
that are given to RTTOV-gb (x_versatile_RTTOV_gb_processing.py).

Input : NetCDF with Level_Pressure [hPa], Level_Temperature [K], Level_ppmvs [ppmv],
        Level_Liquid [kg/kg], Surface_Altitude, elevation   (dims: level x time)
Output: input dataset + TBs_LBL (time, N_Channels, elevation), suffix _cloudy / _clear
"""

import argparse
import os
import sys

import numpy as np
import xarray as xr
from torchMWRT import AtmProfile, RTModel

##############################################################################
# Parameters
##############################################################################

HATPRO_FREQS = np.array([22.24, 23.04, 23.84, 25.44, 26.24, 27.84, 31.40,
                         51.26, 52.28, 53.86, 54.94, 56.66, 57.30, 58.00])
R_D = 287.05            # J kg-1 K-1
G0 = 9.80665            # m s-2
EPS = 0.621981          # M_H2O / M_dry

##############################################################################
# Argument parser
##############################################################################

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="LBL (torchMWRT) TBs from radiosonde profiles (same input as RTTOV-gb)")
    outpath = "~/PhD_data/TB_preproc_and_proc_results/"
    parser.add_argument("--input", "-i", type=str,
        default=os.path.expanduser(outpath + "complete_Socles_FESSTVaL_vitI_vitII.nc"),
        help="NetCDF file with rs profiles (RTTOV-gb input file)")
    parser.add_argument("--output", "-o", type=str,
        default=os.path.expanduser(outpath + "4campaigns_LBL_torchMWRT_processed_TBs_from_rs.nc"),
        help="Output NetCDF (suffix _cloudy/_clear is added)")
    parser.add_argument("--sky", choices=["cloudy", "clear"], default="cloudy",
        help="cloudy: use Level_Liquid; clear: liquid water set to 0")
    parser.add_argument("--absmdl", type=str, default="R24",
        help="torchMWRT absorption model, e.g. R98, R03, R16, R17, R19, R20, R22, R23, R24, MWL24")
    #parser.add_argument("--height-var", type=str, default=None,
    #    help="Variable with level heights [m a.s.l.]; default: hypsometric from p, T, q")
    parser.add_argument("--ppmv-ref", choices=["dry", "moist"], default="dry",
        help="Level_ppmvs relative to dry air (RTTOV default) or moist air")
    parser.add_argument("--n-test", type=int, default=None,
        help="Process only the first N valid profiles (test mode, output gets _test suffix)")
    args = parser.parse_args()

    root, ext = os.path.splitext(args.output)
    for suffix in (f"_{args.sky}", "_test" if args.n_test else ""):
        if suffix and not root.endswith(suffix):
            root += suffix
    args.output = root + ext
    return args

##############################################################################
# Profile helpers
##############################################################################

def profile_has_nan(ds, i):
    """Same filter as check4NANs_in_time_crop_ele in the RTTOV-gb script."""
    for var in ("Level_Temperature", "Level_ppmvs", "Level_Pressure", "Level_Liquid"):
        if np.any(np.isnan(ds[var].values[:, i])):
            return True
    return False

def ppmv_to_q(ppmv, ref="dry"):
    """Water vapour ppmv -> specific humidity [kg/kg]."""
    x = ppmv * 1e-6
    if ref == "dry":                     # x = n_w / n_dry
        mr = EPS * x                     # mixing ratio kg/kg
        return mr / (1.0 + mr)
    return EPS * x / (1.0 - x + EPS * x)  # x = n_w / n_total
'''
def hypsometric_height(p_hpa, T, q, z_sfc_m):
    """Level heights [m a.s.l.] from p, T, q; surface = level with the highest pressure."""
    o = np.argsort(-p_hpa)               # surface first
    p, tv = p_hpa[o], T[o] * (1.0 + 0.608 * q[o])
    dz = R_D / G0 * 0.5 * (tv[1:] + tv[:-1]) * np.log(p[:-1] / p[1:])
    z = np.empty_like(p)
    z[0] = z_sfc_m
    z[1:] = z_sfc_m + np.cumsum(dz)
    out = np.empty_like(z)
    out[o] = z                           # back to the original level order
    return out
'''
def surface_altitude_m(ds, i):
    """Surface_Altitude is given to RTTOV-gb in km; accept m as well."""
    zs = float(ds["Surface_Altitude"].values[i])
    return zs * 1000.0 if zs < 10.0 else zs

##############################################################################
# LBL
##############################################################################

def lbl_profile_tbs(model, T, p_hpa, q, liq_kgkg, z_m, clear=False):
    """TBs (N_Channels, N_elev) for one profile with torchMWRT."""
    o = np.argsort(z_m)                                      # ascending height
    T, p, q, l, z = T[o], p_hpa[o], q[o], liq_kgkg[o], z_m[o]
    if np.any(np.diff(z) <= 0):
        raise ValueError("heights not strictly increasing (duplicate levels?)")
    rho = p * 100.0 / (R_D * T * (1.0 + 0.608 * q))          # moist air density kg/m3
    lwc = np.zeros_like(T) if clear else np.clip(l, 0, None) * rho * 1000.0   # g/m3
    prof = AtmProfile(temperature=T, height=z, pressure=p, q=q, lwc=lwc)
    return model.execute(prof, return_ds=True)["tbtotal"].values  # (frq, ang)


def derive_TBs_LBL(ds, sky="cloudy", absmdl="R24", height_var=None,
                   ppmv_ref="dry", n_test=None):
    eles = ds["elevation"].values
    model = RTModel(freqs=HATPRO_FREQS, angles=eles, absmdl=absmdl)   # build once
    nt = ds.sizes["time"]
    tbs = np.full((nt, len(HATPRO_FREQS), len(eles)), np.nan)
    n_ok = n_fail = n_nan = 0

    for i in range(nt):
        if n_test is not None and n_ok >= n_test:
            break
        if profile_has_nan(ds, i):
            n_nan += 1
            continue
        T = ds["Level_Temperature"].values[:, i].astype(float)
        p = ds["Level_Pressure"].values[:, i].astype(float)
        q = ppmv_to_q(ds["Level_ppmvs"].values[:, i].astype(float), ppmv_ref)
        liq = ds["Level_Liquid"].values[:, i].astype(float)
        z = ds[height_var].values[:, i].astype(float)
        try:
            tbs[i] = lbl_profile_tbs(model, T, p, q, liq, z, clear=(sky == "clear"))
            n_ok += 1
        except (Exception, SystemExit) as e:   # AtmProfile raises SystemExit on non-monotonic heights
            n_fail += 1
            print(f"LBL failed for time index {i}: {e}")
        if n_ok and n_ok % 50 == 0:
            print(f"  {n_ok} profiles done (time index {i}/{nt})")

    print(f"LBL: {n_ok} ok, {n_fail} failed, {n_nan} skipped (NaN in profile)")
    ds["TBs_LBL"] = (("time", "N_Channels", "elevation"), tbs)
    ds["TBs_LBL"].attrs = {"units": "K",
                           "long_name": f"Brightness temperatures from torchMWRT LBL ({sky})",
                           "absorption_model": absmdl,
                           "frequencies_GHz": HATPRO_FREQS}
    return ds

##############################################################################
# Main
##############################################################################

if __name__ == "__main__":
    args = parse_arguments()
    print(f"LBL processing: sky = {args.sky}, absmdl = {args.absmdl}  ->  {args.output}")
    ds = xr.open_dataset(args.input)

    ds_new = derive_TBs_LBL(ds, sky=args.sky, absmdl=args.absmdl,
                            height_var="Level_z", ppmv_ref=args.ppmv_ref,
                            n_test=args.n_test)
    ds_new.attrs["lbl_sky"] = args.sky
    ds_new.attrs["lbl_absorption_model"] = args.absmdl
    # ds_new.attrs["lbl_height"] = args.height_var or "hypsometric from p, T, q and Surface_Altitude"

    if np.all(np.isnan(ds_new["TBs_LBL"].values)):
        sys.exit("No valid LBL TBs computed")

    ds_new.to_netcdf(args.output, format="NETCDF4_CLASSIC")
    print("Saved:", args.output)

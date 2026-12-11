#!/usr/bin/env python3
# build_mfg.py - multi frame generation package (run after fg/build_fg.py):
#   1. time-t variants of mlfi_{4k,8k}_pass190 -> variants.h
#   2. the custom DLSSG (fg/dlssg) -> nvngx_dlssg.dll, and the FFX API shim (fg/mfg/shim.cpp)
#   3. fg/dist/custom/FSR4 MFG/dlssg/: nvngx_dlssg.dll + the RDNA3-patched AMD DLL as
#      amd_fidelityfx_framegeneration_dx12_ml.dll  (OptiScaler: copy "FSR4 MFG" into OptiScaler\custom)
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.dirname(HERE)


def main():
    subprocess.run([sys.executable, os.path.join(HERE, "build_variants.py")], check=True)
    subprocess.run(["cmd.exe", "/c", os.path.join(HERE, "build.bat")], check=True)
    subprocess.run(["cmd.exe", "/c", os.path.join(FG, "dlssg", "build.bat")], check=True)
    dist = os.path.join(FG, "dist", "custom", "FSR4 MFG", "dlssg")
    os.makedirs(dist, exist_ok=True)
    shutil.copy(os.path.join(FG, "dlssg", "nvngx_dlssg.dll"), dist)
    shutil.copy(os.path.join(FG, "dist", "amd_fidelityfx_framegeneration_dx12.dll"),
                os.path.join(dist, "amd_fidelityfx_framegeneration_dx12_ml.dll"))
    print(f"done: {dist}")


if __name__ == "__main__":
    main()

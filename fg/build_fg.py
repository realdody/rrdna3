#!/usr/bin/env python3
# build_fg.py <amd_fidelityfx_framegeneration_dx12.dll 4.0.2> [--gate any|rdna3] [--skip-tests]
#
# End-to-end build of the RDNA3 FP16 frame-generation DLL:
#   1. extract every DXIL container, dump them to IR text, survey the intrinsic usage
#   2. classify: every shader using ANY FP8 wave-matrix operation (classify.py)
#   3. rewrite each to "fast" (ships) and "ref16" (test reference), assemble + validate
#   4. GPU tests (unless --skip-tests): micro tests vs numpy, whole-shader fast == ref16
#   5. patch the DLL -> fg/dist/amd_fidelityfx_framegeneration_dx12.dll
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def step(title, cmd, **kw):
    print(f"== {title}", flush=True)
    r = subprocess.run(cmd, **kw)
    if r.returncode:
        sys.exit(f"step failed: {title}")


def main():
    args = sys.argv[1:]
    gate = "any"
    if "--gate" in args:
        k = args.index("--gate"); gate = args[k + 1]; del args[k:k + 2]
    skip = "--skip-tests" in args
    args = [a for a in args if a != "--skip-tests"]
    if len(args) != 1:
        sys.exit(__doc__)
    dll = args[0]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    step("extract containers", [PY, os.path.join(ROOT, "extract_containers.py"), dll, os.path.join(HERE, "containers")],
         env=env, stdout=subprocess.DEVNULL)
    step("dump + survey", [PY, os.path.join(HERE, "survey.py"), os.path.join(HERE, "containers"), os.path.join(HERE, "ll")], env=env)
    step("classify", [PY, os.path.join(HERE, "classify.py")], env=env)
    if not skip:
        step("micro tests (GPU)", [PY, os.path.join(HERE, "test_micro.py")], env=env)
    # test_passes.py also builds fast/ref16 for every FP8 shader; with --skip-tests build only
    if skip:
        sys.path.insert(0, HERE)
        import test_passes
        for line in open(os.path.join(HERE, "fp8_shaders.txt")):
            h = line.split()[0]
            err = test_passes.build(h)
            if err:
                sys.exit(f"{line.strip()}: {err}")
    else:
        step("whole-shader equivalence (GPU)", [PY, os.path.join(HERE, "test_passes.py")], env=env)
    rep = os.path.join(HERE, "replacements")
    shutil.rmtree(rep, ignore_errors=True)
    os.makedirs(rep)
    for line in open(os.path.join(HERE, "fp8_shaders.txt")):
        h = line.split()[0]
        shutil.copy(os.path.join(HERE, "out", f"{h}.fast.dxil"), os.path.join(rep, f"{h}.dxil"))
    os.makedirs(os.path.join(HERE, "dist"), exist_ok=True)
    out = os.path.join(HERE, "dist", "amd_fidelityfx_framegeneration_dx12.dll")
    step("patch DLL", [PY, os.path.join(HERE, "patch_fg_dll.py"), "--gate", gate, dll, out, rep], env=env)
    print(f"done: {out}")


if __name__ == "__main__":
    main()

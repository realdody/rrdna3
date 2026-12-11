#!/usr/bin/env python3
# test_passes.py [hash...] - whole-shader equivalence for the 30 FP8 mlfi passes.
#
# For every FP8 shader: rewrite to "fast" (what ships) and "ref16" (driver-native F16 loads /
# stores on an F16 expansion of the same data), run both on the GPU with identical random inputs
# through harness.exe and require byte-identical outputs. Also reports GPU time of both flavors:
# ref16 reads pre-expanded F16 data, so it is the speed of a pure-F16 version of the pass.
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DXCOMPILER = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxcompiler.dll"
HARNESS = os.path.join(HERE, "harness", "harness.exe")
REGION = 128 << 20


def build(h):
    for fl in ("fast", "ref16"):
        ll = os.path.join(HERE, "out", f"{h}.{fl}.ll")
        dx = os.path.join(HERE, "out", f"{h}.{fl}.dxil")
        r = subprocess.run([sys.executable, os.path.join(HERE, "rewrite_fg.py"), os.path.join(HERE, "ll", h + ".ll"), ll,
                            "--flavor", fl, "--big", hex(REGION)], capture_output=True, text=True)
        if r.returncode:
            return f"rewrite {fl}: {r.stdout}{r.stderr}"
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "dxilasm.py"), ll, dx, DXCOMPILER], capture_output=True, text=True)
        if r.returncode:
            return f"assemble {fl}: {r.stderr[-1500:]}"
    return None


def main():
    rows = [l.split() for l in open(os.path.join(HERE, "fp8_shaders.txt"))]
    if len(sys.argv) > 1:
        rows = [r for r in rows if r[0] in sys.argv[1:] or r[1] in sys.argv[1:]]
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    fails = 0
    tf = tr = 0.0
    for h, name in rows:
        err = build(h)
        if err:
            print(f"{name}: BUILD FAILED {err}")
            fails += 1
            continue
        res = []
        # (seed, grid, tensor bounds): huge bounds = full-tile epilogue; small bounds also run the
        # masked per-element epilogue for tiles that straddle the tensor edge
        for seed, groups, bounds in ((1, ("2", "2", "1"), None), (2, ("3", "1", "1"), None),
                                     (3, ("3", "3", "1"), ("24", "1")), (4, ("3", "3", "1"), ("40", "2"))):
            r = subprocess.run([HARNESS, "pass", os.path.join(HERE, "out", f"{h}.fast.dxil"), os.path.join(HERE, "out", f"{h}.ref16.dxil"),
                                "--region", str(REGION), "--groups", *groups, "--seed", str(seed)]
                               + (["--bounds", *bounds] if bounds else ["--iters", "20"]),
                               capture_output=True, text=True)
            res.append(r)
        out = "".join(r.stdout + r.stderr for r in res)
        ok = all(r.returncode == 0 for r in res)
        t = re.findall(r"time: fast ([\d.]+) ms  ref16\(native F16 loads\) ([\d.]+) ms", out)
        stats = re.findall(r"bytes written: (\d+) \(fp8 stores in ref: (\d+)\)  mismatches: (\d+)", out)
        tline = ""
        if t:
            f_ms = sum(float(a) for a, b in t); r_ms = sum(float(b) for a, b in t)
            tf += f_ms; tr += r_ms
            tline = f"fast {f_ms:.3f} ms vs native-F16 {r_ms:.3f} ms ({f_ms / r_ms:.2f}x)"
        print(f"{name:18} {'PASS' if ok else 'FAIL'}  written {'/'.join(s[0] for s in stats)} B, fp8-stored {'/'.join(s[1] for s in stats)}, "
              f"mismatches {'/'.join(s[2] for s in stats)}  {tline}")
        if not ok:
            fails += 1
            print("   " + out.strip().replace("\n", "\n   ")[:2500])
    if tr:
        print(f"total GPU time: fast {tf:.3f} ms, native-F16 reference {tr:.3f} ms ({tf / tr:.2f}x)")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

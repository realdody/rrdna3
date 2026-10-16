#!/usr/bin/env python3
# build_replacements.py [hash...] - dump, rewrite and PSO-probe denoiser shaders by container hash.
# The rewriter lives in rewrite/rewrite_fp8.py; accepted results are also copied to
# replacements/<hash>.dxil for patch_deno_dll.py.
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DXC = os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe")
PROBE = os.path.join(HERE, "probe", "probe_pso.exe")
REWRITE = os.path.join(HERE, "rewrite", "rewrite_fp8.py")
CONTAINERS = os.path.join(HERE, "containers")
OUT = os.path.join(HERE, "out")
REPLACEMENTS = os.path.join(HERE, "replacements")

# proof of concept by default: one conversion-only shader, one WMMA tile encoder
DEFAULT = [
    ("mld_Atrous0", "4faf06b692cc4a887a01fa3deb044c8c"),
    ("mld_bt_enc_2_tile_0", "03c1a407303f28ea37964fc3d1817d1b"),
]


def dump(h):
    container = os.path.join(CONTAINERS, h + ".dxil")
    r = subprocess.run([DXC, "-dumpbin", container], capture_output=True)
    raw = r.stdout
    txt = raw.decode("utf-16") if raw[:2] == b"\xff\xfe" else raw.decode("utf-8", "replace")
    os.makedirs(OUT, exist_ok=True)
    ll = os.path.join(OUT, h + ".ll")
    open(ll, "w", encoding="utf-8", newline="\n").write(txt)
    return ll


def main():
    jobs = []
    if len(sys.argv) > 1:
        jobs = [("", h) for h in sys.argv[1:]]
    else:
        # bulk mode: every container with AMD intrinsics
        import json
        wmma = json.load(open(os.path.join(HERE, "wmma.json")))
        jobs = [("", h) for h in sorted(wmma) if wmma[h].get("counts")]
        print(f"bulk build: {len(jobs)} intrinsic-bearing containers")
    os.makedirs(OUT, exist_ok=True)
    ok = bad = failed = 0
    bad_list = []
    for name, h in jobs:
        ll = dump(h)
        dxil = os.path.join(OUT, h + ".f16.dxil")
        r = subprocess.run([sys.executable, REWRITE, ll, dxil], capture_output=True, text=True)
        if r.returncode != 0:
            failed += 1
            bad_list.append((h, "REWRITE-FAIL"))
            print(f"{name} ({h}): REWRITE FAILED\n{r.stdout[-800:]}\n{r.stderr[-1200:]}")
            continue
        notes = [l for l in r.stdout.splitlines() if l.startswith("  note:")]
        p = subprocess.run([PROBE, dxil], capture_output=True, text=True)
        accepted = "ACCEPTED" in p.stdout
        size_src = os.path.getsize(os.path.join(CONTAINERS, h + ".dxil"))
        size_dst = os.path.getsize(dxil)
        if accepted:
            ok += 1
            os.makedirs(REPLACEMENTS, exist_ok=True)
            with open(os.path.join(REPLACEMENTS, h + ".dxil"), "wb") as f:
                f.write(open(dxil, "rb").read())
        else:
            bad += 1
            bad_list.append((h, "REJECTED"))
        print(f"{name} ({h}): {'ACCEPTED' if accepted else 'REJECTED/CRASHED'}  ({size_src} -> {size_dst} bytes)"
              + (f"  [{len(notes)} notes]" if notes else ""))
        for n in notes[:3]:
            print(f"    {n}")
    print()
    print(f"=== accepted {ok}, rejected {bad}, rewrite-failed {failed} of {len(jobs)} ===")
    for h, why in bad_list:
        print(f"  {why}: {h}")


if __name__ == "__main__":
    main()

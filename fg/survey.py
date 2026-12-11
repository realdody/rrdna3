# survey.py: per container -> entry name, numthreads, wave size, intrinsic counts (from dxc -dumpbin)
import os, re, sys, json, subprocess, concurrent.futures, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DXC = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
D = sys.argv[1]; OUTDIR = sys.argv[2]
os.makedirs(OUTDIR, exist_ok=True)
import decode_wmma as dw
def one(f):
    h = f[:-5]
    ll = os.path.join(OUTDIR, h + ".ll")
    if not os.path.exists(ll):
        raw = subprocess.run([DXC, "-dumpbin", os.path.join(D, f)], capture_output=True).stdout
        txt = raw.decode("utf-16") if raw[:2] == b"\xff\xfe" else raw.decode("utf-8", "replace")
        open(ll, "w", encoding="utf-8", newline="\n").write(txt)
    txt = open(ll, encoding="utf-8").read()
    name = re.search(r"EntryFunctionName: (\S+)", txt)
    nt = re.search(r"NumThreads=\((\d+),(\d+),(\d+)\)", txt)
    ws = re.search(r"WaveSize[^\n]*", txt)
    c = dw.summarize(txt)
    return h, {"name": name.group(1) if name else None, "nt": nt.groups() if nt else None,
               "wave": ws.group(0) if ws else None,
               "counts": {f"{a}|ph{b}|{cc}": n for (a, b, cc), n in c.items()}, "lines": txt.count("\n")}
fs = sorted(f for f in os.listdir(D) if f.endswith(".dxil"))
res = {}
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    for h, r in ex.map(one, fs): res[h] = r
json.dump(res, open(os.path.join(OUTDIR, "..", "survey.json"), "w"), indent=1)

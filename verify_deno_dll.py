#!/usr/bin/env python3
# verify_deno_dll.py <patched.dll> [replacement dir]  - structural checks of a patched denoiser DLL:
#   1. the FP8 capability-gate patches are present (and the interface-acquire branch is kept),
#   2. the appended .mld16 section exists,
#   3. every replacement blob is referenced by exactly one rewired (size, pointer) record.
import hashlib
import os
import struct
import sys

dll = sys.argv[1]
rdir = sys.argv[2] if len(sys.argv) > 2 else "replacements"
d = open(dll, "rb").read()
print(f"{dll}: {len(d)} bytes, sha256 {hashlib.sha256(d).hexdigest()}")

# ---- capability gate
scan_old = bytes.fromhex("488b4c2430488b01ff5010488b4c2420e9aa000000")
scan_new = bytes.fromhex("eb13") + b"\x90" * 19
print("gate: property-scan not-found path bypassed:",
      d.count(scan_new) == 1 and d.count(scan_old) == 0)
# both CheckSupport branches share the same bytes after the js, so after NOPing they become
# the same 10-byte sequence; expect exactly two of them and neither original.
nop_tail = bytes.fromhex("8bd885c09090488b4c2428")
print("gate: CheckSupport failure branches removed:", d.count(nop_tail) == 2)
print("gate: original CheckSupport branches gone:",
      d.count(bytes.fromhex("8bd885c07823488b4c2428")) == 0
      and d.count(bytes.fromhex("8bd885c0780d488b4c2428")) == 0)
kept = bytes.fromhex("8bd885c07839488b4c2428")
print("gate: interface-acquire branch kept:", d.count(kept) == 1)

# ---- sections
pe = struct.unpack_from("<I", d, 0x3C)[0]
nsec = struct.unpack_from("<H", d, pe + 6)[0]
osz = struct.unpack_from("<H", d, pe + 20)[0]
opt = pe + 24
image_base = struct.unpack_from("<Q", d, opt + 24)[0]
st = opt + osz
secs = []
for k in range(nsec):
    o = st + 40 * k
    name = bytes(d[o:o + 8].rstrip(b"\0")).decode()
    vsize, va, rsize, roff = struct.unpack_from("<IIII", d, o + 8)
    secs.append((name, va, vsize, roff, rsize))
sec = next((s for s in secs if s[0] == ".mld16"), None)
print("section .mld16 present:", sec is not None)
if not sec:
    sys.exit(1)
_, va, vsize, roff, rsize = sec
section = d[roff:roff + rsize]
lo, hi = image_base + va, image_base + va + vsize

# ---- replacement index (size + content) for matching rewired records
repl = {}
n_files = 0
if os.path.isdir(rdir):
    for f in os.listdir(rdir):
        if f.endswith(".dxil"):
            blob = open(os.path.join(rdir, f), "rb").read()
            repl.setdefault(len(blob), []).append(hashlib.sha256(blob).digest())
            n_files += 1

# ---- scan for (size, pointer) records pointing into .mld16 (aligned first, then byte-wise)
def scan_records(stride):
    hits = 0
    for p in range(8, len(d) - 8, stride):
        v = struct.unpack_from("<Q", d, p)[0]
        if lo <= v < hi:
            size = struct.unpack_from("<Q", d, p - 8)[0]
            if size in repl and v - lo + size <= len(section):
                digest = hashlib.sha256(section[v - lo:v - lo + size]).digest()
                if digest in repl[size]:
                    hits += 1
    return hits

hits = scan_records(8)
if hits != n_files:
    hits = scan_records(1)
print(f"rewired replacement records: {hits} (replacement files: {n_files})")
ok = n_files > 0 and hits == n_files
print("OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)

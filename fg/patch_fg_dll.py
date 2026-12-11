#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# patch_fg_dll.py [--gate any|rdna3|none] <amd_fidelityfx_framegeneration_dx12.dll 4.0.2> <out.dll> [replacement dir]
#
# Writes a copy of AMD's FSR 4.0.2 frame-generation DLL with
#   1. the 30 FP8 wave-matrix shaders (mlfi_{4k,8k}_pass158..186) replaced by the F16 rewrites in
#      <replacement dir> (default fg/replacements, <container hash>.dxil). Containers are referenced
#      by a (u64 size, u64 pointer) pair in .rdata whose pointer has a DIR64 relocation, so a
#      larger replacement is appended to a new section (.mlfi16) and the pair is re-pointed.
#   2. the ML frame-generation availability gates opened:
#        ffxProvider_MLFrameGeneration::IsSupported -> EnableAMDExtensions (0x1801060b0):
#          a. wave-matrix property scan for a 16x16x16 FP8xFP8->F32 entry: RDNA3 has none
#             -> jump to the "found" path (the WMMA interface is still created and released)
#          b. CheckSupport(0x1f) failure branch removed
#          c. CheckSupport(0x20) (FP8 conversion, E_NOINTERFACE on RDNA3) failure branch removed
#          Enable() is still called, so the intrinsics are on wherever the driver has them.
#        ffxProvider_MLFrameGenerationSwapChain::IsSupported (0x180013430): requires AMD family
#          0x98 (GFX12 / RDNA4) -> returns true.
#      --gate any (default) additionally makes EnableAMDExtensions report success when the
#        AMD extension is missing or fails (non-AMD or pre-RDNA3 GPUs): the feature is offered
#        on every GPU that passes the remaining checks (Windows 11 21H2+, Shader Model 6.6).
#        The F16 wave-matrix shaders only produce correct frames where the AMD intrinsics
#        exist (RDNA3/RDNA4).
#      --gate rdna3 keeps "extension missing / Enable() failed" as unsupported.
#      --gate none leaves the gates alone (shader replacement only).
#
# The input file is not touched. AMD's Authenticode signature is removed (it cannot survive the
# change) and the PE checksum is recomputed.
import hashlib
import os
import struct
import sys


def die(msg):
    sys.exit(f'patch_fg_dll: {msg}')


args = sys.argv[1:]
gate = 'any'
while args[:1] and args[0].startswith('--'):
    if args[0] == '--gate' and len(args) > 1 and args[1] in ('any', 'rdna3', 'none'):
        gate, args = args[1], args[2:]
    else:
        die(f'unknown option {args[0]}')
if len(args) not in (2, 3):
    die('usage: patch_fg_dll.py [--gate any|rdna3|none] <dll> <out.dll> [replacement dir]')
src, dst = args[0], args[1]
here = os.path.dirname(os.path.abspath(__file__))
rdir = args[2] if len(args) == 3 else os.path.join(here, 'replacements')

d = bytearray(open(src, 'rb').read())
if d[:2] != b'MZ':
    die('not a PE file')
pe = struct.unpack_from('<I', d, 0x3c)[0]
if d[pe:pe + 4] != b'PE\0\0':
    die('not a PE file')
nsec = struct.unpack_from('<H', d, pe + 6)[0]
osz = struct.unpack_from('<H', d, pe + 20)[0]
opt = pe + 24
if struct.unpack_from('<H', d, opt)[0] != 0x20b:
    die('not a 64-bit DLL')
image_base = struct.unpack_from('<Q', d, opt + 24)[0]
sect_align, file_align = struct.unpack_from('<II', d, opt + 32)
size_of_headers = struct.unpack_from('<I', d, opt + 60)[0]
dirs = opt + 112
sec_table = opt + osz
sections = []
for k in range(nsec):
    o = sec_table + 40 * k
    name = bytes(d[o:o + 8]).rstrip(b'\0').decode()
    vsize, va, rsize, roff = struct.unpack_from('<IIII', d, o + 8)
    sections.append((name, va, vsize, roff, rsize))
if any(s[0] == '.mlfi16' for s in sections):
    die('this DLL is already patched (.mlfi16 present)')


def va_of_file(off):
    s = next((s for s in sections if s[3] <= off < s[3] + s[4]), None)
    if s is None:
        die(f'offset {off:#x} is not in any section')
    return image_base + s[1] + off - s[3]


# --- shader containers by header hash
containers = {}
pos = 0
while (pos := d.find(b'DXBC', pos)) >= 0:
    size = struct.unpack_from('<I', d, pos + 24)[0]
    if 32 < size <= 16_000_000 and pos + size <= len(d):
        containers.setdefault(bytes(d[pos + 4:pos + 20]).hex(), []).append((pos, size))
    pos += 4


def va_refs(va, size):
    ptr = struct.pack('<Q', va)
    refs, p = [], 0
    while (p := d.find(ptr, p)) >= 0:
        if p >= 8 and struct.unpack_from('<Q', d, p - 8)[0] == size:
            refs.append(p)
        p += 1
    return refs


repl = {}
for f in sorted(os.listdir(rdir)):
    if f.endswith('.dxil'):
        blob = open(os.path.join(rdir, f), 'rb').read()
        if blob[:4] != b'DXBC' or struct.unpack_from('<I', blob, 24)[0] != len(blob):
            die(f'{f} is not a DXIL container')
        repl[f[:-5]] = blob
if not repl:
    die(f'no replacements in {rdir}')
missing = [h for h in repl if h not in containers]
if missing:
    die('not found in this DLL (wrong version?): ' + ', '.join(sorted(missing)))
targets = []
for h, blob in repl.items():
    if len(containers[h]) != 1:
        die(f'shader {h}: {len(containers[h])} containers with this hash')
    off, size = containers[h][0]
    refs = va_refs(va_of_file(off), size)
    if len(refs) != 1:
        die(f'shader {h}: expected one (size, pointer) entry, found {len(refs)}')
    targets.append((h, off, size, refs[0]))

# --- availability gates (byte patterns verified unique in 4.0.2.4555)
GATES_RDNA3 = [
    # mov rcx,[rsp+30h]; mov rax,[rcx]; call [rax+10h]; mov rcx,[rsp+20h]; jmp fail
    #   -> jmp +0x13 (the "FP8 entry found" path)
    (bytes.fromhex('488b4c2430488b01ff5010488b4c2420e9aa000000'), 0, b'\xeb\x13' + b'\x90' * 19,
     'wave-matrix FP8 property scan bypassed'),
    # mov ebx,eax; test eax,eax; js fail; ...   (js NOPed, test kept)
    (bytes.fromhex('8bd885c07823488b4c2428'), 4, b'\x90\x90', 'CheckSupport(0x1f) failure branch removed'),
    (bytes.fromhex('8bd885c0780d488b4c2428'), 4, b'\x90\x90', 'CheckSupport(0x20) (FP8 conversion) failure branch removed'),
    # ffxProvider_MLFrameGenerationSwapChain::IsSupported: family == 0x98 (RDNA4) -> mov al,1; ret
    (bytes.fromhex('4883ec4833c9488bc248894c2430488d5424200f57c0488bc80f11442420e8ad1f0f0084c07411817c243498000000'),
     0, b'\xb0\x01\xc3', 'ML swapchain RDNA4-only family check removed'),
]
GATES_ANY = [
    # call [rax+10h]; shr ebx,1fh; xor bl,1; movzx eax,bl  -> xor ebx,ebx (success even if Enable() failed)
    (bytes.fromhex('ff5010c1eb1f80f3010fb6c3'), 3, b'\x31\xdb\x90', 'EnableAMDExtensions: Enable() result ignored'),
    # mov rax,[rcx]; call [rax+10h]; xor al,al; mov rcx,[rbp+1e0h] -> mov al,1 (no AMD extension -> still supported)
    (bytes.fromhex('488b01ff501032c0488b8de001000048'), 6, b'\xb0\x01', 'EnableAMDExtensions: missing AMD extension no longer fails'),
]
gates = (GATES_RDNA3 if gate in ('rdna3', 'any') else []) + (GATES_ANY if gate == 'any' else [])
for pat, at, rep, msg in gates:
    hits = d.count(pat)
    if hits != 1:
        die(f'{msg}: pattern found {hits} times, expected 1 (another DLL version?)')
    o = d.find(pat) + at
    d[o:o + len(rep)] = rep
    print(f'gate: {msg}')

# --- shaders
appended = bytearray()
moved = []
for h, off, size, ref in sorted(targets, key=lambda t: t[1]):
    blob = repl[h]
    if len(blob) <= size:
        d[off:off + size] = blob + bytes(size - len(blob))
        struct.pack_into('<Q', d, ref - 8, len(blob))
    else:
        while len(appended) % 16:
            appended.append(0)
        moved.append((h, ref, len(appended), len(blob)))
        appended += blob

sec_off, sec_size = struct.unpack_from('<II', d, dirs + 8 * 4)
if sec_off:
    if sec_off + sec_size != len(d):
        die('the signature is not at the end of the file')
    del d[sec_off:]
    struct.pack_into('<II', d, dirs + 8 * 4, 0, 0)

if appended:
    if sec_table + 40 * (nsec + 1) > size_of_headers:
        die('no room for another section header')
    last = max(sections, key=lambda s: s[1])
    va = -(-(last[1] + last[2]) // sect_align) * sect_align
    raw_end = max(s[3] + s[4] for s in sections)
    roff = -(-max(raw_end, len(d)) // file_align) * file_align
    rsize = -(-len(appended) // file_align) * file_align
    d += bytes(roff - len(d)) + appended + bytes(rsize - len(appended))
    o = sec_table + 40 * nsec
    d[o:o + 40] = struct.pack('<8sIIIIIIHHI', b'.mlfi16', len(appended), va, rsize, roff, 0, 0, 0, 0, 0x40000040)
    struct.pack_into('<H', d, pe + 6, nsec + 1)
    struct.pack_into('<I', d, opt + 56, -(-(va + len(appended)) // sect_align) * sect_align)   # SizeOfImage
    struct.pack_into('<I', d, opt + 8, struct.unpack_from('<I', d, opt + 8)[0] + rsize)        # SizeOfInitializedData
    for h, ref, off, n in moved:
        struct.pack_into('<Q', d, ref - 8, n)
        struct.pack_into('<Q', d, ref, image_base + va + off)
print(f'shaders: {len(targets)} replaced ({len(moved)} moved to .mlfi16, {len(targets) - len(moved)} in place)')

struct.pack_into('<I', d, opt + 64, 0)
s = 0
for (w,) in struct.iter_unpack('<H', bytes(d) + (b'\0' if len(d) % 2 else b'')):
    s += w
    s = (s & 0xffff) + (s >> 16)
struct.pack_into('<I', d, opt + 64, ((s & 0xffff) + (s >> 16) & 0xffff) + len(d))
open(dst, 'wb').write(d)
print(f'wrote {dst} ({len(d)} bytes, sha256 {hashlib.sha256(d).hexdigest()[:16]}...)')

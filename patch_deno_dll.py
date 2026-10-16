#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# patch_deno_dll.py [--list] [--only <hash>...] [--ignore-fp8-check] <amd_fidelityfx_framegeneration_dx12.dll> <output.dll> [replacement dir]
#
# Writes a copy of AMD's FSR frame-generation DLL with shader containers replaced by the
# .dxil files in <replacement dir> (default ./replacements, each named after the hash in the
# header of the AMD shader it replaces). Works like ../../dll/patch_upscaler_dll.py, for the
# frame-generation DLL's own layout:
#
#   - The DLL keeps its DXIL containers in .rdata, each described by a (u64 size, u64 pointer)
#     entry in .rdata whose pointer carries a DIR64 base relocation, so a replacement may be
#     moved to a new section (.fsr4) and the entry pointed at it.
#   - A replacement that fits is written in place.
#
# --ignore-fp8-check patches the DLL's own IAmdExtD3DShaderIntrinsics check so that a failed
# CheckSupport(Float8Conversion) no longer turns into "unsupported": on RDNA3 the driver
# answers this with E_FAIL (no FP8 hardware), which otherwise stops the feature from starting.
# The WaveMatrix check and Enable() are still required to succeed.
#
# The input file is not touched. AMD's Authenticode signature does not survive the change; it
# is removed and the PE checksum is recomputed. Only DLLs whose shader containers match this
# scheme are patched.
import hashlib
import os
import struct
import sys


def die(msg):
    sys.exit(f'patch_fg_dll: {msg}')


args = sys.argv[1:]
want_list = False
only = set()
ignore_fp8 = False
while args[:1] and args[0].startswith('--'):
    if args[0] == '--list':
        want_list, args = True, args[1:]
    elif args[0] == '--ignore-fp8-check':
        ignore_fp8, args = True, args[1:]
    elif args[0] == '--only':
        if len(args) < 2 or not all(c in '0123456789abcdef' for c in args[1]) or len(args[1]) != 32:
            die('--only takes a 32-character shader hash')
        only.add(args[1]); args = args[2:]
    else:
        die(f'unknown option {args[0]}')
if len(args) not in (1, 2, 3):
    die('usage: patch_fg_dll.py [--list] [--only <hash>] [--ignore-fp8-check] <dll> <out.dll> [replacement dir]')
src = args[0]
dst = args[1] if len(args) > 1 else None
here = os.path.dirname(os.path.abspath(__file__))
rdir = args[2] if len(args) == 3 else os.path.join(here, 'replacements')

d = bytearray(open(src, 'rb').read())

# --- PE headers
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
if any(s[0] == '.mld16' for s in sections):
    die('this DLL is already patched (.mld16 present)')


def section_of_file(off):
    return next((s for s in sections if s[3] <= off < s[3] + s[4]), None)


def va_of_file(off):
    s = section_of_file(off)
    if s is None:
        die(f'offset {off:#x} is not in any section')
    return image_base + s[1] + off - s[3]


# --- every shader container in the DLL, by the hash in its header
containers = {}
pos = 0
while (pos := d.find(b'DXBC', pos)) >= 0:
    size = struct.unpack_from('<I', d, pos + 24)[0]
    h = bytes(d[pos + 4:pos + 20]).hex()
    if 32 < size <= 16_000_000 and pos + size <= len(d):
        containers.setdefault(h, []).append((pos, size))
    pos += 4
if want_list:
    repl = {}
    if os.path.isdir(rdir):
        repl = {f[:-5] for f in os.listdir(rdir) if f.endswith('.dxil')}
    print(f'{len(containers)} shader containers ({sum(len(v) for v in containers.values())} blobs)')
    for h in sorted(containers):
        mark = ' *REPL' if h in repl else ''
        for off, size in containers[h]:
            print(f'  {h} @{off:#x} {size}{mark}')
    sys.exit(0)


def va_refs(va, size):
    """Every (u64 size, u64 VA) entry in the file that points at this container."""
    ptr = struct.pack('<Q', va)
    refs = []
    p = 0
    while (p := d.find(ptr, p)) >= 0:
        if p >= 8 and struct.unpack_from('<Q', d, p - 8)[0] == size:
            refs.append(p)
        p += 1
    return refs


# --- replacements
repl = {}
if os.path.isdir(rdir):
    for f in sorted(os.listdir(rdir)):
        if f.endswith('.dxil'):
            h = f[:-5]
            if only and h not in only:
                continue
            blob = open(os.path.join(rdir, f), 'rb').read()
            if blob[:4] != b'DXBC' or struct.unpack_from('<I', blob, 24)[0] != len(blob):
                die(f'{f} is not a DXIL container')
            repl[h] = blob
missing = [h for h in repl if h not in containers]
if missing:
    die('not found in this DLL: ' + ', '.join(sorted(missing)))
targets = []
for h, blob in repl.items():
    if len(containers[h]) != 1:
        die(f'shader {h}: {len(containers[h])} containers with this hash')
    off, size = containers[h][0]
    refs = va_refs(va_of_file(off), size)
    if len(refs) != 1:
        die(f'shader {h}: expected one (size, pointer) entry, found {len(refs)}')
    targets.append((h, off, size, refs[0]))

# --- the FP8 support gate (--ignore-fp8-check)
# Same EnableAMDExtensions sequence as the frame-generation DLL, verified byte-for-byte in
# this binary (FFX SDK 2.3 denoiser):
#   1. The wave-matrix property scan over a table of 0x30-byte entries: on RDNA3 no entry
#      matches (no fp8 property), so the not-found path bails. The patch turns that path into
#      a jump straight to the "found" path.
#   2. CheckSupport(0x1F) (WaveMatrix): passes on RDNA3; NOPed so it cannot fail on another
#      driver version either.
#   3. CheckSupport(0x20) (Float8Conversion): E_NOINTERFACE on RDNA3 - removing this branch
#      is required for the ML denoiser path to arm.
# The `js +0x39` guarding the wave-matrix interface-acquire is left intact: it succeeds on
# RDNA3 and without the interface nothing downstream can run. Each patch NOPs the *js*, not
# the `test` (flags stay well-defined; details in the frame-gen notes).
FP8_CHECKS = [
    (bytes.fromhex('488b4c2430488b01ff5010488b4c2420e9aa000000'), 0, b'\xeb\x13' + b'\x90' * 19,
     'FP8 wave-matrix property check bypassed'),
    #            mov ebx,eax
    #            test eax,eax      <- left intact so flags are defined
    #            js   <failure>    <- NOPed (offset 4)
    #            mov  rcx,[rsp+0x28]
    (bytes.fromhex('8bd885c07823488b4c2428'), 4, b'\x90\x90',
     'CheckSupport(WaveMatrix) failure branch removed'),
    (bytes.fromhex('8bd885c0780d488b4c2428'), 4, b'\x90\x90',
     'CheckSupport(Float8Conversion) failure branch removed'),
]
unlock_at = None
if ignore_fp8:
    for pat, at, rep, msg in FP8_CHECKS:
        hits = d.count(pat)
        if hits != 1:
            die(f'{msg}: pattern found {hits} times, expected 1 (another DLL version?)')
        off = d.find(pat) + at
        d[off:off + len(rep)] = rep
        print(f'FP8 gate: {msg}')


# --- patch
appended = bytearray()
moved = []
for h, off, size, ref in targets:
    blob = repl[h]
    if len(blob) <= size:
        d[off:off + size] = blob + bytes(size - len(blob))
        struct.pack_into('<Q', d, ref - 8, len(blob))
        print(f'{h}: replaced in place ({size} -> {len(blob)} bytes)')
    else:
        while len(appended) % 16:
            appended.append(0)
        moved.append((h, ref, len(appended), len(blob), size))
        appended += blob

# Remove the signature (the certificate table sits at the end of the file and is not mapped).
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
    d[o:o + 40] = struct.pack('<8sIIIIIIHHI', b'.mld16', len(appended), va, rsize, roff, 0, 0, 0, 0, 0x40000040)
    struct.pack_into('<H', d, pe + 6, nsec + 1)
    struct.pack_into('<I', d, opt + 56, -(-(va + len(appended)) // sect_align) * sect_align)   # SizeOfImage
    struct.pack_into('<I', d, opt + 8, struct.unpack_from('<I', d, opt + 8)[0] + rsize)        # SizeOfInitializedData
    for h, ref, off, n, old in moved:
        struct.pack_into('<Q', d, ref - 8, n)
        struct.pack_into('<Q', d, ref, image_base + va + off)
        print(f'{h}: moved to .mld16 ({old} -> {n} bytes)')

# PE checksum
struct.pack_into('<I', d, opt + 64, 0)
s = 0
for (w,) in struct.iter_unpack('<H', bytes(d) + (b'\0' if len(d) % 2 else b'')):
    s += w
    s = (s & 0xffff) + (s >> 16)
struct.pack_into('<I', d, opt + 64, ((s & 0xffff) + (s >> 16) & 0xffff) + len(d))

out = args[1]
open(out, 'wb').write(d)
print(f'wrote {out} ({len(d)} bytes, sha256 {hashlib.sha256(d).hexdigest()[:16]}...)')

#!/usr/bin/env python3
# extract_containers.py <dll> <out dir>
# Quick look at the frame-generation DLL: every DXBC container's size, first strings inside.
import os, re, struct, sys, collections, hashlib
d = open(sys.argv[1], 'rb').read(); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
i = 0; rows = []
while (i := d.find(b'DXBC', i)) >= 0:
    size = struct.unpack_from('<I', d, i + 24)[0]
    if 32 < size < 5_000_000 and i + size <= len(d):
        blob = d[i:i + size]
        h = blob[4:20].hex()
        # chunk directory
        nchunks = struct.unpack_from('<I', blob, 28)[0]
        chunks = []
        if 32 + 4 * nchunks <= len(blob):
            for k in range(nchunks):
                co, cs = struct.unpack_from('<II', blob, 32 + 8 * k)
                if co + cs <= len(blob) and co + 4 <= len(blob):
                    chunks.append((blob[co:co + 4].decode('ascii', 'replace'), cs))
        # strings
        s = blob.decode('latin-1')
        names = re.findall(r'[ -~]{6,}', s)
        interesting = [x for x in names if re.search(r'(?i)(fsr|frame|generat|optical|flow|interpol|fp8|float8|e4m3|e5m2|model|pass|prepass|postpass|amdgcn|rdna)', x)]
        rows.append((h, i, size, chunks, interesting[:14]))
        open(os.path.join(out, h + '.dxil'), 'wb').write(blob)
    i += 4
print(f'{len(rows)} containers written to {out}')
for h, off, size, chunks, names in rows:
    print(f'{h} @{off:#x} {size} bytes chunks=' + ','.join(f'{a}:{b}' for a, b in chunks))
    for n in names[:8]:
        print('     | ' + n[:120])

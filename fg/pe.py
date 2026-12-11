import struct
def sections(d):
    pe = struct.unpack_from('<I', d, 0x3c)[0]
    n = struct.unpack_from('<H', d, pe + 6)[0]; opt = struct.unpack_from('<H', d, pe + 20)[0]
    base = struct.unpack_from('<Q', d, pe + 24 + 24)[0]
    out = []
    for i in range(n):
        o = pe + 24 + opt + 40 * i
        name = d[o:o+8].rstrip(b'\0').decode()
        vs, va, rs, ro = struct.unpack_from('<IIII', d, o + 8)
        ch = struct.unpack_from('<I', d, o + 36)[0]
        out.append((name, va, vs, ro, rs, ch))
    return base, out
def off2va(d, off):
    base, secs = sections(d)
    for n, va, vs, ro, rs, ch in secs:
        if ro <= off < ro + rs: return base + va + off - ro
def va2off(d, v):
    base, secs = sections(d)
    for n, va, vs, ro, rs, ch in secs:
        if base + va <= v < base + va + rs: return v - base - va + ro

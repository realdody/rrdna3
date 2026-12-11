import sys, zlib, struct, numpy as np
def read_ppm(p):
    b = open(p, 'rb').read(); parts = b.split(b'\n', 3)
    w, h = map(int, parts[1].split()); return np.frombuffer(parts[3], np.uint8).reshape(h, w, 3)
def write_png(p, a):
    h, w, _ = a.shape
    raw = b''.join(b'\0' + a[y].tobytes() for y in range(h))
    def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    open(p, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))
imgs = [read_ppm(p) for p in sys.argv[2:]]
crop = [i[300:556, 600:1112] for i in imgs]          # 256x512 crop
write_png(sys.argv[1], np.concatenate(crop, axis=0))

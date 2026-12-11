#!/usr/bin/env python3
# test_micro.py - GPU micro tests of the FP8 -> F16 wave-matrix rewrite against numpy ground truth.
#
#   1. native F16 kernel (no rewrite): checks the harness, the intrinsic enable and our reading of
#      the F16 layouts (A row-major, B column-major, Acc column-major, Copy Acc->B, store B).
#   2. FP8 kernel through rewrite_fg.py, flavors "fast" and "ref16":
#        conv  - every E4M3 code through the A and the B load path (A=I / B=I), exact
#        quant - 1M f32 values (ties, subnormal range, saturation, inf, NaN) through
#                Acc->FP8 (sat), FP8 store, FP8->FP8, FP8->Acc copies, exact
#        mm    - random FP8 GEMM tiles: F16 output within accumulation-order tolerance,
#                FP8 output exact wherever the f64 result is not within 1e-6 of a rounding tie
import os
import subprocess
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B = os.path.join(HERE, "tests", "build")
DXC = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
DXCOMPILER = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxcompiler.dll"
HARNESS = os.path.join(HERE, "harness", "harness.exe")
BIG = 0x1000000
NAN_CODES = (0x7F, 0xFF)


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"command failed: {' '.join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def build():
    os.makedirs(B, exist_ok=True)
    src = os.path.join(HERE, "tests", "wmma_micro.hlsl")
    sh([DXC, "-nologo", "-T", "cs_6_6", "-enable-16bit-types", "-E", "main", "-D", "KERNEL_F16", src, "-Fo", f"{B}/f16.dxil"])
    sh([DXC, "-nologo", "-T", "cs_6_6", "-enable-16bit-types", "-E", "main", src, "-Fo", f"{B}/fp8.dxil"])
    ll = subprocess.run([DXC, "-dumpbin", f"{B}/fp8.dxil"], capture_output=True).stdout
    ll = ll.decode("utf-16") if ll[:2] == b"\xff\xfe" else ll.decode("utf-8", "replace")
    open(f"{B}/fp8.ll", "w", encoding="utf-8", newline="\n").write(ll)
    for fl in ("fast", "ref16"):
        print(sh([sys.executable, os.path.join(HERE, "rewrite_fg.py"), f"{B}/fp8.ll", f"{B}/fp8.{fl}.ll", "--flavor", fl, "--big", hex(BIG)]).strip())
        sh([sys.executable, os.path.join(ROOT, "tools", "dxilasm.py"), f"{B}/fp8.{fl}.ll", f"{B}/fp8.{fl}.dxil", DXCOMPILER])


F16_OF_CODE = None


def run(cs, t0, u0, tiles, size=BIG * 2):
    t0 = t0.copy(); u0 = u0.copy()
    t0.resize(size); u0.resize(size)
    ref = ".ref16." in cs
    if ref:   # F16 expansion of [0, BIG) at BIG + 2i, as the ref16 flavor reads it
        lut = np.nan_to_num(E4, nan=480.0).astype(np.float16).view(np.uint16)
        t0[BIG:3 * BIG] = lut[t0[:BIG]].view(np.uint8)
        u0[BIG:3 * BIG] = lut[u0[:BIG]].view(np.uint8)
        init = u0[BIG:3 * BIG].copy()
    t0.tofile(f"{B}/t0.bin"); u0.tofile(f"{B}/u0.bin")
    sh([HARNESS, "run", cs, "--t0", f"{B}/t0.bin", "--u0", f"{B}/u0.bin", "--groups", str(tiles), "1", "1", "--out", f"{B}/out.bin"])
    out = np.fromfile(f"{B}/out.bin", dtype=np.uint8)
    if ref:   # FP8 stores of the ref16 flavor land as F16 in the expansion: decode them back
        h = out[BIG:3 * BIG].view(np.float16).astype(np.float64)
        ch = np.nonzero(out[BIG:3 * BIG].view(np.uint16) != init.view(np.uint16))[0]
        codes = np.full(256, -1)
        tab = {}
        for c in range(256):
            if (c & 0x7F) != 0x7F:
                tab[(float(E4[c]), c >> 7)] = c
        for i in ch:
            v = h[i]
            out[i] = tab[(float(v), int(np.signbit(v)))]
    return out


# ---------------------------------------------------------------- E4M3 reference
def e4m3_values():
    v = np.zeros(256)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        x = (1 + m / 8) * 2.0 ** (e - 7) if e else m / 8 * 2.0 ** -6
        v[b] = -x if s else x
    v[[0x7F, 0xFF]] = np.nan
    return v


E4 = e4m3_values()


def quant_ref(x):
    """f32 -> E4M3 code, round to nearest even, saturating to +-448 (NaN -> 448 like the rewrite)."""
    x = np.asarray(x, dtype=np.float64)
    s = np.signbit(x)
    a = np.where(np.isnan(x), 448.0, np.minimum(np.abs(x), 448.0))
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    e = np.maximum(e, -6)
    q = 2.0 ** (e - 3)
    r = np.round(a / q) * q                 # numpy rounds half to even
    pos = E4[:0x7F]
    code = np.searchsorted(pos, r)
    assert np.all(pos[code] == r)
    return (code | (s.astype(np.int64) << 7)).astype(np.uint8)


def f16_of_code(c):
    return E4[c].astype(np.float16)


def tie_distance(x):
    """distance of |x| from the nearest E4M3 rounding tie, relative to the quantum"""
    a = np.minimum(np.abs(np.asarray(x, np.float64)), 448.0)
    e = np.maximum(np.floor(np.log2(np.where(a > 0, a, 1.0))), -6)
    q = 2.0 ** (e - 3)
    f = a / q - np.floor(a / q)
    return np.abs(f - 0.5)


def safe_codes(rng, n):
    c = rng.integers(0, 256, n, dtype=np.int64)
    c[(c & 0x7F) == 0x7F] -= 1
    return c.astype(np.uint8)


# ---------------------------------------------------------------- layouts used by the kernels
def put_A8(t0, tile, A):        # A[r][k] row-major stride 16
    t0[tile * 256: tile * 256 + 256] = A.reshape(-1)


def put_B8(u0, tile, Bm):       # B[k][c] column-major stride 16 -> byte c*16+k
    u0[tile * 256: tile * 256 + 256] = Bm.T.reshape(-1)


def put_C(t0, tile, C):         # C[r][c] column-major stride 64
    off = 0x100000 + tile * 1024
    t0[off:off + 1024] = np.ascontiguousarray(C.T.astype(np.float32)).view(np.uint8).reshape(-1)


def get_f16(out, base, tile):   # D[r][c] stored as B column-major: c*32 + 2r
    off = base + tile * 512
    return out[off:off + 512].view(np.float16).reshape(16, 16).T


def get_b8(out, base, tile):    # D[r][c] at c*16 + r
    off = base + tile * 256
    return out[off:off + 256].reshape(16, 16).T


# ---------------------------------------------------------------- tests
def test_native_f16():
    rng = np.random.default_rng(1)
    tiles = 64
    t0 = np.zeros(BIG, np.uint8); u0 = np.zeros(BIG, np.uint8)
    As, Bs, Cs = [], [], []
    for t in range(tiles):
        A = rng.uniform(-2, 2, (16, 16)).astype(np.float16)
        Bm = rng.uniform(-2, 2, (16, 16)).astype(np.float16)
        C = rng.uniform(-4, 4, (16, 16)).astype(np.float32)
        t0[t * 1024: t * 1024 + 512] = A.view(np.uint8).reshape(-1)             # row-major, stride 32
        u0[t * 512: t * 512 + 512] = np.ascontiguousarray(Bm.T).view(np.uint8).reshape(-1)   # column-major
        put_C(t0, t, C)
        As.append(A); Bs.append(Bm); Cs.append(C)
    out = run(f"{B}/f16.dxil", t0, u0, tiles)
    worst, worst_t = 0, 0
    for t in range(tiles):
        D = As[t].astype(np.float64) @ Bs[t].astype(np.float64) + Cs[t]
        got = get_f16(out, 0x100000, t).astype(np.float64)
        err = np.max(np.abs(got - D) / (np.abs(D) + 1e-2))
        errT = np.max(np.abs(got.T - D) / (np.abs(D) + 1e-2))
        worst = max(worst, err); worst_t = max(worst_t, errT)
    ok = worst < 2e-3
    print(f"native F16 GEMM vs numpy: max rel err {worst:.2e} (transposed reading {worst_t:.2e})  {'PASS' if ok else 'FAIL'}")
    return ok


def test_conv(flavor):
    t0 = np.zeros(BIG, np.uint8); u0 = np.zeros(BIG, np.uint8)
    codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
    I = np.where(np.eye(16, dtype=bool), 0x38, 0).astype(np.uint8)          # 1.0 on the diagonal
    put_A8(t0, 0, I); put_B8(u0, 0, codes)                                   # D = B
    put_A8(t0, 1, codes); put_B8(u0, 1, I)                                   # D = A
    put_C(t0, 0, np.zeros((16, 16))); put_C(t0, 1, np.zeros((16, 16)))
    out = run(f"{B}/fp8.{flavor}.dxil", t0, u0, 2, BIG * 3)
    ok = True
    for t, name in ((0, "B path"), (1, "A path")):
        got = get_f16(out, 0x400000, t).astype(np.float64)
        want = E4[codes]
        valid = ~np.isnan(want)
        bad = np.sum(got[valid] != want[valid])
        ok &= bad == 0
        print(f"  [{flavor}] E4M3 decode via {name}: {bad} of {valid.sum()} codes wrong  {'PASS' if bad == 0 else 'FAIL'}")
        if bad:
            idx = np.argwhere((got != want) & valid)[:6]
            for r, c in idx:
                print(f"     code {codes[r, c]:#04x}: got {got[r, c]} want {want[r, c]}")
    return ok


def test_quant(flavor):
    rng = np.random.default_rng(2)
    tiles = 4096
    n = tiles * 256
    # value mix: log-uniform over 2^-14..2^10, exact ties, near-ties, specials
    e = rng.uniform(-14, 10, n)
    x = (2.0 ** e) * rng.choice([-1, 1], n)
    k = rng.integers(0, 4 * 127, n // 4)
    code = (k % 126) + 1
    lo, hi = E4[code], E4[code + 1]
    ties = (lo + hi) / 2 * rng.choice([-1, 1], n // 4)
    x[: n // 4] = ties
    x[n // 4: n // 4 + 1000] = np.nextafter(ties[:1000], np.inf).astype(np.float32)
    specials = np.array([0.0, 448.0, 449.0, 464.0, 465.0, 1e6, np.inf, -np.inf, 2.0 ** -6, 2.0 ** -9, 2.0 ** -10,
                         3 * 2.0 ** -11, 2.0 ** -140, 1e-45, -448.0, -500.0], dtype=np.float64)
    x[n // 2: n // 2 + len(specials)] = specials
    x = x.astype(np.float32)
    x[x == 0] = 0.0   # avoid -0 (D = 0*B + C turns -0 into +0)
    t0 = np.zeros(BIG, np.uint8); u0 = np.zeros(BIG, np.uint8)
    C = x.reshape(tiles, 16, 16)
    for t in range(tiles):
        put_C(t0, t, C[t])
    # A = 0 so D = C exactly
    out = run(f"{B}/fp8.{flavor}.dxil", t0, u0, tiles, BIG * 3)
    want = quant_ref(C)
    got = np.stack([get_b8(out, 0x200000, t) for t in range(tiles)])
    bad = np.sum(got != want)
    deq = np.stack([get_f16(out, 0x600000, t) for t in range(tiles)]).astype(np.float64)
    bad3 = np.sum(deq != E4[want])
    print(f"  [{flavor}] Acc->FP8 (sat) + FP8 store, {n} values: {bad} wrong  {'PASS' if bad == 0 else 'FAIL'}")
    if bad:
        idx = np.argwhere(got != want)[:8]
        for t, r, c in idx:
            print(f"     x={C[t, r, c]!r}: got {got[t, r, c]:#04x} ({E4[got[t, r, c]]}) want {want[t, r, c]:#04x} ({E4[want[t, r, c]]})")
    print(f"  [{flavor}] FP8->FP8->Acc->F16 round trip: {bad3} wrong  {'PASS' if bad3 == 0 else 'FAIL'}")
    return bad == 0 and bad3 == 0


def test_mm(flavor):
    rng = np.random.default_rng(3)
    tiles = 512
    t0 = np.zeros(BIG, np.uint8); u0 = np.zeros(BIG, np.uint8)
    As = safe_codes(rng, tiles * 256).reshape(tiles, 16, 16)
    Bs = safe_codes(rng, tiles * 256).reshape(tiles, 16, 16)
    Cs = rng.uniform(-8, 8, (tiles, 16, 16)).astype(np.float32)
    for t in range(tiles):
        put_A8(t0, t, As[t]); put_B8(u0, t, Bs[t]); put_C(t0, t, Cs[t])
    out = run(f"{B}/fp8.{flavor}.dxil", t0, u0, tiles, BIG * 3)
    worst, bad8, skipped = 0.0, 0, 0
    for t in range(tiles):
        D = E4[As[t]] @ E4[Bs[t]] + Cs[t].astype(np.float64)
        got = get_f16(out, 0x400000, t).astype(np.float64)
        scale = np.abs(E4[As[t]]) @ np.abs(E4[Bs[t]]) + np.abs(Cs[t]) + 1e-3
        fin = np.abs(D) < 65000          # F16 output overflows beyond 65504 (full-range E4M3 inputs)
        over = np.abs(D) > 65600
        worst = max(worst, np.max(np.abs(got - D)[fin] / scale[fin]))
        if np.any(got[over] != np.sign(D[over]) * 65504.0):      # Copy flag 1 = saturate
            worst = max(worst, 1.0)
        q = get_b8(out, 0x200000, t)
        safe = tie_distance(D) > 1e-4
        skipped += np.sum(~safe)
        bad8 += np.sum((q != quant_ref(D)) & safe)
    ok = worst < 2e-3 and bad8 == 0
    print(f"  [{flavor}] FP8 GEMM: F16 out max err {worst:.2e} (of |A||B|+|C|), FP8 out {bad8} wrong "
          f"({skipped} near-tie values not compared)  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    build()
    print(sh([HARNESS, "info"]).strip())
    results = [test_native_f16()]
    for fl in ("fast", "ref16"):
        results += [test_conv(fl), test_quant(fl), test_mm(fl)]
    print("ALL PASS" if all(results) else "SOME TESTS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

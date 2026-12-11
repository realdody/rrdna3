#!/usr/bin/env python3
# rewrite_fg.py <in.ll> <out.ll> [--flavor fast|ref16] [--big N]
#
# Rewrites an FSR 4.0.2 ML frame-generation shader (IR text from "dxc -dumpbin") that uses
# AMD's FP8 wave-matrix intrinsics into one that uses only F16 wave-matrix intrinsics, which
# RDNA3 implements in hardware (v_wmma_f32_16x16x16_f16).
#
# FP8 vocabulary found in the 30 mlfi FP8 shaders (passes 158..186, 4k and 8k):
#   UavLoad  FP8 A row-major   (props 0x0a)  weights from t0
#   UavLoad  FP8 B column-major(props 0x9a)  activations from u0
#   UavStore FP8 B column-major(props 0x9a)  activations to u0
#   MulAcc   F32 += FP8 x FP8  (op 0x07)
#   Copy     F32 Acc -> FP8 B, saturating   (src 0x26, dst 0x1a, flag 1)
#   Copy     FP8 B  -> FP8 B                (src 0x1a, dst 0x1a)
#   Copy     FP8 B  -> F32 Acc              (src 0x1a, dst 0x26)
#
# An "FP8 container" is kept as an F16 container whose values are exactly E4M3-representable,
# so every FP8 operation maps onto an F16 one:
#
# flavor "fast" (what ships):
#   FP8 A/B load  -> the driver's native 8-bit integer matrix load (U8, same memory layout as FP8;
#                    registers 0..3 of lane l = the 16 bytes of row/column l&15), then E4M3 -> F16
#                    with shifts/masks plus one f16 multiply by 2^8 (exact, also for E4M3
#                    subnormals), packed into the 8 F16 container registers.
#   Acc -> FP8 B  -> the 8 f32 accumulator registers are rounded onto the E4M3 grid in f32
#                    (|x| clamped to 448, quantum from the exponent, round_ne), then the native
#                    F32 Acc -> F16 B copy (exact, values are on the grid).
#   FP8 B store   -> exact integer F16 -> E4M3 encoding of the 16 halves, native U8 matrix store.
#   MulAcc/Copies -> retargeted to F16.
#   No LDS, no barriers, no lookup tables, no extra control flow.
#
# flavor "fast-raw": like "fast" but with plain 128-bit raw buffer loads/stores instead of the U8
#   matrix intrinsics (slower: the driver schedules its own matrix loads better).
#
# flavor "ref16" (test harness reference only):
#   FP8 loads/stores become the driver's own native F16 loads/stores at BIG + 2*address with
#   doubled strides; the harness fills that region with an F16 expansion of the FP8 bytes and
#   decodes the stored F16 values back. Acc -> FP8 quantization uses an independent integer
#   round-to-nearest-even implementation. "fast" must match "ref16" bit for bit.
import re
import sys

MAGIC = 0x50000000
OP_MULACC, OP_UAVLOAD, OP_UAVSTORE, OP_COPY = 0x28, 0x29, 0x2A, 0x32
FP8_A, FP8_B = 0x0A, 0x9A            # UavLoad/UavStore props: fmt FP8, type A lay 0 / type B lay 1
F16_A, F16_B = 0x04, 0x94
U8_A, U8_B = 0x03, 0x93              # 8-bit integer matrices: same memory layout as FP8, native on RDNA3
ACC_F32 = 0x26                       # props of an F32 accumulator (type Acc, lay 0)
FP8_B_REG, F16_B_REG = 0x1A, 0x14    # register-container props (B, lay 0)
WMMA_FP8, WMMA_F16 = 0x07, 0x05
SLOTS = [0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13]   # ph2 result slot -> register 0..7
PAIRS = [0x00, 0x01, 0x10, 0x11]                            # ph0/ph1 operand pair slot -> regs (2j, 2j+1)

ATOM = re.compile(r"^\s*(%[\w.]+) = call i32 @dx\.op\.atomicCompareExchange\.i32\(i32 79, %dx\.types\.Handle (%[\w.]+), "
                  r"i32 (\d+), i32 undef, i32 undef, i32 ([^,]+), i32 ([^)]+)\)")
DEF = re.compile(r"^\s*(%[\w.]+) = ")
RAWLOAD = re.compile(r"^\s*(%[\w.]+) = call %dx\.types\.ResRet\.i32 @dx\.op\.rawBufferLoad\.i32\(i32 139, "
                     r"%dx\.types\.Handle (%[\w.]+), i32 (%[\w.]+), i32 undef, i8 1, i32 4\)")
EXTRACT0 = re.compile(r"^\s*(%[\w.]+) = extractvalue %dx\.types\.ResRet\.i32 (%[\w.]+), 0\s*$")
LABEL = re.compile(r"^; <label>:(\d+)")


def magic(op, ph, imm=0):
    return MAGIC | (ph & 3) << 24 | (imm & 0xFFFF) << 8 | op


def dec(v):
    return v & 0xFF, (v >> 24) & 3, (v >> 8) & 0xFFFF


class Fail(Exception):
    pass


class Emitter:
    def __init__(self):
        self.n = 0
        self.lines = []

    def tmp(self):
        self.n += 1
        return f"%fq{self.n}"

    def op(self, text):
        d = self.tmp()
        self.lines.append(f"  {d} = {text}")
        return d

    def raw(self, text):
        self.lines.append("  " + text)

    def take(self):
        out, self.lines = self.lines, []
        return out


class Rewriter:
    def __init__(self, text, flavor="fast", big=0x4000000):
        self.flavor = flavor
        self.big = big
        self.lines = text.replace("\r\n", "\n").split("\n")
        self.em = Emitter()
        self.counts = {}
        self.need = set()           # extra declarations
        self.uses_half = False
        nt = re.search(r"NumThreads=\((\d+),(\d+),(\d+)\)", text)
        if not nt or nt.groups() != ("32", "1", "1"):
            raise Fail(f"unexpected NumThreads {nt.groups() if nt else None}; lane math assumes (32,1,1) wave32")

    def bump(self, k):
        self.counts[k] = self.counts.get(k, 0) + 1

    # ------------------------------------------------------------------ helpers
    def defs(self):
        d = {}
        for i, l in enumerate(self.lines):
            m = DEF.match(l)
            if m:
                d[m.group(1)] = i
        return d

    def index_uses(self):
        self.use_idx = {}
        for i, l in enumerate(self.lines):
            code = l.split(";")[0] if not l.startswith(";") else ""
            m = DEF.match(code)
            for n in re.findall(r"%[\w.]+", code[m.end():] if m else code):
                self.use_idx.setdefault(n, set()).add(i)

    def users(self, name):
        return sorted(self.use_idx.get(name, ()))

    def atom(self, i):
        m = ATOM.match(self.lines[i])
        if not m:
            return None
        v = int(m.group(3))
        if not MAGIC <= v < MAGIC + 0x10000000:
            return None
        op, ph, imm = dec(v)
        return {"res": m.group(1), "v": v, "op": op, "ph": ph, "imm": imm, "a": m.group(4).strip(), "b": m.group(5).strip(), "i": i}

    def next_atoms(self, i, n, step=1):
        """The next n intrinsic calls after (step=1) / before (step=-1) line i, skipping only
        annotateHandle lines; stops at anything else."""
        out = []
        j = i + step
        while 0 <= j < len(self.lines) and len(out) < n:
            l = self.lines[j]
            if "@dx.op.annotateHandle(" in l:
                j += step
                continue
            a = self.atom(j)
            if not a:
                break
            out.append(a)
            j += step
        return out

    def same_block(self, lo, hi):
        for k in range(lo, hi + 1):
            l = self.lines[k]
            if LABEL.match(l) or re.match(r"^\s*(br|ret|switch) ", l):
                if k != hi:
                    raise Fail(f"site spans a basic block boundary at line {k}")

    # ------------------------------------------------------------------ fp8 -> f16 (fast)
    def cvt_pair(self, x):
        """x holds two E4M3 bytes in bits 0..7 and 16..23 -> packed F16 pair (exact).
        y = x + (x & 0x00800080) moves each sign bit from 7 to 8 (no carry across halves);
        y << 7 is then sign | exp | mant in F16 position, i.e. the F16 bits of value / 256."""
        em = self.em
        s = em.op(f"and i32 {x}, 8388736")               # 0x00800080 sign bits
        y = em.op(f"add i32 {x}, {s}")
        h = em.op(f"shl i32 {y}, 7")
        lo16 = em.op(f"trunc i32 {h} to i16")
        hi = em.op(f"lshr i32 {h}, 16")
        hi16 = em.op(f"trunc i32 {hi} to i16")
        out = []
        for v in (lo16, hi16):
            f = em.op(f"bitcast i16 {v} to half")
            g = em.op(f"fmul half {f}, 0xH5C00")          # * 256 (exact, also for f16 subnormal inputs)
            b = em.op(f"bitcast half {g} to i16")
            out.append(em.op(f"zext i16 {b} to i32"))
        hs = em.op(f"shl i32 {out[1]}, 16")
        self.uses_half = True
        return em.op(f"or i32 {out[0]}, {hs}")

    def cvt_word(self, w):
        """4 E4M3 bytes -> (F16 pair of bytes 0,1, F16 pair of bytes 2,3)."""
        em = self.em
        a = em.op(f"and i32 {w}, 255")                   # byte0 -> bits 0..7
        b = em.op(f"shl i32 {w}, 8")
        b = em.op(f"and i32 {b}, 16711680")              # byte1 -> bits 16..23
        lo = em.op(f"or i32 {a}, {b}")
        c = em.op(f"lshr i32 {w}, 16")
        c = em.op(f"and i32 {c}, 255")                   # byte2 -> bits 0..7
        d = em.op(f"lshr i32 {w}, 8")
        d = em.op(f"and i32 {d}, 16711680")              # byte3 -> bits 16..23
        hi = em.op(f"or i32 {c}, {d}")
        return self.cvt_pair(lo), self.cvt_pair(hi)

    def lane16(self):
        self.need.add("threadIdInGroup")
        l = self.em.op("call i32 @dx.op.threadIdInGroup.i32(i32 95, i32 0)")
        return self.em.op(f"and i32 {l}, 15")

    # ------------------------------------------------------------------ f16 -> e4m3 byte (exact on grid)
    def half_to_byte(self, h):
        em = self.em
        mag = em.op(f"and i32 {h}, 32767")
        e = em.op(f"lshr i32 {mag}, 10")
        nrm = em.op(f"sub i32 {mag}, 8192")
        nrm = em.op(f"lshr i32 {nrm}, 7")
        mm = em.op(f"and i32 {mag}, 1023")
        mm = em.op(f"or i32 {mm}, 1024")
        sh = em.op(f"sub i32 16, {e}")
        sh = em.op(f"and i32 {sh}, 31")               # only used when e <= 8 (shift 8..16)
        sub = em.op(f"lshr i32 {mm}, {sh}")
        isn = em.op(f"icmp ugt i32 {e}, 8")
        mg = em.op(f"select i1 {isn}, i32 {nrm}, i32 {sub}")
        sg = em.op(f"lshr i32 {h}, 8")
        sg = em.op(f"and i32 {sg}, 128")
        return em.op(f"or i32 {mg}, {sg}")

    # ------------------------------------------------------------------ f32 -> e4m3 grid (f32 bits)
    def quant_fast(self, v):
        em = self.em
        self.need |= {"unary.f32", "binary.f32", "binary.i32"}
        a = em.op(f"bitcast i32 {v} to float")
        b = em.op(f"call float @dx.op.unary.f32(i32 6, float {a})")                     # FAbs
        c = em.op(f"call float @dx.op.binary.f32(i32 36, float {b}, float 4.480000e+02)")  # FMin (NaN/inf -> 448)
        cb = em.op(f"bitcast float {c} to i32")
        ex = em.op(f"and i32 {cb}, 2139095040")                                          # exponent field
        ex = em.op(f"call i32 @dx.op.binary.i32(i32 39, i32 {ex}, i32 1015021568)")       # UMax(e, 2^-6)
        qb = em.op(f"sub i32 {ex}, 25165824")                                            # quantum 2^(e-3)
        ib = em.op(f"sub i32 2130706432, {qb}")                                          # 1 / quantum
        q = em.op(f"bitcast i32 {qb} to float")
        iq = em.op(f"bitcast i32 {ib} to float")
        t = em.op(f"fmul float {c}, {iq}")
        r = em.op(f"call float @dx.op.unary.f32(i32 26, float {t})")                     # Round_ne
        y = em.op(f"fmul float {r}, {q}")
        yb = em.op(f"bitcast float {y} to i32")
        s = em.op(f"and i32 {v}, -2147483648")
        return em.op(f"or i32 {yb}, {s}")

    def quant_ref(self, v):
        """Independent integer implementation (round to nearest even, saturate to 448)."""
        em = self.em
        s = em.op(f"and i32 {v}, -2147483648")
        a = em.op(f"and i32 {v}, 2147483647")
        big = em.op(f"icmp ugt i32 {a}, 1138753536")                                     # > 448.0 (incl. inf/NaN)
        a = em.op(f"select i1 {big}, i32 1138753536, i32 {a}")
        e = em.op(f"lshr i32 {a}, 23")
        # normal e4m3 range (e >= 121): round the 23-bit mantissa to 3 bits
        lsb = em.op(f"lshr i32 {a}, 20")
        lsb = em.op(f"and i32 {lsb}, 1")
        n = em.op(f"add i32 {a}, 524287")
        n = em.op(f"add i32 {n}, {lsb}")
        n = em.op(f"and i32 {n}, -1048576")
        # subnormal range: k = rne(mant24 >> (141 - e)), value = k * 2^-9
        m = em.op(f"and i32 {a}, 8388607")
        hid = em.op(f"icmp ne i32 {e}, 0")
        hb = em.op(f"select i1 {hid}, i32 8388608, i32 0")
        m = em.op(f"or i32 {m}, {hb}")
        sh = em.op(f"sub i32 141, {e}")
        far = em.op(f"icmp ugt i32 {sh}, 25")
        sh = em.op(f"select i1 {far}, i32 25, i32 {sh}")
        k0 = em.op(f"lshr i32 {m}, {sh}")
        one = em.op(f"shl i32 1, {sh}")
        msk = em.op(f"sub i32 {one}, 1")
        rem = em.op(f"and i32 {m}, {msk}")
        half = em.op(f"lshr i32 {one}, 1")
        gt = em.op(f"icmp ugt i32 {rem}, {half}")
        eq = em.op(f"icmp eq i32 {rem}, {half}")
        odd = em.op(f"and i32 {k0}, 1")
        oddb = em.op(f"icmp ne i32 {odd}, 0")
        tie = em.op(f"and i1 {eq}, {oddb}")
        up = em.op(f"or i1 {gt}, {tie}")
        inc = em.op(f"zext i1 {up} to i32")
        k = em.op(f"add i32 {k0}, {inc}")
        kf = em.op(f"uitofp i32 {k} to float")
        sf = em.op(f"fmul float {kf}, 0x3F60000000000000")                                # * 2^-9 (exact)
        sb = em.op(f"bitcast float {sf} to i32")
        isn = em.op(f"icmp ugt i32 {e}, 120")
        r = em.op(f"select i1 {isn}, i32 {n}, i32 {sb}")
        return em.op(f"or i32 {r}, {s}")

    # ------------------------------------------------------------------ sites
    def load_site(self, ph1):
        d = self._defs
        ext = d.get(ph1["a"])
        m_ext = EXTRACT0.match(self.lines[ext]) if ext is not None else None
        if not m_ext:
            raise Fail(f"line {ph1['i']}: FP8 load without extractvalue feed")
        ld = d.get(m_ext.group(2))
        m_ld = RAWLOAD.match(self.lines[ld]) if ld is not None else None
        if not m_ld:
            raise Fail(f"line {ph1['i']}: FP8 load without rawBufferLoad")
        p0 = d.get(m_ld.group(3))
        a0 = self.atom(p0) if p0 is not None else None
        if not a0 or a0["v"] != magic(OP_UAVLOAD, 0):
            raise Fail(f"line {ph1['i']}: FP8 load without phase-0 address op")
        ph2 = self.next_atoms(ph1["i"], 8)
        if [(a["op"], a["ph"], a["imm"]) for a in ph2] != [(OP_UAVLOAD, 2, s) for s in SLOTS]:
            raise Fail(f"line {ph1['i']}: FP8 load result sequence not recognised")
        for name, allowed in ((a0["res"], {ld}), (m_ld.group(1), {ext}), (m_ext.group(1), {ph1["i"]})):
            if set(self.users(name)) != allowed:
                raise Fail(f"line {ph1['i']}: {name} has unexpected users")
        self.same_block(p0, ph2[-1]["i"])
        return {"p0": a0, "ld": ld, "ext": ext, "handle": m_ld.group(2), "ph1": ph1, "ph2": ph2,
                "off": a0["a"], "stride": a0["b"]}

    def store_site(self, ph2):
        d = self._defs
        ext = d.get(ph2["a"])
        m_ext = EXTRACT0.match(self.lines[ext]) if ext is not None else None
        ld = d.get(m_ext.group(2)) if m_ext else None
        m_ld = RAWLOAD.match(self.lines[ld]) if ld is not None else None
        p0 = d.get(m_ld.group(3)) if m_ld else None
        a0 = self.atom(p0) if p0 is not None else None
        if not a0 or a0["v"] != magic(OP_UAVSTORE, 0):
            raise Fail(f"line {ph2['i']}: FP8 store without phase-0 address op")
        ph1 = self.next_atoms(ph2["i"], 4, step=-1)[::-1]
        if [(a["op"], a["ph"], a["imm"]) for a in ph1] != [(OP_UAVSTORE, 1, s) for s in PAIRS]:
            raise Fail(f"line {ph2['i']}: FP8 store operand sequence not recognised")
        for name, allowed in ((a0["res"], {ld}), (m_ld.group(1), {ext}), (m_ext.group(1), {ph2["i"]})):
            if set(self.users(name)) != allowed:
                raise Fail(f"line {ph2['i']}: {name} has unexpected users")
        if self.users(ph2["res"]):
            raise Fail(f"line {ph2['i']}: FP8 store result is used")
        for a in ph1:
            if self.users(a["res"]):
                raise Fail(f"line {ph2['i']}: FP8 store operand op result is used")
        self.same_block(p0, ph2["i"])
        regs = []
        for a in ph1:
            regs += [a["a"], a["b"]]
        return {"p0": a0, "ld": ld, "ext": ext, "handle": m_ld.group(2), "ph1": ph1, "ph2": ph2,
                "off": a0["a"], "stride": a0["b"], "regs": regs}

    # ------------------------------------------------------------------ run
    def run(self):
        L = self.lines
        self.index_uses()
        self._defs = self.defs()
        delete = set()
        replace = {}           # line index -> list of lines (replaces that line)
        insert_before = {}     # line index -> list of lines

        for i in range(len(L)):
            a = self.atom(i)
            if not a:
                continue
            op, ph, imm = a["op"], a["ph"], a["imm"]

            if op == OP_UAVLOAD and ph == 1 and imm in (FP8_A, FP8_B):
                s = self.load_site(a)
                if self.flavor == "fast":
                    # native U8 matrix load: registers 0..3 of lane l = the 16 bytes of row/column l&15
                    L[i] = L[i].replace(f"i32 {a['v']},", f"i32 {magic(OP_UAVLOAD, 1, U8_A if imm == FP8_A else U8_B)},")
                    em = self.em
                    raw = []
                    for p2 in s["ph2"]:
                        nm = em.tmp()
                        L[p2["i"]] = L[p2["i"]].replace(f"{p2['res']} = call", f"{nm} = call", 1)
                        raw.append(nm)
                    regs = []
                    for k in range(4):
                        regs += list(self.cvt_word(raw[k]))
                    for k, p2 in enumerate(s["ph2"]):
                        em.raw(f"{p2['res']} = or i32 {regs[k]}, 0")
                    insert_before.setdefault(s["ph2"][-1]["i"] + 1, []).extend(em.take())
                elif self.flavor == "fast-raw":
                    if not s["stride"].isdigit() or int(s["stride"]) % 4:
                        raise Fail(f"line {i}: non-constant / unaligned stride {s['stride']}")
                    em = self.em
                    li = self.lane16()
                    o = em.op(f"mul i32 {li}, {s['stride']}")
                    ad = em.op(f"add i32 {s['off']}, {o}")
                    r = em.op(f"call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle {s['handle']}, i32 {ad}, i32 undef, i8 15, i32 4)")
                    regs = []
                    for k in range(4):
                        w = em.op(f"extractvalue %dx.types.ResRet.i32 {r}, {k}")
                        regs += list(self.cvt_word(w))
                    for k, p2 in enumerate(s["ph2"]):
                        em.raw(f"{p2['res']} = or i32 {regs[k]}, 0")
                    replace[i] = em.take()
                    for p2 in s["ph2"]:
                        delete.add(p2["i"])
                    delete |= {s["p0"]["i"], s["ld"], s["ext"]}
                else:
                    if not s["stride"].isdigit():
                        raise Fail(f"line {i}: non-constant stride")
                    em = self.em
                    x = em.op(f"shl i32 {s['off']}, 1")
                    x = em.op(f"add i32 {x}, {self.big}")
                    insert_before.setdefault(s["p0"]["i"], []).extend(em.take())
                    L[s["p0"]["i"]] = L[s["p0"]["i"]].replace(f"i32 {s['off']}, i32 {s['stride']})", f"i32 {x}, i32 {2 * int(s['stride'])})")
                    L[i] = L[i].replace(f"i32 {a['v']},", f"i32 {magic(OP_UAVLOAD, 1, F16_A if imm == FP8_A else F16_B)},")
                self.bump("load_A" if imm == FP8_A else "load_B")

            elif op == OP_UAVSTORE and ph == 2 and imm == FP8_B:
                s = self.store_site(a)
                em = self.em
                if self.flavor == "fast":
                    # native U8 matrix store: registers 0..3 = 16 E4M3 bytes of column l&15, 4..7 unused
                    words = []
                    for k in range(4):
                        bs = []
                        for reg in (s["regs"][2 * k], s["regs"][2 * k + 1]):
                            lo = em.op(f"and i32 {reg}, 65535")
                            hi = em.op(f"lshr i32 {reg}, 16")
                            bs += [self.half_to_byte(lo), self.half_to_byte(hi)]
                        w = bs[0]
                        for q in range(1, 4):
                            t = em.op(f"shl i32 {bs[q]}, {8 * q}")
                            w = em.op(f"or i32 {w}, {t}")
                        words.append(w)
                    insert_before.setdefault(s["ph1"][0]["i"], []).extend(em.take())
                    for j, p in enumerate(s["ph1"]):
                        code = L[p["i"]].split(";")[0].rstrip()
                        tail = f"i32 {p['a']}, i32 {p['b']})"
                        if not code.endswith(tail):
                            raise Fail(f"line {p['i']}: unexpected store operand line")
                        new = (words[2 * j], words[2 * j + 1]) if j < 2 else ("0", "0")
                        L[p["i"]] = code[:-len(tail)] + f"i32 {new[0]}, i32 {new[1]})"
                    L[i] = L[i].replace(f"i32 {a['v']},", f"i32 {magic(OP_UAVSTORE, 2, U8_B)},")
                elif self.flavor == "fast-raw":
                    if not s["stride"].isdigit() or int(s["stride"]) % 4:
                        raise Fail(f"line {i}: non-constant / unaligned stride")
                    li = self.lane16()
                    o = em.op(f"mul i32 {li}, {s['stride']}")
                    ad = em.op(f"add i32 {s['off']}, {o}")
                    words = []
                    for k in range(4):
                        bs = []
                        for reg in (s["regs"][2 * k], s["regs"][2 * k + 1]):
                            lo = em.op(f"and i32 {reg}, 65535")
                            hi = em.op(f"lshr i32 {reg}, 16")
                            bs += [self.half_to_byte(lo), self.half_to_byte(hi)]
                        w = bs[0]
                        for q in range(1, 4):
                            t = em.op(f"shl i32 {bs[q]}, {8 * q}")
                            w = em.op(f"or i32 {w}, {t}")
                        words.append(w)
                    # lanes 16..31 hold the same B data as lanes 0..15 (RDNA3 wave32 layout); they
                    # write identical bytes to the same addresses.
                    em.raw(f"call void @dx.op.rawBufferStore.i32(i32 140, %dx.types.Handle {s['handle']}, i32 {ad}, i32 undef, "
                           f"i32 {words[0]}, i32 {words[1]}, i32 {words[2]}, i32 {words[3]}, i8 15, i32 4)")
                    self.need.add("rawBufferStore")
                    replace[i] = em.take()
                    delete |= {s["p0"]["i"], s["ld"], s["ext"]} | {p["i"] for p in s["ph1"]}
                else:
                    x = em.op(f"shl i32 {s['off']}, 1")
                    x = em.op(f"add i32 {x}, {self.big}")
                    insert_before.setdefault(s["p0"]["i"], []).extend(em.take())
                    L[s["p0"]["i"]] = L[s["p0"]["i"]].replace(f"i32 {s['off']}, i32 {s['stride']})", f"i32 {x}, i32 {2 * int(s['stride'])})")
                    L[i] = L[i].replace(f"i32 {a['v']},", f"i32 {magic(OP_UAVSTORE, 2, F16_B)},")
                self.bump("store_B")

            elif op == OP_MULACC and ph == 1 and imm == WMMA_FP8:
                L[i] = L[i].replace(f"i32 {a['v']},", f"i32 {magic(OP_MULACC, 1, WMMA_F16)},")
                self.bump("mulacc")

            elif op == OP_COPY and ph == 1:
                src, dst = imm, a["a"]
                if src != FP8_B_REG and dst != str(FP8_B_REG):
                    continue
                if src == ACC_F32 and dst == str(FP8_B_REG):
                    if a["b"] != "1":
                        raise Fail(f"line {i}: Acc->FP8 copy without saturation flag")
                    p0 = self.next_atoms(i, 4, step=-1)[::-1]
                    if [(x["op"], x["ph"], x["imm"]) for x in p0] != [(OP_COPY, 0, s) for s in PAIRS]:
                        raise Fail(f"line {i}: Acc->FP8 copy operand sequence not recognised")
                    em = self.em
                    for x in p0:
                        qa = self.quant_fast(x["a"]) if self.flavor == "fast" else self.quant_ref(x["a"])
                        qb = self.quant_fast(x["b"]) if self.flavor == "fast" else self.quant_ref(x["b"])
                        code = L[x["i"]].split(";")[0].rstrip()
                        tail = f"i32 {x['a']}, i32 {x['b']})"
                        if not code.endswith(tail):
                            raise Fail(f"line {x['i']}: unexpected Copy operand line")
                        L[x["i"]] = code[:-len(tail)] + f"i32 {qa}, i32 {qb})"
                        insert_before.setdefault(x["i"], []).extend(em.take())
                    L[i] = L[i].replace(f"i32 {FP8_B_REG}, i32 1)", f"i32 {F16_B_REG}, i32 1)")
                    self.bump("copy_acc_to_fp8")
                elif src == FP8_B_REG:
                    new = L[i].replace(f"i32 {a['v']},", f"i32 {magic(OP_COPY, 1, F16_B_REG)},")
                    if dst == str(FP8_B_REG):
                        new = new.replace(f"i32 {FP8_B_REG}, i32 {a['b']})", f"i32 {F16_B_REG}, i32 {a['b']})")
                        self.bump("copy_fp8_to_fp8")
                    elif dst == str(ACC_F32):
                        self.bump("copy_fp8_to_acc")
                    else:
                        raise Fail(f"line {i}: FP8 copy to props {dst} not handled")
                    L[i] = new
                else:
                    raise Fail(f"line {i}: copy {src:#x} -> {dst} not handled")

        out = []
        for i, l in enumerate(L):
            if i in insert_before:
                out += insert_before[i]
            if i in delete:
                continue
            if i in replace:
                out += replace[i]
                continue
            out.append(l)
        self.lines = out
        self.check()
        self.drop_dead_annotations()
        self.add_support()
        self.renumber()
        return "\n".join(self.lines)

    def check(self):
        bad = []
        for i, l in enumerate(self.lines):
            a = self.atom(i)
            if not a:
                continue
            if a["op"] in (OP_UAVLOAD, OP_UAVSTORE, OP_COPY, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x33, 0x35) and a["ph"] in (1, 2) \
                    and a["imm"] & 0xF == 0xA and a["imm"] not in SLOTS:
                bad.append(l.strip()[:120])
            if a["op"] == OP_COPY and a["ph"] == 1 and a["a"] == str(FP8_B_REG):
                bad.append(l.strip()[:120])
            if a["op"] == OP_MULACC and a["ph"] == 1 and a["imm"] & 0x7F in (0x3, 0x4, 0x6, 0x7, 0x1B):
                bad.append(l.strip()[:120])
            if a["op"] == 0x36:
                bad.append(l.strip()[:120])
        if bad:
            raise Fail("FP8 operations left:\n  " + "\n  ".join(bad[:10]))

    def drop_dead_annotations(self):
        text = "\n".join(self.lines)
        refs = {}
        for m in re.finditer(r"%[\w.]+", text):
            refs[m.group(0)] = refs.get(m.group(0), 0) + 1
        out = []
        for l in self.lines:
            m = DEF.match(l)
            if m and "@dx.op.annotateHandle(" in l and refs.get(m.group(1), 0) == 1:
                continue
            out.append(l)
        self.lines = out

    def add_support(self):
        text = "\n".join(self.lines)
        decl = {
            "unary.f32": "declare float @dx.op.unary.f32(i32, float) #RN",
            "binary.f32": "declare float @dx.op.binary.f32(i32, float, float) #RN",
            "binary.i32": "declare i32 @dx.op.binary.i32(i32, i32, i32) #RN",
            "threadIdInGroup": "declare i32 @dx.op.threadIdInGroup.i32(i32, i32) #RN",
            "rawBufferStore": "declare void @dx.op.rawBufferStore.i32(i32, %dx.types.Handle, i32, i32, i32, i32, i32, i32, i8, i32) #NW",
        }
        attrs = {m.group(2).strip(): m.group(1) for m in re.finditer(r"^attributes #(\d+) = \{([^}]*)\}", text, re.M)}
        nxt = 1 + max((int(x) for x in attrs.values()), default=-1)
        new_attr = []

        def group(body):
            nonlocal nxt
            if body not in attrs:
                attrs[body] = str(nxt)
                new_attr.append(f"attributes #{nxt} = {{ {body} }}")
                nxt += 1
            return attrs[body]

        adds = []
        for k in sorted(self.need):
            name = decl[k].split("@")[1].split("(")[0]
            if f"@{name}(" in text and f"declare " in text and re.search(rf"^declare [^@]*@{re.escape(name)}\(", text, re.M):
                continue
            d = decl[k].replace("#RN", "#" + group("nounwind readnone")).replace("#NW", "#" + group("nounwind"))
            adds.append(d)
        # insert declarations after the function body, attribute groups after the existing ones
        if adds:
            end = max(i for i, l in enumerate(self.lines) if l.startswith("}"))
            self.lines[end + 1:end + 1] = [""] + adds
        if new_attr:
            last = max(i for i, l in enumerate(self.lines) if l.startswith("attributes #"))
            self.lines[last + 1:last + 1] = new_attr
        if self.uses_half:
            # shader flags: LowPrecisionPresent (0x20) alongside UseNativeLowPrecision (0x800000)
            for i, l in enumerate(self.lines):
                m = re.match(r"^(!\d+ = !\{i32 0, i64 )(\d+)(.*)$", l)
                if m:
                    flags = int(m.group(2))
                    if not flags & 0x800000:
                        raise Fail("module was not compiled with native 16-bit types")
                    self.lines[i] = f"{m.group(1)}{flags | 0x20}{m.group(3)}"

    def renumber(self):
        """Unnamed values and blocks must be numbered sequentially; deleted lines leave gaps."""
        mapping = {}
        cnt = 0
        in_fn = False
        for l in self.lines:
            if l.startswith("define "):
                in_fn, cnt = True, 1          # entry block is %0
                mapping["0"] = "0"
                continue
            if not in_fn:
                continue
            if l.startswith("}"):
                in_fn = False
                continue
            m = LABEL.match(l)
            if m:
                mapping[m.group(1)] = str(cnt); cnt += 1
                continue
            m = re.match(r"^\s*%(\d+) = ", l)
            if m:
                mapping[m.group(1)] = str(cnt); cnt += 1
        out = []
        in_fn = False
        for l in self.lines:
            if l.startswith("define "):
                in_fn = True
            elif l.startswith("}"):
                in_fn = False
            if in_fn:
                code, sep, comment = l.partition(";") if not l.startswith(";") else ("", "", l)
                code = re.sub(r"%(\d+)\b", lambda m: "%" + mapping.get(m.group(1), m.group(1)), code)
                m = LABEL.match(l)
                if m:
                    l = f"; <label>:{mapping[m.group(1)]}"
                else:
                    l = code.rstrip()
            out.append(l)
        self.lines = out


def main():
    args = [a for a in sys.argv[1:]]
    flavor, big = "fast", 0x4000000
    if "--flavor" in args:
        k = args.index("--flavor"); flavor = args[k + 1]; del args[k:k + 2]
    if "--big" in args:
        k = args.index("--big"); big = int(args[k + 1], 0); del args[k:k + 2]
    if len(args) != 2 or flavor not in ("fast", "fast-raw", "ref16"):
        sys.exit("usage: rewrite_fg.py <in.ll> <out.ll> [--flavor fast|fast-raw|ref16] [--big N]")
    src = open(args[0], encoding="utf-8").read()
    try:
        rw = Rewriter(src, flavor, big)
        out = rw.run()
    except Fail as e:
        sys.exit(f"rewrite failed: {e}")
    open(args[1], "w", encoding="utf-8", newline="\n").write(out)
    print("work:", dict(sorted(rw.counts.items())))


if __name__ == "__main__":
    main()

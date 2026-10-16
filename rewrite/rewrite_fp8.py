#!/usr/bin/env python3
# rewrite_fp8.py <in.ll> <out.dxil> [--dxcompiler DLL]
#
# Rewrites an mlfi FP8 wave-matrix shader (IR text from "dxc -dumpbin") into an equivalent
# shader that uses no FP8 wave-matrix operations:
#
#   FP8 A/B matrix loads      -> per-lane code: lane (gtid & 15) reads its 16 bytes (a row for A,
#                                a column for B; both contiguous in the mlfi layouts), converts
#                                E4M3 to F16 bits by integer math and packs the 8 container regs.
#   FP8 accumulator loads     -> per-lane F32 accumulator container (lane L: element i is
#                                (r = L>>1, c = (L&1)*8 + i)); fp8 byte -> f16 bits -> fpext.
#   FP8 B/col stores          -> quantize the 16 f16 elements, 8 i16 stores at off + n*stride+2j.
#   FP8 Acc/col stores        -> quantize the 8 f32 elements, stage the tile in groupshared
#                                memory, barrier, write aligned i32 stores (memory rows are
#                                spread over lanes in the acc container layout).
#   FP8 copies                -> format nibble retargeted to F16 (A/B) or F32 (acc).
#   FP8 element fills (zero)  -> constant container registers.
#   FP8 accumulator Length    -> retargeted to F32 (only used as a loop bound).
#   MulAcc FP8_FP8            -> F16.
#
# Layouts and conversions were measured on an RX 7800 XT (tests/run_tests.py); the result is
# assembled and validated with analysis/dxilasm.py.
import os
import re
import subprocess
import sys

# F16_INLINE_CVT=1 swaps the groupshared conversion tables for per-byte integer code. The
# emitted math is identical; only the realization differs (no LDS, no entry barrier). Built so
# the in-game artifact difference between the two realizations can be compared.
INLINE_CVT = os.environ.get("F16_INLINE_CVT", "") == "1"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LDS_WORDS = 4096

MAGIC = 0x50000000
OP_MULACC, OP_UAVLOAD, OP_UAVSTORE = 0x28, 0x29, 0x2A
OP_ELEMFILL, OP_LENGTH, OP_COPY = 0x2F, 0x31, 0x32
OP_F8CVT = 0x36   # Float8Conversion marker (denoiser family): imm 0x0000 FP8->F32, 0x0102 F32->FP8|sat
WMMA_FP8_FP8 = MAGIC | (1 << 24) | OP_MULACC | (0x7 << 8)
WMMA_F16 = MAGIC | (1 << 24) | OP_MULACC | (0x5 << 8)
FMT_F16, FMT_F32, FMT_FP8 = 0x4, 0x6, 0xA
MT_ACC = 2

ATOMIC = (r"(%\d+)\s*=\s*call i32 @dx\.op\.atomicCompareExchange\.i32"
          r"\(i32 79, %dx\.types\.Handle (%\S+?), i32 (\d+), i32 undef, i32 undef, i32 (\S+?), i32 (\S+?)\)")
ANNOTATE = re.compile(r"\s*%\d+\s*=\s*call %dx\.types\.Handle @dx\.op\.annotateHandle\(")


def magic(op, phase, imm=0):
    return MAGIC | (imm & 0xFFFF) << 8 | (phase & 3) << 24 | op


def prop_of(fmt, typ, layout):
    return fmt | typ << 4 | layout << 7


class Emitter:
    def __init__(self, first):
        self.next = first
        self.lines = []

    def name(self):
        n = f"%fp8_{self.next}"
        self.next += 1
        return n

    def op(self, op, *operands):
        d = self.name()
        self.lines.append(f"  {d} = {op} " + ", ".join(str(o) for o in operands))
        return d

    def cast(self, op, value, ty):
        d = self.name()
        self.lines.append(f"  {d} = {op} {value} to {ty}")
        return d

    def call(self, ret, fn, *args):
        d = self.name()
        self.lines.append(f"  {d} = call {ret} {fn}(" + ", ".join(str(a) for a in args) + ")")
        return d

    def assign(self, dst, op, *operands):
        self.lines.append(f"  {dst} = {op} " + ", ".join(str(o) for o in operands))
        return dst

    def stmt(self, text):
        self.lines.append("  " + text)


def cvt_fp8_to_f16_bits(em, b):
    """E4M3 byte (i32 0..255) -> F16 bits (i32). Integer only; validated 256/256."""
    e = em.op("and i32", em.op("lshr i32", b, 3), 15)
    m = em.op("and i32", b, 7)
    c1 = em.op("and i32", b, 128)
    sign = em.op("shl i32", c1, 8)
    p1 = em.op("icmp ne i32", c1, 0)
    se = em.op("or i32", b, em.op("select i1", p1, "i32 65280", "i32 0"))
    t = em.op("and i32", em.op("shl i32", se, 7), 49149)
    tn = em.op("add i32", t, 8192)
    c2 = em.op("icmp ugt i32", m, 3)
    c3 = em.op("icmp ugt i32", m, 1)
    hb = em.op("select i1", c2, "i32 2", f"i32 {em.op('select i1', c3, 'i32 1', 'i32 0')}")
    pw = em.op("shl i32", 1, hb)
    mant = em.op("shl i32", em.op("sub i32", m, pw), em.op("sub i32", 10, hb))
    ts1 = em.op("or i32", em.op("add i32", em.op("shl i32", hb, 10), 6144), sign)
    tsub = em.op("or i32", ts1, mant)
    c4 = em.op("icmp eq i32", e, 0)
    c5 = em.op("icmp eq i32", m, 0)
    zero = em.op("select i1", c5, f"i32 {sign}", f"i32 {tsub}")
    return em.op("select i1", c4, f"i32 {zero}", f"i32 {tn}")


def f16_bits_to_f32_bits(em, bits):
    """F16 bits -> F32 bits (integer; valid for the normal values the fp8 conversion makes)."""
    s = em.op("shl i32", em.op("and i32", bits, 0x8000), 16)
    e = em.op("and i32", em.op("lshr i32", bits, 10), 31)
    m = em.op("and i32", bits, 0x3FF)
    f = em.op("or i32", s, em.op("or i32", em.op("shl i32", em.op("add i32", e, 112), 23), em.op("shl i32", m, 13)))
    isz = em.op("icmp eq i32", em.op("and i32", bits, 0x7FFF), 0)
    return em.op("select i1", isz, f"i32 {s}", f"i32 {f}")


def f32_bits_to_f16_bits(em, f):
    """F32 bits -> F16 bits (integer, round to nearest even); no native half arithmetic."""
    s = em.op("and i32", f, -2147483648)
    e32 = em.op("and i32", em.op("lshr i32", f, 23), 255)
    m32 = em.op("and i32", f, 0x7FFFFF)
    e16 = em.op("sub i32", e32, 112)
    m0 = em.op("lshr i32", m32, 13)
    rem = em.op("and i32", m32, 0x1FFF)
    gt = em.op("icmp ugt i32", rem, 0x1000)
    eq = em.op("icmp eq i32", rem, 0x1000)
    odd = em.op("icmp ne i32", em.op("and i32", m0, 1), 0)
    inc = em.op("select i1", gt, "i32 1", f"i32 {em.op('select i1', em.op('and i1', eq, odd), 'i32 1', 'i32 0')}")
    m16 = em.op("add i32", m0, inc)
    carry = em.op("icmp eq i32", m16, 1024)
    m16 = em.op("select i1", carry, "i32 0", f"i32 {m16}")
    e16 = em.op("add i32", e16, em.op("select i1", carry, "i32 1", "i32 0"))
    norm = em.op("or i32", s, em.op("or i32", em.op("shl i32", e16, 10), m16))
    big = em.op("or i32", s, "31744")
    res = em.op("select i1", em.op("icmp ugt i32", e16, 30), f"i32 {big}", f"i32 {norm}")
    res = em.op("select i1", em.op("icmp ult i32", e32, 113), f"i32 {s}", f"i32 {res}")
    res = em.op("select i1", em.op("icmp eq i32", e32, 0), f"i32 {s}", f"i32 {res}")
    res = em.op("select i1", em.op("icmp eq i32", e32, 255), f"i32 {big}", f"i32 {res}")
    return res


def quant_f16_bits(em, bits, clamped=False):
    """F16 bits -> E4M3 byte: clamp to +-448, divide by 256 (RN), round, add sign.
    Pure integer so the shader needs no native-16-bit arithmetic (SFI0 flags stay valid)."""
    sign = em.op("and i32", bits, 0x8000)
    mag = em.op("and i32", bits, 0x7FFF)
    if not clamped:
        cm = em.op("icmp ugt i32", mag, 0x5F00)
        mag = em.op("select i1", cm, "i32 24320", f"i32 {mag}")
    e = em.op("and i32", em.op("lshr i32", mag, 10), 31)
    m = em.op("and i32", mag, 1023)
    # exact path (e >= 9): subtract 8 from the exponent field
    exact = em.op("sub i32", mag, 0x2000)
    # subnormal-result path (1 <= e <= 8): q = round_even((1024+m) >> (9-e))
    n = em.op("add i32", m, 1024)
    sh = em.op("sub i32", 9, e)
    q0 = em.op("lshr i32", n, sh)
    mask = em.op("sub i32", em.op("shl i32", 1, sh), 1)
    rem = em.op("and i32", n, mask)
    hb = em.op("lshr i32", em.op("add i32", mask, 1), 1)
    gt = em.op("icmp ugt i32", rem, hb)
    eq = em.op("icmp eq i32", rem, hb)
    odd = em.op("icmp ne i32", em.op("and i32", q0, 1), 0)
    inc = em.op("select i1", gt, "i32 1", f"i32 {em.op('select i1', em.op('and i1', eq, odd), 'i32 1', 'i32 0')}")
    q = em.op("add i32", q0, inc)
    c0 = em.op("icmp eq i32", e, 0)
    c9 = em.op("icmp ugt i32", e, 8)
    scaled = em.op("select i1", c0, "i32 0", f"i32 {em.op('select i1', c9, f'i32 {exact}', f'i32 {q}')}")
    t = em.op("add i32", scaled, 0x3F)
    return em.op("or i32", em.op("lshr i32", t, 7), em.op("and i32", em.op("lshr i32", em.op("or i32", mag, sign), 8), 0x80))


class Rewriter:
    def __init__(self, text):
        self.lines = text.split("\n")
        self.need_lut16 = False
        self.need_lut32 = False
        self.need_cvt_lut = False
        self.entry = []
        first = 1 + max((int(m.group(1)) for l in self.lines for m in re.finditer(r"%(\d+)\s*=", l)), default=0)
        self.em = Emitter(first)
        self.counts = {}
        self.lds_next = 0
        self.notes = []
        self.extra_decls = []

    def lut_f16(self, b):
        """E4M3 byte -> F16 bits. Inline mode emits the conversion math per byte; otherwise the
        groupshared LUT built at shader entry (packed i32 pairs)."""
        if INLINE_CVT:
            return cvt_fp8_to_f16_bits(self.em, b)
        idx = self.em.op("lshr i32", b, 1)
        p = self.em.op("getelementptr [128 x i32], [128 x i32] addrspace(3)* @fp8_lut16, i32 0,", f"i32 {idx}")
        w = self.em.op("load i32,", f"i32 addrspace(3)* {p}, align 4")
        sh = self.em.op("shl i32", self.em.op("and i32", b, 1), 4)
        return self.em.op("and i32", self.em.op("lshr i32", w, sh), 65535)

    def lut_f32(self, b):
        """E4M3 byte -> F32 bits. Inline mode emits cvt + widening per byte; otherwise LUT."""
        if INLINE_CVT:
            return f16_bits_to_f32_bits(self.em, cvt_fp8_to_f16_bits(self.em, b))
        p = self.em.op("getelementptr [256 x i32], [256 x i32] addrspace(3)* @fp8_lut32, i32 0,", f"i32 {b}")
        return self.em.op("load i32,", f"i32 addrspace(3)* {p}, align 4")

    def emit_lut_init(self):
        em = self.em
        lines_start = len(em.lines)
        lane = em.call("i32", "@dx.op.threadIdInGroup.i32", "i32 95", "i32 0")
        base = em.op("shl i32", lane, 3)
        for k in range(4):
            bits = []
            for q in range(2):
                i = 2 * k + q
                b = base if i == 0 else em.op("add i32", base, i)
                bits.append(cvt_fp8_to_f16_bits(em, b))
            if self.need_lut16:
                w = em.op("or i32", bits[0], em.op("shl i32", bits[1], 16))
                widx = em.op("shl i32", lane, 2) if k == 0 else em.op("add i32", em.op("shl i32", lane, 2), k)
                p16 = em.op("getelementptr [128 x i32], [128 x i32] addrspace(3)* @fp8_lut16, i32 0,", f"i32 {widx}")
                em.stmt(f"store i32 {w}, i32 addrspace(3)* {p16}, align 4")
        if self.need_lut32:
            for i in range(8):
                b = base if i == 0 else em.op("add i32", base, i)
                f32 = f16_bits_to_f32_bits(em, cvt_fp8_to_f16_bits(em, b))
                p32 = em.op("getelementptr [256 x i32], [256 x i32] addrspace(3)* @fp8_lut32, i32 0,", f"i32 {b}")
                em.stmt(f"store i32 {f32}, i32 addrspace(3)* {p32}, align 4")
        if self.need_cvt_lut and not INLINE_CVT:
            # byte -> f32 table for the Float8Cvt markers; lane is masked so 64-thread groups
            # write the same entries redundantly (identical values, deterministic).
            l32 = em.op("and i32", lane, 31)
            base32 = em.op("shl i32", l32, 3)
            for i in range(8):
                b = base32 if i == 0 else em.op("add i32", base32, i)
                f32 = f16_bits_to_f32_bits(em, cvt_fp8_to_f16_bits(em, b))
                p32 = em.op("getelementptr [256 x i32], [256 x i32] addrspace(3)* @fp8_cvt32, i32 0,", f"i32 {b}")
                em.stmt(f"store i32 {f32}, i32 addrspace(3)* {p32}, align 4")
        em.stmt("call void @dx.op.barrier(i32 80, i32 9)")
        return em.lines[lines_start:]

    def bump(self, k, n=1):
        self.counts[k] = self.counts.get(k, 0) + n

    def uses_of(self, name):
        return sum(1 for l in self.lines if re.search(re.escape(name) + r"(?!\d)", l))

    def run(self):
        skip = os.environ.get("REWRITE_SKIP", "")
        for m in re.finditer(ATOMIC, "\n".join(self.lines)):
            mv = int(m.group(3))
            if mv & 0xFF == OP_UAVLOAD and (mv >> 24) & 3 == 1 and (((mv >> 8) & 0xFFFF) & 0xF) == FMT_FP8:
                if ((mv >> 12) & 7) == MT_ACC:
                    self.need_lut32 = True
                else:
                    self.need_lut16 = True
            if mv & 0xFF == OP_F8CVT and ((mv >> 8) & 0xFF) == 0:
                self.need_cvt_lut = True
        if (self.need_lut16 or self.need_lut32 or self.need_cvt_lut) and not INLINE_CVT:
            self.entry = self.emit_lut_init()
            self.bump("lut_init")
        out = []
        i, n = 0, len(self.lines)
        while i < n:
            line = self.lines[i]
            m = re.search(ATOMIC, line)
            if m:
                mv = int(m.group(3))
                op, ph, imm = mv & 0xFF, (mv >> 24) & 3, (mv >> 8) & 0xFFFF
                if op == OP_UAVLOAD and ph == 1 and (imm & 0xF) == FMT_FP8 and "loads" not in skip:
                    site = self.match_load(i)
                    if site:
                        out.extend(self.emit_load(site))
                        i = site["end"]
                        continue
                if op == OP_UAVSTORE and ph == 2 and (imm & 0xF) == FMT_FP8 and "stores" not in skip:
                    site = self.match_store(i)
                    if site:
                        out.extend(self.emit_store(site))
                        i = site["end"]
                        continue
                if op == OP_ELEMFILL and ph == 1 and (imm & 0xF) == FMT_FP8:
                    hit = self.match_elemfill(i)
                    if hit:
                        regs, end = hit
                        for r in regs:
                            self.em.assign(r, "or i32", "0, 0")
                        out.extend(self.em.lines[-8:])
                        i = end
                        continue
                if op == OP_F8CVT and ph == 0:
                    if m.group(4) == "undef":
                        self.notes.append(f"Float8Cvt with undef input at line {i}")
                    else:
                        hit = self.emit_cvt(m.group(1), m.group(4), imm)
                        if hit:
                            out.extend(hit)
                            i += 1
                            continue
            out.append(line)
            i += 1
        out = "\n".join(out)
        if self.entry:
            lines = out.split("\n")
            for i, l in enumerate(lines):
                if l.startswith("define"):
                    lines[i + 1:i + 1] = self.entry
                    break
            out = "\n".join(lines)
        text = self.retarget_copies(out)
        text = text.replace(f"i32 {WMMA_FP8_FP8}", f"i32 {WMMA_F16}")
        return text

    # ------------------------------------------------------------------ loads
    def prev_non_annotate(self, j):
        """Return (index, line) walking backwards over annotateHandle lines, or (None, None)."""
        while j >= 0:
            if ANNOTATE.match(self.lines[j]):
                j -= 1
                continue
            return j, self.lines[j]
        return None, None

    def match_load(self, i):
        m1 = re.search(ATOMIC, self.lines[i])
        imm = (int(m1.group(3)) >> 8) & 0xFFFF
        typ, layout = (imm >> 4) & 7, (imm >> 7) & 1
        j, line = self.prev_non_annotate(i - 1)
        m_extract = re.match(r"\s*(%\d+)\s*=\s*extractvalue %dx\.types\.ResRet\.i32 (%\d+), 0", line) if line else None
        if not m_extract:
            return None
        j, line = self.prev_non_annotate(j - 1)
        m_load = re.search(r"\s*(%\d+)\s*=\s*call %dx\.types\.ResRet\.i32 @dx\.op\.rawBufferLoad\.i32\(i32 139, %dx\.types\.Handle (%\S+?), i32 (%\d+), i32 undef, i8 1, i32 \d+\)", line) if line else None
        if not m_load:
            return None
        j, line = self.prev_non_annotate(j - 1)
        m_ph0 = re.search(ATOMIC, line) if line else None
        if not m_ph0 or int(m_ph0.group(3)) != magic(OP_UAVLOAD, 0):
            return None
        regs, k = [], i + 1
        while k < len(self.lines) and len(regs) < 8:
            l = self.lines[k]
            if ANNOTATE.match(l):
                k += 1
                continue
            m4 = re.search(ATOMIC, l)
            if not m4 or (int(m4.group(3)) & 0xFF) != OP_UAVLOAD or ((int(m4.group(3)) >> 24) & 3) != 2:
                break
            regs.append(m4.group(1))
            k += 1
        if len(regs) != 8:
            return None
        return {"type": typ, "layout": layout, "srv": m_load.group(2), "off": m_ph0.group(4),
                "stride": m_ph0.group(5), "regs": regs, "end": k}

    def emit_load(self, site):
        em = self.em
        start = len(em.lines)
        if site["type"] != MT_ACC:
            lane = em.call("i32", "@dx.op.threadIdInGroup.i32", "i32 95", "i32 0")
            idx = em.op("and i32", lane, 15)
            addr = em.op("add i32", site["off"], em.op("mul i32", idx, site["stride"]))
            words = []
            for k in range(4):
                a = addr if k == 0 else em.op("add i32", addr, 4 * k)
                ld = em.call("%dx.types.ResRet.i32", "@dx.op.rawBufferLoad.i32", "i32 139",
                             f"%dx.types.Handle {site['srv']}", f"i32 {a}", "i32 undef, i8 1, i32 4")
                words.append(em.op("extractvalue %dx.types.ResRet.i32", ld, 0))
            vals = []
            for t in range(16):
                w = words[t // 4]
                sh = 8 * (t % 4)
                b = em.op("and i32", em.op("lshr i32", w, sh) if sh else w, 255)
                vals.append(self.lut_f16(b))
            for k in range(8):
                em.assign(site["regs"][k], "or i32", vals[2 * k], em.op("shl i32", vals[2 * k + 1], 16))
            self.bump("load_ab")
        else:
            lane = em.call("i32", "@dx.op.threadIdInGroup.i32", "i32 95", "i32 0")
            l32 = em.op("and i32", lane, 31)
            r = em.op("lshr i32", l32, 1)
            c8 = em.op("shl i32", em.op("and i32", l32, 1), 3)
            for i in range(8):
                if site["layout"] == 0:
                    a = em.op("add i32", site["off"], em.op("add i32", em.op("mul i32", r, site["stride"]), em.op("add i32", c8, i)))
                else:
                    a = em.op("add i32", site["off"], em.op("add i32", em.op("mul i32", em.op("add i32", c8, i), site["stride"]), r))
                word = em.op("and i32", a, -4)
                sh = em.op("shl i32", em.op("and i32", a, 3), 3)
                ld = em.call("%dx.types.ResRet.i32", "@dx.op.rawBufferLoad.i32", "i32 139",
                             f"%dx.types.Handle {site['srv']}", f"i32 {word}", "i32 undef, i8 1, i32 4")
                w = em.op("extractvalue %dx.types.ResRet.i32", ld, 0)
                byte = em.op("and i32", em.op("lshr i32", w, sh), 255)
                fb = self.lut_f32(byte)
                em.assign(site["regs"][i], "or i32", fb, "0")
            self.bump("load_acc")
        return em.lines[start:]

    # ------------------------------------------------------------------ stores
    def match_store(self, i):
        m2 = re.search(ATOMIC, self.lines[i])
        imm = (int(m2.group(3)) >> 8) & 0xFFFF
        typ, layout = (imm >> 4) & 7, (imm >> 7) & 1
        regs = [None] * 8
        j = i - 1
        while j >= 0 and any(r is None for r in regs):
            l = self.lines[j]
            if ANNOTATE.match(l):
                j -= 1
                continue
            m1 = re.search(ATOMIC, l)
            if not m1:
                break
            mv = int(m1.group(3))
            if mv & 0xFF != OP_UAVSTORE or (mv >> 24) & 3 != 1:
                break
            im = (mv >> 8) & 0xFFFF
            a, b = m1.group(4), m1.group(5)
            slot = {0: (0, 1), 1: (2, 3), 0x10: (4, 5), 0x11: (6, 7)}.get(im)
            if slot:
                regs[slot[0]], regs[slot[1]] = a, b
            j -= 1
        if any(r is None for r in regs):
            return None
        # walk further back over the non-atomic reg-gather / load lines to the ph0 store op
        m_ph0 = None
        steps = 0
        while j >= 0 and steps < 96:
            l = self.lines[j]
            if ANNOTATE.match(l):
                j -= 1
                steps += 1
                continue
            m1 = re.search(ATOMIC, l)
            if m1:
                if int(m1.group(3)) == magic(OP_UAVSTORE, 0):
                    m_ph0 = m1
                break
            j -= 1
            steps += 1
        if m_ph0 is None:
            return None
        srv = None
        for k in range(j + 1, i):
            mm = re.search(r"rawBufferLoad\.i32\(i32 139, %dx\.types\.Handle (%\S+?),", self.lines[k])
            if mm:
                srv = mm.group(1)
                break
        if srv is None:
            return None
        return {"type": typ, "layout": layout, "srv": srv, "off": m_ph0.group(4),
                "stride": m_ph0.group(5), "regs": regs, "end": i + 1, "final": m2.group(1)}

    def emit_store(self, site):
        em = self.em
        start = len(em.lines)
        typ = site["type"]
        if typ == 1 and site["layout"] == 1:
            lane = em.call("i32", "@dx.op.threadIdInGroup.i32", "i32 95", "i32 0")
            n = em.op("and i32", lane, 15)
            base = em.op("add i32", site["off"], em.op("mul i32", n, site["stride"]))
            for j in range(4):
                b = []
                for q in range(4):
                    reg = site["regs"][2 * j + (q >> 1)]
                    bits = em.op("and i32", reg, 0xFFFF) if (q & 1) == 0 else em.op("lshr i32", reg, 16)
                    b.append(quant_f16_bits(em, bits))
                w = em.op("or i32", em.op("or i32", b[0], em.op("shl i32", b[1], 8)),
                          em.op("or i32", em.op("shl i32", b[2], 16), em.op("shl i32", b[3], 24)))
                a = base if j == 0 else em.op("add i32", base, 4 * j)
                em.stmt(f"call void @dx.op.rawBufferStore.i32(i32 140, %dx.types.Handle {site['srv']}, i32 {a}, i32 undef, i32 {w}, i32 undef, i32 undef, i32 undef, i8 1, i32 1)")
            self.bump("store_b")
        elif typ == MT_ACC and site["layout"] == 1:
            base_idx = self.lds_next
            self.lds_next += 64
            if self.lds_next > LDS_WORDS:
                raise RuntimeError("LDS scratch overflow")
            lane = em.call("i32", "@dx.op.threadIdInGroup.i32", "i32 95", "i32 0")
            l32 = em.op("and i32", lane, 31)
            r = em.op("lshr i32", l32, 1)
            cbit = em.op("and i32", l32, 1)
            bytes_ = []
            for i in range(8):
                bits16 = f32_bits_to_f16_bits(em, site["regs"][i])
                bytes_.append(quant_f16_bits(em, bits16))
            rowbase = em.op("mul i32", r, 4)
            for k in range(2):
                w = em.op("or i32", em.op("or i32", bytes_[4 * k], em.op("shl i32", bytes_[4 * k + 1], 8)),
                          em.op("or i32", em.op("shl i32", bytes_[4 * k + 2], 16), em.op("shl i32", bytes_[4 * k + 3], 24)))
                j = em.op("add i32", rowbase, em.op("add i32", em.op("mul i32", cbit, 2), k))
                idx = em.op("add i32", base_idx, j) if base_idx else j
                ptr = em.op(f"getelementptr [%d x i32], [%d x i32] addrspace(3)* @fp8_lds, i32 0, i32" % (LDS_WORDS, LDS_WORDS), idx)
                em.stmt(f"store i32 {w}, i32 addrspace(3)* {ptr}, align 4")
            em.stmt("call void @dx.op.barrier(i32 80, i32 9)")
            for jj in range(2):
                d = em.op("add i32", em.op("shl i32", l32, 1), jj)
                c = em.op("and i32", d, 15)
                rq = em.op("lshr i32", d, 4)
                val = None
                for q in range(4):
                    ridx = em.op("add i32", em.op("shl i32", rq, 2), q)
                    lds_elem = em.op("add i32", em.op("mul i32", ridx, 4), em.op("lshr i32", c, 2))
                    idx = em.op("add i32", base_idx, lds_elem)
                    ptr = em.op(f"getelementptr [%d x i32], [%d x i32] addrspace(3)* @fp8_lds, i32 0, i32" % (LDS_WORDS, LDS_WORDS), idx)
                    w = em.op("load i32,", f"i32 addrspace(3)* {ptr}, align 4")
                    byte = em.op("and i32", em.op("lshr i32", w, em.op("mul i32", em.op("and i32", c, 3), 8)), 255)
                    val = byte if q == 0 else em.op("or i32", val, em.op("shl i32", byte, 8 * q))
                a = em.op("add i32", site["off"], em.op("add i32", em.op("mul i32", c, site["stride"]), em.op("mul i32", rq, 4)))
                em.stmt(f"call void @dx.op.rawBufferStore.i32(i32 140, %dx.types.Handle {site['srv']}, i32 {a}, i32 undef, i32 {val}, i32 undef, i32 undef, i32 undef, i8 1, i32 1)")
            self.bump("store_acc")
        else:
            self.notes.append(f"store type={typ} layout={site['layout']} not handled")
            return []
        # the store's final result is unused in the shipping shaders; drop it
        self.bump("store_sites")
        return em.lines[start:]

    # ------------------------------------------------------------- fp8 conversions
    def emit_cvt(self, result, value, imm):
        """Replace a Float8Conversion marker (denoiser family) with plain integer code.
        imm 0x0000: FP8 byte -> F32 bits.  imm 0x0102: F32 bits -> saturating E4M3 byte."""
        em = self.em
        start = len(em.lines)
        cvtop = imm & 0xFF
        sat = (imm >> 8) & 0xFF
        if cvtop == 0x0 and sat == 0:      # amd_unpack_fp8: byte -> f32
            if INLINE_CVT:
                fb = f16_bits_to_f32_bits(em, cvt_fp8_to_f16_bits(em, value))
            else:
                # byte -> f32 bits via the 256-entry groupshared table built at entry
                self.need_cvt_lut = True
                idx = em.op("and i32", value, 255)
                p = em.op("getelementptr [256 x i32], [256 x i32] addrspace(3)* @fp8_cvt32, i32 0,", f"i32 {idx}")
                fb = em.op("load i32,", f"i32 addrspace(3)* {p}, align 4")
            em.assign(result, "or i32", fb, "0")
            self.bump("cvt_unpack")
        elif cvtop == 0x2:                 # amd_pack_sat_fp8: f32 -> byte (sat=1)
            b = quant_f16_bits(em, f32_bits_to_f16_bits(em, value))
            em.assign(result, "or i32", b, "0")
            self.bump("cvt_pack" if sat else "cvt_pack_nosat")
            if not sat:
                self.notes.append("Float8Cvt pack without sat; semantics differ (NaN on overflow)")
        else:
            self.notes.append(f"Float8Cvt imm {imm:#06x} not handled; left alone")
            return None
        return em.lines[start:]

    # ------------------------------------------------------------- elem fill
    def match_elemfill(self, i):
        m1 = re.search(ATOMIC, self.lines[i])
        value = m1.group(5)
        if value != "0":
            self.notes.append("FP8 element fill with non-zero value; left alone")
            return None
        regs, k = [], i + 1
        while k < len(self.lines) and len(regs) < 8:
            m4 = re.search(ATOMIC, self.lines[k])
            if not m4 or (int(m4.group(3)) & 0xFF) != OP_ELEMFILL or ((int(m4.group(3)) >> 24) & 3) != 2:
                break
            regs.append(m4.group(1))
            k += 1
        if len(regs) != 8:
            return None
        self.bump("elemfill")
        return regs, k

    # ---------------------------------------------------------------- copies
    def retarget_copies(self, text):
        lines = text.split("\n")
        n_copies = 0
        for i, l in enumerate(lines):
            m = re.search(ATOMIC, l)
            if not m:
                continue
            mv = int(m.group(3))
            if mv & 0xFF != OP_COPY or (mv >> 24) & 3 != 1:
                continue
            src = (mv >> 8) & 0xFFFF
            dst = int(m.group(4)) if m.group(4).isdigit() else None
            if (src & 0xF) != FMT_FP8 and (dst is None or (dst & 0xF) != FMT_FP8):
                continue
            new_src, new_dst = src, dst
            if (src & 0xF) == FMT_FP8:
                new_src = (src & ~0xF) | (FMT_F32 if ((src >> 4) & 7) == MT_ACC else FMT_F16)
            if dst is not None and (dst & 0xF) == FMT_FP8:
                new_dst = (dst & ~0xF) | (FMT_F32 if ((dst >> 4) & 7) == MT_ACC else FMT_F16)
            if new_src != src:
                l = l.replace(f"i32 {mv},", f"i32 {magic(OP_COPY, 1, new_src)},", 1)
            if new_dst != dst:
                l = l.replace(f"i32 {dst}, i32", f"i32 {new_dst}, i32", 1)
            lines[i] = l
            n_copies += 1
        self.bump("copy_retarget", n_copies)
        text = "\n".join(lines)
        # Length of an FP8 accumulator -> F32
        n_len = 0
        old = magic(OP_LENGTH, 0, prop_of(FMT_FP8, MT_ACC, 0))
        new = magic(OP_LENGTH, 0, prop_of(FMT_F32, MT_ACC, 0))
        while f"i32 {old}," in text:
            text = text.replace(f"i32 {old},", f"i32 {new},", 1)
            n_len += 1
        self.bump("length_retarget", n_len)
        return text

    def add_support(self, text):
        lines = text.split("\n")
        decls, attrs = [], []
        # the denoiser's conversion-only shaders end up with no atomic protocol calls at all;
        # the validator rejects an unused dx.op declaration, so drop it when it is dead.
        if "declare i32 @dx.op.atomicCompareExchange.i32" in text and "call i32 @dx.op.atomicCompareExchange.i32" not in text:
            lines = [l for l in lines if not l.lstrip().startswith("declare i32 @dx.op.atomicCompareExchange.i32")]
        max_attr = max((int(m.group(1)) for l in lines for m in re.finditer(r"^attributes #(\d+)", l)), default=-1)
        if "call i32 @dx.op.threadIdInGroup.i32" in text and "declare i32 @dx.op.threadIdInGroup.i32" not in text:
            group = max_attr + 1
            decls.append(f"declare i32 @dx.op.threadIdInGroup.i32(i32, i32) #{group}")
            attrs.append(f"attributes #{group} = {{ nounwind readnone }}")
            max_attr = group
        if "dx.op.rawBufferStore.i32" in text and "declare void @dx.op.rawBufferStore.i32" not in text:
            group = max_attr + 1
            decls.append(f"declare void @dx.op.rawBufferStore.i32(i32, %dx.types.Handle, i32, i32, i32, i32, i32, i32, i8, i32) #{group}")
            attrs.append(f"attributes #{group} = {{ nounwind }}")
            max_attr = group
        if "call void @dx.op.barrier" in text and "declare void @dx.op.barrier" not in text:
            group = max_attr + 1
            decls.append(f"declare void @dx.op.barrier(i32, i32) #{group}")
            attrs.append(f"attributes #{group} = {{ noduplicate nounwind }}")
            max_attr = group
        if self.lds_next:
            decls.append(f"@fp8_lds = external addrspace(3) global [{LDS_WORDS} x i32], align 4")
        if self.need_lut16 and not INLINE_CVT:
            decls.append("@fp8_lut16 = external addrspace(3) global [128 x i32], align 4")
        if self.need_lut32 and not INLINE_CVT:
            decls.append("@fp8_lut32 = external addrspace(3) global [256 x i32], align 4")
        if self.need_cvt_lut and not INLINE_CVT:
            decls.append("@fp8_cvt32 = external addrspace(3) global [256 x i32], align 4")
        if decls or attrs:
            for i, l in enumerate(lines):
                if l.startswith("define"):
                    lines[i:i] = decls + attrs
                    break
        return "\n".join(lines)


def renumber(text):
    lines = text.split("\n")
    mapping = {}
    counter = [1]

    def fresh(old):
        if old not in mapping:
            mapping[old] = counter[0]
            counter[0] += 1
        return mapping[old]

    for l in lines:
        m = re.match(r"\s*;?\s*<label>:(\d+)", l.strip())
        if m:
            fresh(int(m.group(1)))
            continue
        m = re.match(r"\s*%(\d+)\s*=", l)
        if m:
            fresh(int(m.group(1)))
    out = []
    for l in lines:
        m = re.match(r"(\s*;?\s*<label>:)(\d+)(.*)", l)
        if m:
            l = f"{m.group(1)}{mapping.get(int(m.group(2)), m.group(2))}{m.group(3)}"
        l = re.sub(r"%(\d+)\b", lambda mm: f"%{mapping.get(int(mm.group(1)), mm.group(1))}", l)
        out.append(l)
    return "\n".join(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        sys.exit(__doc__)
    src, dst = args[0], args[1]
    dxcdll = None
    if "--dxcompiler" in sys.argv:
        dxcdll = sys.argv[sys.argv.index("--dxcompiler") + 1]
    text = open(src, "r", encoding="utf-8").read()
    rw = Rewriter(text)
    out = rw.run()
    out = rw.add_support(out)
    out = renumber(out)
    stem = os.path.splitext(dst)[0]
    ll_out = stem + ".rewritten.ll"
    open(ll_out, "w", encoding="utf-8", newline="\n").write(out)
    print("work:", dict(sorted(rw.counts.items())))
    for n in rw.notes:
        print("  note:", n)
    left = 0
    left += out.count(f"i32 {magic(OP_UAVLOAD, 1, prop_of(FMT_FP8, 0, 0))}")   # A row
    left += out.count(f"i32 {magic(OP_UAVLOAD, 1, prop_of(FMT_FP8, 1, 1))}")   # B col
    left += out.count(f"i32 {magic(OP_UAVLOAD, 1, prop_of(FMT_FP8, MT_ACC, 1))}")  # acc col
    left += out.count(f"i32 {magic(OP_UAVSTORE, 2, prop_of(FMT_FP8, 1, 1))}")
    left += out.count(f"i32 {magic(OP_UAVSTORE, 2, prop_of(FMT_FP8, MT_ACC, 1))}")
    left += out.count(f"i32 {magic(OP_ELEMFILL, 1, prop_of(FMT_FP8, MT_ACC, 0))}")
    left += out.count(f"i32 {WMMA_FP8_FP8}")
    left_cvt = 0
    for l in out.split("\n"):
        mm = re.search(ATOMIC, l)
        if mm and int(mm.group(3)) & 0xFF == OP_F8CVT:
            left_cvt += 1
    if left_cvt:
        print(f"Float8Cvt operations left: {left_cvt}")
    left += left_cvt
    print(f"FP8 operations left: {left}")
    cmd = [sys.executable, os.path.join(REPO, "analysis", "dxilasm.py"), ll_out, dst]
    if dxcdll:
        cmd.append(dxcdll)
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-6000:] if r.stderr else "")
        sys.exit(f"assembly failed (see {ll_out})")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()

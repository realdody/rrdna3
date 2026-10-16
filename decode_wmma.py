#!/usr/bin/env python3
# decode_wmma.py <dir-with-.dxil> [out.json]
# Decode AMD "shader intrinsics" magic constants (MakeAmdShaderIntrinsicsInstruction) from
# dxc -dumpbin text of DXIL containers. Reports opcode/phase/immediate usage per shader.
import collections, concurrent.futures, json, os, re, subprocess, sys

DXC = os.environ.get("DXC", r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe")

OPCODES = {0x28: "MulAcc", 0x29: "UavLoad", 0x2a: "UavStore", 0x2b: "GlobalLoad", 0x2c: "GlobalStore",
           0x2d: "LdsLoad", 0x2e: "LdsStore", 0x2f: "ElemFill", 0x30: "ElemExtract", 0x31: "Length",
           0x32: "Copy", 0x33: "Fill", 0x34: "SparseIdxLoad", 0x35: "ElemWise", 0x36: "Float8Cvt"}
WMMA_OP = {0x0: "BF16x16x16BF16", 0x1: "F16x16x16F16", 0x2: "F32x16x16BF16", 0x3: "F32x16x16BF8BF8",
           0x4: "F32x16x16BF8FP8", 0x5: "F32x16x16F16", 0x6: "F32x16x16FP8BF8", 0x7: "F32x16x16FP8FP8",
           0x8: "I32x16x16I4", 0xc: "I32x16x16I8", 0xe: "I32x16x16IU8", 0xf: "I32x16x16UI8",
           0x10: "I32x16x32I4", 0x14: "SWMMA_F16", 0x1b: "SWMMA_FP8FP8"}
FMT = {0x0: "I4", 0x1: "U4", 0x2: "I8", 0x3: "U8", 0x4: "F16", 0x5: "BF16", 0x6: "F32", 0x7: "I32",
       0x8: "U32", 0x9: "BF8", 0xa: "FP8"}
CVT = {0x0: "FP8->F32", 0x1: "BF8->F32", 0x2: "F32->FP8", 0x3: "F32->BF8"}


def dump(path):
    r = subprocess.run([DXC, "-dumpbin", path], capture_output=True)
    raw = r.stdout
    if raw[:2] == b"\xff\xfe":
        return raw.decode("utf-16", "replace")
    try:
        return raw.decode("utf-8", "replace")
    except Exception:
        return raw.decode("utf-16", "replace")


def decode_text(txt):
    hits = []
    for m in re.finditer(r"\b(\d{9,10})\b", txt):
        v = int(m.group(1))
        if not 0x50000000 <= v < 0x60000000:
            continue
        op = v & 0xff
        phase = (v >> 24) & 3
        imm = (v >> 8) & 0xffff
        hits.append((op, phase, imm))
    return hits


def summarize(txt):
    s = collections.Counter()
    for op, phase, imm in decode_text(txt):
        name = OPCODES.get(op, f"op{op:02x}")
        detail = ""
        if op == 0x28 and phase == 1:
            detail = WMMA_OP.get(imm & 0x7f, f"wmma0x{imm & 0x7f:x}") + ("|SWMMA" if imm >> 15 else "")
        elif op in (0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e) and phase == 1 and imm:
            detail = f"{FMT.get(imm & 0xf, hex(imm & 0xf))}/{['A','B','Acc','?','?','?','?','?'][(imm >> 4) & 7] if (imm>>4)&7 < 3 else ((imm>>4)&7)}"
        elif op == 0x36:
            detail = CVT.get(imm & 0xff, hex(imm & 0xff)) + ("|sat" if imm >> 8 else "")
        elif op == 0x32 and phase == 1:
            detail = f"src={FMT.get(imm & 0xf, hex(imm & 0xf))}"
        s[(name, phase, detail)] += 1
    return s


def one(args):
    path, name = args
    try:
        txt = dump(path)
    except Exception as e:
        return name, {"error": str(e)}
    s = summarize(txt)
    # also record the raw text length and whether any magic appears
    return name, {"counts": {f"{a}|ph{b}|{c}": n for (a, b, c), n in sorted(s.items())}}


def main():
    d = sys.argv[1]
    files = sorted((os.path.join(d, f), f[:-5]) for f in os.listdir(d) if f.endswith(".dxil"))
    res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for name, r in ex.map(one, files):
            res[name] = r
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
    # summary: which shaders use which wmma ops
    tot = collections.Counter(); byshader = []
    for name, r in res.items():
        c = r.get("counts", {})
        if not c:
            continue
        byshader.append((name, c))
        for k, n in c.items():
            tot[k] += n
    print(f"{len(files)} shaders, {len(byshader)} with AMD intrinsics")
    for k, n in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"{n:6}  {k}")


if __name__ == "__main__":
    main()

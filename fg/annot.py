# annot.py <ll>: print the shader body with AGS magic calls decoded, annotateHandle lines dropped
import re, sys
OPS = {0x28:"MulAcc",0x29:"UavLoad",0x2a:"UavStore",0x2b:"GlobalLoad",0x2c:"GlobalStore",0x2d:"LdsLoad",0x2e:"LdsStore",
       0x2f:"ElemFill",0x30:"ElemExtract",0x31:"Length",0x32:"Copy",0x33:"Fill",0x34:"SparseIdxLoad",0x35:"ElemWise",0x36:"Float8Cvt"}
FMT = {0:"I4",1:"U4",2:"I8",3:"U8",4:"F16",5:"BF16",6:"F32",7:"I32",8:"U32",9:"BF8",10:"FP8"}
TYP = {0:"A",1:"B",2:"Acc"}
def dec(v):
    op, ph, imm = v & 0xff, (v >> 24) & 3, (v >> 8) & 0xffff
    s = f"{OPS.get(op, hex(op))}.ph{ph}"
    if imm: s += f"[imm={imm:#06x}"
    if imm and ph == 1 and op in (0x29,0x2a,0x2d,0x2e,0x2f,0x32,0x33,0x31,0x30,0x35):
        s += f" fmt={FMT.get(imm&15,imm&15)} typ={TYP.get((imm>>4)&7,(imm>>4)&7)} lay={(imm>>7)&1} hi={imm>>8:#x}"
    if imm: s += "]"
    return s
ATOM = re.compile(r"(%\S+) = call i32 @dx\.op\.atomicCompareExchange\.i32\(i32 79, %dx\.types\.Handle %\S+, i32 (\d+), i32 undef, i32 undef, i32 ([^,]+), i32 ([^)]+)\)")
body = False
for l in open(sys.argv[1], encoding="utf-8"):
    if l.startswith("define"): body = True
    if not body: continue
    if "annotateHandle(" in l: continue
    m = ATOM.search(l)
    if m and 0x50000000 <= int(m.group(2)) < 0x60000000:
        print(f"  {m.group(1)} = {dec(int(m.group(2)))}({m.group(3)}, {m.group(4)})"); continue
    l = re.sub(r"\s*;.*$", "", l.rstrip())
    if l: print(l)

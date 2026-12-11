# xref.py <dll> <string|0xVA>... : find RIP-relative references to strings / addresses in .text
import sys, capstone, pefile
pe = pefile.PE(sys.argv[1], fast_load=True)
base = pe.OPTIONAL_HEADER.ImageBase
text = next(s for s in pe.sections if s.Name.startswith(b'.text'))
code = text.get_data(); tva = base + text.VirtualAddress
data = open(sys.argv[1], 'rb').read()
targets = {}
for a in sys.argv[2:]:
    if a.startswith('0x'): targets[int(a, 16)] = a
    else:
        o = data.find(a.encode() + b'\0')
        if o < 0: o = data.find(a.encode('utf-16le') + b'\0\0')
        targets[pe.get_rva_from_offset(o) + base] = a
md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64); md.detail = True; md.skipdata = True
for ins in md.disasm(code, tva):
    for op in ins.operands if ins.id else []:
        if op.type == capstone.x86.X86_OP_MEM and op.mem.base == capstone.x86.X86_REG_RIP:
            t = ins.address + ins.size + op.mem.disp
            if t in targets: print(f"{ins.address:#x}: {ins.mnemonic} {ins.op_str}   -> {targets[t]}")

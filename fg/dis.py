# dis.py <dll> <va> [n]: disassemble the function (from .pdata) containing va
import sys, struct, capstone, pefile
pe = pefile.PE(sys.argv[1], fast_load=True); base = pe.OPTIONAL_HEADER.ImageBase
data = pe.__data__
va = int(sys.argv[2], 16); rva = va - base
pd = next(s for s in pe.sections if s.Name.startswith(b'.pdata'))
pdd = pd.get_data()
fn = None
for i in range(0, len(pdd) - 11, 12):
    b, e, u = struct.unpack_from('<III', pdd, i)
    if b <= rva < e: fn = (b, e); break
if not fn or '--raw' in sys.argv: fn = (rva, rva + int(sys.argv[4], 16) if len(sys.argv) > 4 else rva + 0x200)
off = pe.get_offset_from_rva(fn[0])
code = bytes(data[off: off + fn[1] - fn[0]])
md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
strs = {}
print(f"function {base+fn[0]:#x}-{base+fn[1]:#x}")
for ins in md.disasm(code, base + fn[0]):
    extra = ''
    if 'rip +' in ins.op_str:
        try:
            d = int(ins.op_str.split('rip + ')[1].split(']')[0], 16); t = ins.address + ins.size + d
            o = pe.get_offset_from_rva(t - base); s = bytes(data[o:o+48])
            if all(32 <= c < 127 for c in s[:4]): extra = '  ; "' + s.split(b'\0')[0].decode('latin-1') + '"'
            else: extra = f'  ; {t:#x}'
        except Exception: pass
    print(f"{ins.address:#x}: {ins.mnemonic:6} {ins.op_str}{extra}")

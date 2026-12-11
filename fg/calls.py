import sys, capstone, pefile
pe = pefile.PE(sys.argv[1], fast_load=True); base = pe.OPTIONAL_HEADER.ImageBase
t = next(s for s in pe.sections if s.Name.startswith(b'.text'))
md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64); md.skipdata = True
tg = {int(a, 16) for a in sys.argv[2:]}
for ins in md.disasm(t.get_data(), base + t.VirtualAddress):
    if ins.mnemonic in ('call', 'jmp') and ins.op_str.startswith('0x') and int(ins.op_str, 16) in tg:
        print(f"{ins.address:#x}: {ins.mnemonic} {ins.op_str}")

# rtti.py <dll> <mangled-substr>: find vtables for classes via RTTI complete object locators
import sys, struct, pefile
pe = pefile.PE(sys.argv[1], fast_load=True); base = pe.OPTIONAL_HEADER.ImageBase; d = pe.__data__
rd = next(s for s in pe.sections if s.Name.startswith(b'.rdata'))
rdata = rd.get_data(); rva0 = rd.VirtualAddress
for pat in sys.argv[2:]:
    o = d.find(pat.encode())
    td_rva = pe.get_rva_from_offset(o) - 0x10  # TypeDescriptor: vftable ptr, spare, name
    # COL: sig(1), offset, cdOffset, pTypeDescriptor(rva), pClassDescriptor, pSelf
    i = 0
    while True:
        i = rdata.find(struct.pack('<I', td_rva), i)
        if i < 0: break
        col = i - 12
        sig, offs, cdo, tdr, cdr, selfr = struct.unpack_from('<IIIIII', rdata, col)
        if sig == 1 and selfr == rva0 + col:
            colva = base + rva0 + col
            j = rdata.find(struct.pack('<Q', colva))
            while j >= 0:
                vt = base + rva0 + j + 8
                ents = [struct.unpack_from('<Q', rdata, j + 8 + 8 * k)[0] for k in range(16)]
                n = next((k for k, e in enumerate(ents) if not (base + 0x1000 <= e < base + 0x116000)), 16)
                print(f"{pat} offs={offs:#x} vtable={vt:#x} :", ' '.join(f"{e:#x}" for e in ents[:n]))
                j = rdata.find(struct.pack('<Q', colva), j + 8)
        i += 4

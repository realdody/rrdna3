#!/usr/bin/env python3
# dxilasm.py <in.ll> <out.dxil> [dxcompiler.dll]
#
# Assembles LLVM IR text (as printed by "dxc -dumpbin") into a DXIL container and has the DXC
# validator check and (re)sign it, using IDxcAssembler / IDxcValidator through ctypes. This is
# the Python/Windows equivalent of tools/dxilasm.cpp (which needs libdxcompiler.so).
import ctypes
import os
import sys
from ctypes import POINTER, byref, c_char, c_int32, c_uint32, c_void_p, c_ubyte, c_ushort

DLL = sys.argv[3] if len(sys.argv) > 3 else r"C:\VulkanSDK\1.4.350.0\Bin\dxcompiler.dll"


class GUID(ctypes.Structure):
    _fields_ = [("data1", c_uint32), ("data2", c_ushort), ("data3", c_ushort),
                ("data4", c_ubyte * 8)]


def make_guid(s):
    parts = s.split("-")
    g = GUID()
    g.data1 = int(parts[0], 16)
    g.data2 = int(parts[1], 16)
    g.data3 = int(parts[2], 16)
    rest = bytes.fromhex(parts[3] + parts[4])
    for i in range(8):
        g.data4[i] = rest[i]
    return g


CLSID_DxcLibrary = make_guid("6245d6af-66e0-48fd-80b4-4d271796748c")
CLSID_DxcAssembler = make_guid("d728db68-f903-4f80-94cd-dccf76ec7151")
CLSID_DxcValidator = make_guid("8ca3e215-f728-4cf3-8cdd-88af917587a1")
IID_IDxcUtils = make_guid("4605C4CB-2019-492A-ADA4-65F20BB7D67F")
IID_IDxcAssembler = make_guid("091f7a26-1c1f-4948-904b-e6e3a8a771d5")
IID_IDxcValidator = make_guid("A6E82BD2-1FD7-4826-9811-2857E797F49A")
IID_IDxcBlob = make_guid("8BA5FB08-5195-40e2-AC58-0D989C3A0102")
IID_IDxcBlobEncoding = make_guid("7241d424-2646-4191-97c0-98e96e42fc68")
IID_IDxcOperationResult = make_guid("CEDB484A-D4E9-445A-B991-CA21CA157DC2")

DXC_CP_UTF8 = 65001
DxcValidatorFlags_InPlaceEdit = 1

dxc = ctypes.WinDLL(DLL)
dxc.DxcCreateInstance.restype = ctypes.c_long
dxc.DxcCreateInstance.argtypes = [POINTER(GUID), POINTER(GUID), POINTER(c_void_p)]


def create(clsid, iid):
    p = c_void_p()
    hr = dxc.DxcCreateInstance(byref(clsid), byref(iid), byref(p))
    if hr < 0 or not p.value:
        raise RuntimeError(f"DxcCreateInstance failed: 0x{hr & 0xFFFFFFFF:08x}")
    return p


def vtbl_fn(p, index, restype, *argtypes):
    vtbl = ctypes.cast(p, POINTER(POINTER(c_void_p)))[0]
    fn = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[index])
    return fn


def release(p):
    try:
        vtbl_fn(p, 2, ctypes.c_ulong)(p)
    except Exception:
        pass


def blob_bytes(p):
    ptr = vtbl_fn(p, 3, c_void_p)(p)
    size = vtbl_fn(p, 4, ctypes.c_size_t)(p)
    return ctypes.string_at(ptr, size)


def result_blob(res):
    status = c_int32()
    vtbl_fn(res, 3, ctypes.c_long, POINTER(c_int32))(res, byref(status))
    err = c_void_p()
    vtbl_fn(res, 5, ctypes.c_long, POINTER(c_void_p))(res, byref(err))
    err_text = b""
    if err.value:
        try:
            err_text = blob_bytes(err)
        finally:
            release(err)
    if status.value < 0:
        raise RuntimeError(f"operation failed: 0x{status.value & 0xFFFFFFFF:08x}\n"
                           f"{err_text.decode('utf-8', 'replace')}")
    out = c_void_p()
    vtbl_fn(res, 4, ctypes.c_long, POINTER(c_void_p))(res, byref(out))
    return out, err_text


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src, "rb").read()
    if not text:
        print(f"cannot read {src}")
        return 2

    utils = create(CLSID_DxcLibrary, IID_IDxcUtils)
    assembler = create(CLSID_DxcAssembler, IID_IDxcAssembler)
    validator = create(CLSID_DxcValidator, IID_IDxcValidator)

    buf = ctypes.create_string_buffer(text, len(text))
    blob = c_void_p()
    hr = vtbl_fn(utils, 6, ctypes.c_long, c_void_p, c_uint32, c_uint32,
                 POINTER(c_void_p))(utils, ctypes.cast(buf, c_void_p), len(text),
                                    DXC_CP_UTF8, byref(blob))
    if hr < 0:
        raise RuntimeError(f"CreateBlob failed: 0x{hr & 0xFFFFFFFF:08x}")

    res = c_void_p()
    hr = vtbl_fn(assembler, 3, ctypes.c_long, c_void_p, POINTER(c_void_p))(assembler, blob, byref(res))
    if hr < 0:
        raise RuntimeError(f"AssembleToContainer call failed: 0x{hr & 0xFFFFFFFF:08x}")
    container, _ = result_blob(res)
    release(res)
    print(f"assembled: {blob_bytes(container).__len__()} bytes")

    vres = c_void_p()
    hr = vtbl_fn(validator, 3, ctypes.c_long, c_void_p, c_uint32, POINTER(c_void_p))(
        validator, container, DxcValidatorFlags_InPlaceEdit, byref(vres))
    if hr < 0:
        raise RuntimeError(f"Validate call failed: 0x{hr & 0xFFFFFFFF:08x}")
    validated, err_text = result_blob(vres)
    release(vres)
    if err_text:
        print(err_text.decode("utf-8", "replace"), file=sys.stderr)

    data = blob_bytes(validated)
    with open(dst, "wb") as f:
        f.write(data)
    print(f"wrote {dst} ({len(data)} bytes)")
    release(utils)
    release(assembler)
    release(validator)
    release(container)
    release(validated)
    return 0


if __name__ == "__main__":
    sys.exit(main())

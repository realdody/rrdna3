// d3d12hook.h - minimal vtable hooking for D3D12 devices and command lists.
//
// D3D12 objects of one implementation share a vtable, so swapping an entry intercepts the method
// for every instance (e.g. all ID3D12GraphicsCommandLists). Hooks are installed once per vtable.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>

// ID3D12Device vtable slots
enum : int { DEV_CreateComputePipelineState = 11, DEV_CreateRootSignature = 16, DEV_CreatePipelineState = 47 };
// ID3D12GraphicsCommandList vtable slots
enum : int {
    CL_Close = 9, CL_Reset = 10, CL_Dispatch = 14, CL_CopyBufferRegion = 15, CL_CopyTextureRegion = 16, CL_CopyResource = 17,
    CL_SetPipelineState = 25, CL_ResourceBarrier = 26, CL_SetDescriptorHeaps = 28, CL_SetComputeRootSignature = 29,
    CL_SetComputeRootDescriptorTable = 31, CL_SetComputeRoot32BitConstant = 33, CL_SetComputeRoot32BitConstants = 35,
    CL_SetComputeRootConstantBufferView = 37, CL_SetComputeRootShaderResourceView = 39,
    CL_SetComputeRootUnorderedAccessView = 41,
};

// Replace vtable[slot] of obj with fn; returns the original. Idempotent per (vtable, slot).
inline void* HookVtable(void* obj, int slot, void* fn)
{
    void** vt = *(void***)obj;
    if (vt[slot] == fn)
        return nullptr;
    DWORD old;
    VirtualProtect(&vt[slot], sizeof(void*), PAGE_EXECUTE_READWRITE, &old);
    void* orig = vt[slot];
    vt[slot] = fn;
    VirtualProtect(&vt[slot], sizeof(void*), old, &old);
    FlushInstructionCache(GetCurrentProcess(), &vt[slot], sizeof(void*));
    return orig;
}

// 16-byte DXBC container digest of a shader blob as hex (the hash the DLL's containers carry)
inline void DxbcHash(const void* code, size_t n, char out[33])
{
    out[0] = 0;
    if (!code || n < 20 || memcmp(code, "DXBC", 4))
        return;
    const unsigned char* p = (const unsigned char*)code + 4;
    for (int i = 0; i < 16; i++)
        sprintf_s(out + 2 * i, 3, "%02x", p[i]);
}

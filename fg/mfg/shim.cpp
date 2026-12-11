// shim.cpp - multi frame generation for the FSR 4.0.2 ML frame-generation provider.
//
// Built as amd_fidelityfx_framegeneration_dx12.dll; forwards the FFX API to the (RDNA3-patched)
// AMD DLL next to it, amd_fidelityfx_framegeneration_dx12_ml.dll, and adds:
//
//   ffxDispatch(ffxDispatchDescFrameGeneration{ numGeneratedFrames = N (2..4), outputs[0..N-1] })
//     -> outputs[k] = generated frame at time (k+1)/(N+1) between the previous and the current frame
//
// The ML network runs once per real frame (for t = 1/2, as AMD's provider does). Only the final
// compositor (mlfi_*_pass190) runs again per extra frame, as a variant that scales the network's
// flows to time t and tilts the blend weights toward the nearer frame ("shared optical flow").
// The variants are re-dispatched from a hook on the provider's own pass190 dispatch, so all of
// its bindings are live and the frame history has not been advanced yet. pass190 writes outputs[0]
// directly; each extra frame is rendered there and copied to its output.
//
// N == 1, other dispatch types, and non-ML providers pass straight through.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <cstdio>
#include <cstring>
#include <cstdarg>
#include <mutex>
#include <map>
#include "../ffxapi/ffx_api.h"
#include "../ffxapi/ffx_api_dx12.h"
#include "../ffxapi/ffx_framegeneration.h"
#include "d3d12hook.h"
#include "variants.h"

// ------------------------------------------------------------------------------------------- real DLL
static HMODULE g_real;
static PfnFfxCreateContext r_create;
static PfnFfxDestroyContext r_destroy;
static PfnFfxConfigure r_configure;
static PfnFfxQuery r_query;
static PfnFfxDispatch r_dispatch;
static std::once_flag g_load_once;

static void mfg_log(const char* fmt, ...)
{
    static bool on = GetEnvironmentVariableA("FFX_MFG_LOG", nullptr, 0) > 0;
    if (!on)
        return;
    char buf[512];
    va_list a;
    va_start(a, fmt);
    vsnprintf(buf, sizeof(buf), fmt, a);
    va_end(a);
    OutputDebugStringA(buf);
    fputs(buf, stderr);
}

static bool load_real()
{
    std::call_once(g_load_once, []
    {
        HMODULE self = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR)&load_real, &self);
        wchar_t path[MAX_PATH];
        DWORD n = GetModuleFileNameW(self, path, MAX_PATH);
        while (n && path[n - 1] != L'\\' && path[n - 1] != L'/')
            n--;
        path[n] = 0;
        wcscat_s(path, L"amd_fidelityfx_framegeneration_dx12_ml.dll");
        g_real = LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!g_real)
            return;
        r_create = (PfnFfxCreateContext)GetProcAddress(g_real, "ffxCreateContext");
        r_destroy = (PfnFfxDestroyContext)GetProcAddress(g_real, "ffxDestroyContext");
        r_configure = (PfnFfxConfigure)GetProcAddress(g_real, "ffxConfigure");
        r_query = (PfnFfxQuery)GetProcAddress(g_real, "ffxQuery");
        r_dispatch = (PfnFfxDispatch)GetProcAddress(g_real, "ffxDispatch");
    });
    return r_create && r_destroy && r_configure && r_query && r_dispatch;
}

// ------------------------------------------------------------------------------------------- hooks
typedef HRESULT(STDMETHODCALLTYPE* PFN_CCPS)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
typedef void(STDMETHODCALLTYPE* PFN_SPS)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
typedef void(STDMETHODCALLTYPE* PFN_DISP)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
static PFN_CCPS o_CCPS;
static PFN_SPS o_SPS;
static PFN_DISP o_DISP;

static std::mutex g_mx;
struct Pass190Pso
{
    ID3D12PipelineState* variant[sizeof(PASS190_VARIANTS) / sizeof(PASS190_VARIANTS[0])] = {};
};
static std::map<ID3D12PipelineState*, Pass190Pso> g_pass190;   // AMD pass190 PSO -> our variants

static HRESULT STDMETHODCALLTYPE h_CCPS(ID3D12Device* dev, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void** out)
{
    HRESULT hr = o_CCPS(dev, desc, iid, out);
    if (FAILED(hr) || !out || !*out || !desc)
        return hr;
    char h[33];
    DxbcHash(desc->CS.pShaderBytecode, desc->CS.BytecodeLength, h);
    int model = !strcmp(h, PASS190_HASH[0]) ? 0 : !strcmp(h, PASS190_HASH[1]) ? 1 : -1;
    if (model < 0)
        return hr;
    // build the time variants with AMD's root signature
    Pass190Pso p;
    int made = 0;
    for (size_t i = 0; i < sizeof(PASS190_VARIANTS) / sizeof(PASS190_VARIANTS[0]); i++)
    {
        if (PASS190_VARIANTS[i].model != model)
            continue;
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = *desc;
        d.CS = {PASS190_VARIANTS[i].data, PASS190_VARIANTS[i].size};
        d.CachedPSO = {};
        if (SUCCEEDED(o_CCPS(dev, &d, IID_PPV_ARGS(&p.variant[i]))))
            made++;
    }
    mfg_log("[ffx-mfg] pass190 (%s) pipeline %p: %d time variants\n", model ? "8k" : "4k", *out, made);
    std::lock_guard<std::mutex> lk(g_mx);
    g_pass190[(ID3D12PipelineState*)*out] = p;
    return hr;
}

// The current request: set by ffxDispatch on this thread while the provider records.
struct Request
{
    DWORD thread = 0;
    uint32_t n = 0;
    FfxApiResource outputs[4] = {};
    bool done = false;
};
static Request g_req;
static thread_local ID3D12PipelineState* t_pso;     // last PSO set on this thread (only tracked during a request)
static thread_local ID3D12GraphicsCommandList* t_pso_cl;

static D3D12_RESOURCE_STATES d3d_state(uint32_t s)
{
    switch (s)
    {
    case FFX_API_RESOURCE_STATE_UNORDERED_ACCESS: return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    case FFX_API_RESOURCE_STATE_COMPUTE_READ: return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    case FFX_API_RESOURCE_STATE_PIXEL_READ: return D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    case FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ: return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    case FFX_API_RESOURCE_STATE_COPY_SRC: return D3D12_RESOURCE_STATE_COPY_SOURCE;
    case FFX_API_RESOURCE_STATE_COPY_DEST: return D3D12_RESOURCE_STATE_COPY_DEST;
    case FFX_API_RESOURCE_STATE_GENERIC_READ: return D3D12_RESOURCE_STATE_GENERIC_READ;
    case FFX_API_RESOURCE_STATE_RENDER_TARGET: return D3D12_RESOURCE_STATE_RENDER_TARGET;
    default: return D3D12_RESOURCE_STATE_COMMON;   // COMMON, PRESENT
    }
}

static void transition(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
{
    if (a == b)
        return;
    D3D12_RESOURCE_BARRIER br{};
    br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    br.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
    cl->ResourceBarrier(1, &br);
}

// outputs[0] (UAV, just written by pass190) -> outputs[k] (in its caller-declared state)
static void copy_out(ID3D12GraphicsCommandList* cl, int k)
{
    ID3D12Resource* src = (ID3D12Resource*)g_req.outputs[0].resource;
    ID3D12Resource* dst = (ID3D12Resource*)g_req.outputs[k].resource;
    D3D12_RESOURCE_STATES ds = d3d_state(g_req.outputs[k].state);
    transition(cl, src, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(cl, dst, ds, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION d{dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}, s{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    d.SubresourceIndex = s.SubresourceIndex = 0;
    cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
    transition(cl, dst, D3D12_RESOURCE_STATE_COPY_DEST, ds);
    transition(cl, src, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

static ID3D12PipelineState* variant_for(const Pass190Pso& p, uint32_t num, uint32_t den)
{
    for (size_t i = 0; i < sizeof(PASS190_VARIANTS) / sizeof(PASS190_VARIANTS[0]); i++)
        if (p.variant[i] && (uint32_t)PASS190_VARIANTS[i].num * den == num * (uint32_t)PASS190_VARIANTS[i].den)
            return p.variant[i];
    return nullptr;
}

static void STDMETHODCALLTYPE h_SPS(ID3D12GraphicsCommandList* cl, ID3D12PipelineState* pso)
{
    if (g_req.thread == GetCurrentThreadId())
    {
        t_pso = pso;
        t_pso_cl = cl;
    }
    o_SPS(cl, pso);
}

static void STDMETHODCALLTYPE h_DISP(ID3D12GraphicsCommandList* cl, UINT x, UINT y, UINT z)
{
    o_DISP(cl, x, y, z);
    if (g_req.thread != GetCurrentThreadId() || g_req.done || t_pso_cl != cl || !t_pso)
        return;
    Pass190Pso p;
    {
        std::lock_guard<std::mutex> lk(g_mx);
        auto it = g_pass190.find(t_pso);
        if (it == g_pass190.end())
            return;
        p = it->second;
    }
    ID3D12PipelineState* amd = t_pso;
    const uint32_t n = g_req.n, den = n + 1;
    // outputs[0] holds t = 1/2 now. Frame k is at time (k+1)/(n+1).
    D3D12_RESOURCE_BARRIER uav{};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = (ID3D12Resource*)g_req.outputs[0].resource;
    const int mid = (den % 2 == 0) ? (int)den / 2 - 1 : -1;   // index of t = 1/2, if n is odd
    if (mid > 0)
        copy_out(cl, mid);   // the provider's own t = 1/2 frame, before outputs[0] is reused
    for (int k = (int)n - 1; k >= 0; k--)
    {
        if (k == mid)
            continue;
        ID3D12PipelineState* v = variant_for(p, k + 1, den);
        if (!v)
            continue;
        cl->ResourceBarrier(1, &uav);
        o_SPS(cl, v);
        o_DISP(cl, x, y, z);
        if (k)
            copy_out(cl, k);
    }
    o_SPS(cl, amd);
    g_req.done = true;
}

static void install_device_hooks(ID3D12Device* dev)
{
    static std::once_flag once;
    std::call_once(once, [dev] { o_CCPS = (PFN_CCPS)HookVtable(dev, DEV_CreateComputePipelineState, (void*)h_CCPS); });
}

static void install_list_hooks(ID3D12GraphicsCommandList* cl)
{
    static std::once_flag once;
    std::call_once(once, [cl]
    {
        o_SPS = (PFN_SPS)HookVtable(cl, CL_SetPipelineState, (void*)h_SPS);
        o_DISP = (PFN_DISP)HookVtable(cl, CL_Dispatch, (void*)h_DISP);
    });
}

template <class T> static T* find_desc(ffxApiHeader* h, uint64_t type)
{
    for (; h; h = h->pNext)
        if (h->type == type)
            return (T*)h;
    return nullptr;
}

// ------------------------------------------------------------------------------------------- exports
extern "C" {

FFX_API_ENTRY ffxReturnCode_t ffxCreateContext(ffxContext* context, ffxCreateContextDescHeader* desc, const ffxAllocationCallbacks* memCb)
{
    if (!load_real())
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    if (auto be = find_desc<ffxCreateBackendDX12Desc>(desc, FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12); be && be->device)
        install_device_hooks(be->device);
    return r_create(context, desc, memCb);
}

FFX_API_ENTRY ffxReturnCode_t ffxDestroyContext(ffxContext* context, const ffxAllocationCallbacks* memCb)
{
    return load_real() ? r_destroy(context, memCb) : FFX_API_RETURN_ERROR_RUNTIME_ERROR;
}

FFX_API_ENTRY ffxReturnCode_t ffxConfigure(ffxContext* context, const ffxConfigureDescHeader* desc)
{
    return load_real() ? r_configure(context, desc) : FFX_API_RETURN_ERROR_RUNTIME_ERROR;
}

FFX_API_ENTRY ffxReturnCode_t ffxQuery(ffxContext* context, ffxQueryDescHeader* desc)
{
    return load_real() ? r_query(context, desc) : FFX_API_RETURN_ERROR_RUNTIME_ERROR;
}

FFX_API_ENTRY ffxReturnCode_t ffxDispatch(ffxContext* context, const ffxDispatchDescHeader* desc)
{
    if (!load_real())
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    if (!desc || desc->type != FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION)
        return r_dispatch(context, desc);
    auto* fg = (const ffxDispatchDescFrameGeneration*)desc;
    if (fg->numGeneratedFrames <= 1 || fg->numGeneratedFrames > 4 || !fg->commandList)
        return r_dispatch(context, desc);

    install_list_hooks((ID3D12GraphicsCommandList*)fg->commandList);
    ffxDispatchDescFrameGeneration one = *fg;
    one.numGeneratedFrames = 1;
    g_req = {};
    g_req.n = fg->numGeneratedFrames;
    memcpy(g_req.outputs, fg->outputs, sizeof(g_req.outputs));
    t_pso = nullptr;
    t_pso_cl = nullptr;
    g_req.thread = GetCurrentThreadId();
    ffxReturnCode_t rc = r_dispatch(context, &one.header);
    bool done = g_req.done;
    g_req.thread = 0;
    if (rc == FFX_API_RETURN_OK && !done)
    {
        // not the ML provider (or it skipped generation): duplicate the one frame it made
        static bool warned = false;
        if (!warned)
            mfg_log("[ffx-mfg] provider did not run the ML compositor; duplicating its frame\n"), warned = true;
        auto* cl = (ID3D12GraphicsCommandList*)fg->commandList;
        D3D12_RESOURCE_STATES s0 = d3d_state(fg->outputs[0].state);
        for (uint32_t k = 1; k < fg->numGeneratedFrames; k++)
        {
            transition(cl, (ID3D12Resource*)fg->outputs[0].resource, s0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            g_req.outputs[0] = fg->outputs[0];
            copy_out(cl, (int)k);
            transition(cl, (ID3D12Resource*)fg->outputs[0].resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, s0);
        }
    }
    return rc;
}

}  // extern "C"

// Capability probe for callers (OptiScaler): frames one ffxDispatch can generate.
extern "C" __declspec(dllexport) uint32_t ffxMfgMaxGeneratedFrames() { return 4; }

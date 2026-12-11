// dlssg_fsr4.cpp - nvngx_dlssg replacement running FSR 4.0.2 ML frame generation, with multi frame generation
// (up to 6x) from one network run per real frame ("shared optical flow").
//
// Loaded by OptiScaler as a custom DLSSG (custom/<name>/dlssg/nvngx_dlssg.dll). Next to it:
//   amd_fidelityfx_framegeneration_dx12_ml.dll   AMD's FG DLL 4.0.2, patched for RDNA3 (rrdna3/fg)
//
// Per real frame (DLSSG.MultiFrameIndex 1) the FFX ML provider runs once: prepare + one frame-generation dispatch.
// A hook on the provider's final compositor (mlfi_*_pass190) re-dispatches it as time-t variants (built by
// rrdna3/fg/mfg/make_pass190.py) for every generated frame of the set, right after AMD's own t = 1/2 dispatch, while
// all of its bindings are live. Every frame lands in a texture of ours; each DLSSG evaluate copies its frame out.
//
// DX12 only. Free software (GPLv3).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "NGX.h"
#include "../ffxapi/ffx_api.h"
#include "../ffxapi/ffx_api_dx12.h"
#include "../ffxapi/ffx_framegeneration.h"
#include "../mfg/d3d12hook.h"
#include "../mfg/variants.h"

using Microsoft::WRL::ComPtr;

#define NGX_EXPORT extern "C" __declspec(dllexport)

static constexpr uint32_t MaxFrames = 5;   // generated frames per real frame, 6x
static constexpr size_t VariantCount = sizeof(PASS190_VARIANTS) / sizeof(PASS190_VARIANTS[0]);

// ----------------------------------------------------------------------------------------------- logging
static std::mutex g_logMx;
static FILE* g_log;

static std::wstring ModuleDir()
{
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&ModuleDir, &self);
    wchar_t path[MAX_PATH];
    DWORD n = GetModuleFileNameW(self, path, MAX_PATH);
    while (n && path[n - 1] != L'\\' && path[n - 1] != L'/')
        n--;
    return std::wstring(path, n);
}

static void Log(const char* fmt, ...)
{
    std::lock_guard<std::mutex> lk(g_logMx);
    if (!g_log)
    {
        _wfopen_s(&g_log, (ModuleDir() + L"dlssg_fsr4_mfg.log").c_str(), L"w");
        if (!g_log)
            return;
    }
    SYSTEMTIME t;
    GetLocalTime(&t);
    fprintf(g_log, "[%02d:%02d:%02d.%03d] ", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
    va_list a;
    va_start(a, fmt);
    vfprintf(g_log, fmt, a);
    va_end(a);
    fputc('\n', g_log);
    fflush(g_log);
}

// ----------------------------------------------------------------------------------------------- FFX DLL
static struct
{
    HMODULE dll;
    PfnFfxCreateContext create;
    PfnFfxDestroyContext destroy;
    PfnFfxConfigure configure;
    PfnFfxQuery query;
    PfnFfxDispatch dispatch;
} ffx;

static bool LoadFfx()
{
    static std::once_flag once;
    std::call_once(once, []
    {
        auto path = ModuleDir() + L"amd_fidelityfx_framegeneration_dx12_ml.dll";
        ffx.dll = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!ffx.dll)
        {
            Log("Can't load %ls: error %lu", path.c_str(), GetLastError());
            return;
        }
        ffx.create = (PfnFfxCreateContext)GetProcAddress(ffx.dll, "ffxCreateContext");
        ffx.destroy = (PfnFfxDestroyContext)GetProcAddress(ffx.dll, "ffxDestroyContext");
        ffx.configure = (PfnFfxConfigure)GetProcAddress(ffx.dll, "ffxConfigure");
        ffx.query = (PfnFfxQuery)GetProcAddress(ffx.dll, "ffxQuery");
        ffx.dispatch = (PfnFfxDispatch)GetProcAddress(ffx.dll, "ffxDispatch");
        Log("Loaded %ls", path.c_str());
    });
    return ffx.create && ffx.destroy && ffx.configure && ffx.query && ffx.dispatch;
}

static void FfxMessage(uint32_t type, const wchar_t* message)
{
    Log("FFX %s: %ls", type == FFX_API_MESSAGE_TYPE_ERROR ? "error" : "warning", message);
}

// ----------------------------------------------------------------------------------------------- MFG hooks
typedef HRESULT(STDMETHODCALLTYPE* PFN_CCPS)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
typedef void(STDMETHODCALLTYPE* PFN_SPS)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
typedef void(STDMETHODCALLTYPE* PFN_DISP)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
static PFN_CCPS o_CCPS;
static PFN_SPS o_SPS;
static PFN_DISP o_DISP;

struct Variants
{
    ComPtr<ID3D12PipelineState> pso[VariantCount];
};
static std::mutex g_psoMx;
static std::map<ID3D12PipelineState*, Variants> g_pass190;   // AMD's pass190 PSO -> our time variants

static HRESULT STDMETHODCALLTYPE Hook_CreateComputePipelineState(ID3D12Device* dev, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                                                  REFIID iid, void** out)
{
    HRESULT hr = o_CCPS(dev, desc, iid, out);
    if (FAILED(hr) || !out || !*out || !desc)
        return hr;
    char hash[33];
    DxbcHash(desc->CS.pShaderBytecode, desc->CS.BytecodeLength, hash);
    int model = !strcmp(hash, PASS190_HASH[0]) ? 0 : !strcmp(hash, PASS190_HASH[1]) ? 1 : -1;
    if (model < 0)
        return hr;
    Variants v;
    int made = 0;
    for (size_t i = 0; i < VariantCount; i++)
    {
        if (PASS190_VARIANTS[i].model != model)
            continue;
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = *desc;
        d.CS = {PASS190_VARIANTS[i].data, PASS190_VARIANTS[i].size};
        d.CachedPSO = {};
        if (SUCCEEDED(o_CCPS(dev, &d, IID_PPV_ARGS(&v.pso[i]))))
            made++;
    }
    Log("ML compositor (%s model): %d time variants", model ? "8k" : "4k", made);
    std::lock_guard<std::mutex> lk(g_psoMx);
    g_pass190[(ID3D12PipelineState*)*out] = v;
    return hr;
}

// The set being generated, valid on the generating thread during our ffxDispatch
struct Generation
{
    std::atomic<DWORD> thread{0};
    uint32_t count = 0;
    ID3D12Resource* work = nullptr;               // the provider's output, UAV
    ID3D12Resource* frames[MaxFrames] = {};       // ours, COPY_SOURCE at rest
    bool done = false;
};
static Generation g_gen;
static thread_local ID3D12PipelineState* t_pso;
static thread_local ID3D12GraphicsCommandList* t_psoList;

static void Transition(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
{
    if (a == b || !r)
        return;
    D3D12_RESOURCE_BARRIER br{};
    br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    br.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
    cl->ResourceBarrier(1, &br);
}

// Whole subresource 0 copy with the states around it
static void CopyTex(ID3D12GraphicsCommandList* cl, ID3D12Resource* dst, D3D12_RESOURCE_STATES dstState, ID3D12Resource* src,
                    D3D12_RESOURCE_STATES srcState)
{
    Transition(cl, dst, dstState, D3D12_RESOURCE_STATE_COPY_DEST);
    Transition(cl, src, srcState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION d{dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}, s{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    d.SubresourceIndex = s.SubresourceIndex = 0;
    cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
    Transition(cl, dst, D3D12_RESOURCE_STATE_COPY_DEST, dstState);
    Transition(cl, src, D3D12_RESOURCE_STATE_COPY_SOURCE, srcState);
}

static ID3D12PipelineState* VariantFor(const Variants& v, uint32_t num, uint32_t den)
{
    for (size_t i = 0; i < VariantCount; i++)
        if (v.pso[i] && (uint32_t)PASS190_VARIANTS[i].num * den == num * (uint32_t)PASS190_VARIANTS[i].den)
            return v.pso[i].Get();
    return nullptr;
}

static void STDMETHODCALLTYPE Hook_SetPipelineState(ID3D12GraphicsCommandList* cl, ID3D12PipelineState* pso)
{
    if (g_gen.thread.load(std::memory_order_relaxed) == GetCurrentThreadId())
    {
        t_pso = pso;
        t_psoList = cl;
    }
    o_SPS(cl, pso);
}

static void STDMETHODCALLTYPE Hook_Dispatch(ID3D12GraphicsCommandList* cl, UINT x, UINT y, UINT z)
{
    o_DISP(cl, x, y, z);
    if (g_gen.thread.load(std::memory_order_relaxed) != GetCurrentThreadId() || g_gen.done || t_psoList != cl || !t_pso)
        return;
    Variants v;
    {
        std::lock_guard<std::mutex> lk(g_psoMx);
        auto it = g_pass190.find(t_pso);
        if (it == g_pass190.end())
            return;
        v = it->second;
    }
    // work holds AMD's t = 1/2 frame. Frame k of n is at time (k + 1) / (n + 1).
    const uint32_t n = g_gen.count, den = n + 1;
    D3D12_RESOURCE_BARRIER uav{};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = g_gen.work;
    constexpr auto Rest = D3D12_RESOURCE_STATE_COPY_SOURCE;
    constexpr auto Work = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const int mid = den % 2 == 0 ? (int)den / 2 - 1 : -1;
    if (mid >= 0)
        CopyTex(cl, g_gen.frames[mid], Rest, g_gen.work, Work);
    for (int k = 0; k < (int)n; k++)
    {
        if (k == mid)
            continue;
        ID3D12PipelineState* pso = VariantFor(v, k + 1, den);
        if (!pso)
            continue;
        cl->ResourceBarrier(1, &uav);
        o_SPS(cl, pso);
        o_DISP(cl, x, y, z);
        CopyTex(cl, g_gen.frames[k], Rest, g_gen.work, Work);
    }
    o_SPS(cl, t_pso);
    g_gen.done = true;
}

static void HookDevice(ID3D12Device* dev)
{
    static std::once_flag once;
    std::call_once(once, [dev] { o_CCPS = (PFN_CCPS)HookVtable(dev, DEV_CreateComputePipelineState, (void*)Hook_CreateComputePipelineState); });
}

static void HookList(ID3D12GraphicsCommandList* cl)
{
    static std::once_flag once;
    std::call_once(once, [cl]
    {
        o_SPS = (PFN_SPS)HookVtable(cl, CL_SetPipelineState, (void*)Hook_SetPipelineState);
        o_DISP = (PFN_DISP)HookVtable(cl, CL_Dispatch, (void*)Hook_Dispatch);
    });
}

// ----------------------------------------------------------------------------------------------- helpers
static DXGI_FORMAT TypedFormat(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8X8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    default: return f;
    }
}

// Resources the GPU may still use are released a few real frames later
struct Graveyard
{
    struct Entry { uint64_t frame; std::shared_ptr<void> object; };
    std::mutex mx;
    std::deque<Entry> entries;
    std::atomic<uint64_t> frame{0};

    void Add(std::shared_ptr<void> o) { std::lock_guard<std::mutex> lk(mx); entries.push_back({frame.load(), std::move(o)}); }
    void Collect(bool all = false)
    {
        std::lock_guard<std::mutex> lk(mx);
        while (!entries.empty() && (all || entries.front().frame + 8 <= frame.load()))
            entries.pop_front();
    }
};
static Graveyard g_grave;

struct FfxContext
{
    ffxContext ctx = nullptr;
    ~FfxContext()
    {
        if (ctx)
            ffx.destroy(&ctx, nullptr);
    }
};

// States of the DLSSG resources at EvaluateFeature (what dlssg-to-fsr3 and OptiScaler assume)
constexpr auto BackbufferState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto OutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// ----------------------------------------------------------------------------------------------- frame generator
class FrameGenerator
{
public:
    explicit FrameGenerator(ID3D12Device* device) : device(device) {}
    ~FrameGenerator()
    {
        // The last frames can still be in flight
        g_grave.Add(std::move(context));
        for (auto& f : frames)
            g_grave.Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(f)));
        g_grave.Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(work)));
    }

    NGXResult Evaluate(ID3D12GraphicsCommandList* cl, const NGXParameter& params);

private:
    struct Settings
    {
        uint32_t width = 0, height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;       // output / work format
        DXGI_FORMAT backbufferFormat = DXGI_FORMAT_UNKNOWN;
        DXGI_FORMAT hudlessFormat = DXGI_FORMAT_UNKNOWN;
        uint32_t flags = 0;
        bool operator==(const Settings&) const = default;
    };

    bool Generate(ID3D12GraphicsCommandList* cl, const NGXParameter& params, uint32_t count);
    bool CreateContext();
    bool PrepareTextures();

    ComPtr<ID3D12Device> device;
    Settings settings;
    std::shared_ptr<FfxContext> context;
    bool createFailed = false;
    bool mlProvider = false;
    ComPtr<ID3D12Resource> work;
    ComPtr<ID3D12Resource> frames[MaxFrames];
    uint32_t generated = 0;     // frames of the current set in frames[]
    uint64_t frameId = 0;
    LARGE_INTEGER lastTime{};
};

bool FrameGenerator::CreateContext()
{
    uint64_t ids[16] = {};
    const char* names[16] = {};
    uint64_t count = 16;
    ffxQueryDescGetVersions q{};
    q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    q.device = device.Get();
    q.outputCount = &count;
    q.versionIds = ids;
    q.versionNames = names;
    if (ffx.query(nullptr, &q.header) != FFX_API_RETURN_OK || count == 0)
    {
        Log("No FFX frame generation provider for this device");
        return false;
    }
    int pick = 0;
    for (uint64_t i = 0; i < count; i++)
        if (names[i] && names[i][0] == '4')   // the ML provider, "4.0.2"
        {
            pick = (int)i;
            break;
        }
    mlProvider = names[pick] && names[pick][0] == '4';
    if (!mlProvider)
        Log("No ML frame generation provider (is the DLL the RDNA3 patched 4.0.2?), using %s: one generated frame, "
            "repeated for multi frame generation", names[pick] ? names[pick] : "?");

    ffxCreateBackendDX12Desc backend{};
    backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
    backend.device = device.Get();
    ffxOverrideVersion over{};
    over.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
    over.header.pNext = &backend.header;
    over.versionId = ids[pick];
    ffxCreateContextDescFrameGenerationVersion version{};
    version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
    version.header.pNext = &over.header;
    version.version = FFX_FRAMEGENERATION_VERSION;
    ffxCreateContextDescFrameGenerationHudless hudless{};
    ffxCreateContextDescFrameGeneration create{};
    create.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    create.header.pNext = &version.header;
    if (settings.hudlessFormat != DXGI_FORMAT_UNKNOWN && settings.hudlessFormat != settings.backbufferFormat)
    {
        hudless.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_HUDLESS;
        hudless.hudlessBackBufferFormat = ffxApiGetSurfaceFormatDX12(settings.hudlessFormat);
        hudless.header.pNext = create.header.pNext;
        create.header.pNext = &hudless.header;
    }
    create.flags = settings.flags;
    create.displaySize = {settings.width, settings.height};
    create.maxRenderSize = {settings.width, settings.height};
    create.backBufferFormat = ffxApiGetSurfaceFormatDX12(settings.backbufferFormat);

    HookDevice(device.Get());   // before the provider creates its pipelines

    auto newContext = std::make_shared<FfxContext>();
    ffxReturnCode_t rc = ffx.create(&newContext->ctx, &create.header, nullptr);
    if (rc != FFX_API_RETURN_OK)
    {
        newContext->ctx = nullptr;
        Log("ffxCreateContext (%s) failed: %u", names[pick] ? names[pick] : "?", rc);
        return false;
    }
    ffxConfigureDescGlobalDebug debug{};
    debug.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
    debug.debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_WARNINGS;
    debug.fpMessage = FfxMessage;
    ffx.configure(&newContext->ctx, &debug.header);

    Log("Frame generation context: %s, %ux%u, back buffer format %u, flags %X", names[pick] ? names[pick] : "?",
        settings.width, settings.height, (uint32_t)settings.backbufferFormat, settings.flags);
    context = std::move(newContext);
    return true;
}

bool FrameGenerator::PrepareTextures()
{
    auto make = [this](ComPtr<ID3D12Resource>& tex, bool uav, D3D12_RESOURCE_STATES state, const wchar_t* name)
    {
        if (tex)
        {
            auto d = tex->GetDesc();
            if (d.Width == settings.width && d.Height == settings.height && d.Format == settings.format)
                return true;
            g_grave.Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(tex)));
        }
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = settings.width;
        d.Height = settings.height;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = settings.format;
        d.SampleDesc.Count = 1;
        d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        HRESULT hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&tex));
        if (FAILED(hr))
        {
            Log("CreateCommittedResource %ux%u format %u failed: %08X", settings.width, settings.height,
                (uint32_t)settings.format, (uint32_t)hr);
            return false;
        }
        tex->SetName(name);
        return true;
    };
    if (!make(work, true, OutputState, L"dlssg-fsr4 work"))
        return false;
    for (auto& f : frames)
        if (!make(f, false, D3D12_RESOURCE_STATE_COPY_SOURCE, L"dlssg-fsr4 frame"))
            return false;
    return true;
}

template <class T> static T Get(const NGXParameter& p, const char* name, T fallback) { return p.GetOr<T>(name, fallback); }

bool FrameGenerator::Generate(ID3D12GraphicsCommandList* cl, const NGXParameter& params, uint32_t count)
{
    auto backbuffer = Get<ID3D12Resource*>(params, "DLSSG.Backbuffer", nullptr);
    auto output = Get<ID3D12Resource*>(params, "DLSSG.OutputInterpolated", nullptr);
    auto depth = Get<ID3D12Resource*>(params, "DLSSG.Depth", nullptr);
    auto mvecs = Get<ID3D12Resource*>(params, "DLSSG.MVecs", nullptr);
    auto hudless = Get<ID3D12Resource*>(params, "DLSSG.HUDLess", nullptr);
    if (!depth || !mvecs)
    {
        Log("Missing depth or motion vectors");
        return false;
    }

    const bool depthInverted = Get<uint32_t>(params, "DLSSG.DepthInverted", 0) != 0;
    const bool hdr = Get<uint32_t>(params, "DLSSG.ColorBuffersHDR", 0) != 0;

    // Camera, OptiScaler's way: CameraFOV in degrees or radians, a far plane of 0 or infinity is an infinite one
    float cameraNear = Get(params, "DLSSG.CameraNear", 0.0f);
    float cameraFar = Get(params, "DLSSG.CameraFar", 0.0f);
    float fov = Get(params, "DLSSG.CameraFOV", 0.0f);
    if (fov == 0.0f)
        fov = 90.0f;
    if (fov > 10.0f)
        fov *= 3.14159265f / 180.0f;
    bool infinite = false;
    if (cameraNear != 0.0f && (cameraFar == 0.0f || !std::isfinite(cameraFar)))
    {
        infinite = true;
        cameraFar = cameraNear + 1.0f;   // FFX needs far > near even then
    }

    Settings wanted;
    auto od = output->GetDesc();
    wanted.width = (uint32_t)od.Width;
    wanted.height = od.Height;
    wanted.format = TypedFormat(od.Format);
    wanted.backbufferFormat = TypedFormat(backbuffer->GetDesc().Format);
    wanted.hudlessFormat = hudless ? TypedFormat(hudless->GetDesc().Format) : DXGI_FORMAT_UNKNOWN;
    wanted.flags = (hdr ? FFX_FRAMEGENERATION_ENABLE_HIGH_DYNAMIC_RANGE : 0) |
                   (depthInverted ? FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED : 0) |
                   (infinite ? FFX_FRAMEGENERATION_ENABLE_DEPTH_INFINITE : 0) |
                   (Get<uint32_t>(params, "DLSSG.MvecJittered", 0) ? FFX_FRAMEGENERATION_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION : 0);
    const uint32_t mvW = Get<uint32_t>(params, "DLSSG.MVecsSubrectWidth", 0), mvH = Get<uint32_t>(params, "DLSSG.MVecsSubrectHeight", 0);
    if (mvW == wanted.width && mvH == wanted.height)
        wanted.flags |= FFX_FRAMEGENERATION_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS;

    if (!(wanted == settings))
    {
        settings = wanted;
        createFailed = false;
        if (context)
            g_grave.Add(std::move(context));
    }
    if (!context && !createFailed)
        createFailed = !CreateContext();
    if (!context || !PrepareTextures())
        return false;

    // Time between real frames for the provider
    LARGE_INTEGER now, freq;
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&freq);
    float deltaMs = lastTime.QuadPart ? (float)((now.QuadPart - lastTime.QuadPart) * 1000.0 / freq.QuadPart) : 16.67f;
    lastTime = now;
    deltaMs = std::clamp(deltaMs, 1.0f, 200.0f);

    const bool reset = Get<uint32_t>(params, "DLSSG.Reset", 0) != 0;
    frameId++;

    FfxApiRect2D rect{};
    rect.left = (int)Get<uint32_t>(params, "DLSSG.BackbufferSubrectBaseX", 0);
    rect.top = (int)Get<uint32_t>(params, "DLSSG.BackbufferSubrectBaseY", 0);
    rect.width = (int)Get<uint32_t>(params, "DLSSG.BackbufferSubrectWidth", 0);
    rect.height = (int)Get<uint32_t>(params, "DLSSG.BackbufferSubrectHeight", 0);
    if (rect.width <= 0 || rect.height <= 0)
        rect = {0, 0, (int)settings.width, (int)settings.height};

    ffxConfigureDescFrameGeneration config{};
    config.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
    config.frameGenerationEnabled = true;
    config.allowAsyncWorkloads = false;
    config.flags = FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY;
    config.generationRect = rect;
    config.frameID = frameId;
    const bool useHudless = hudless && settings.hudlessFormat != DXGI_FORMAT_UNKNOWN;
    if (useHudless)
        config.HUDLessColor = ffxApiGetResourceDX12(hudless, FFX_API_RESOURCE_STATE_COPY_DEST);
    if (ffx.configure(&context->ctx, &config.header) != FFX_API_RETURN_OK)
    {
        Log("ffxConfigure failed");
        return false;
    }

    ffxDispatchDescFrameGenerationPrepareV2 prepare{};
    prepare.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
    prepare.frameID = frameId;
    prepare.commandList = cl;
    prepare.renderSize = {Get<uint32_t>(params, "DLSSG.DepthSubrectWidth", 0), Get<uint32_t>(params, "DLSSG.DepthSubrectHeight", 0)};
    if (!prepare.renderSize.width || !prepare.renderSize.height)
    {
        auto dd = depth->GetDesc();
        prepare.renderSize = {(uint32_t)dd.Width, dd.Height};
    }
    prepare.jitterOffset = {Get(params, "DLSSG.JitterOffsetX", 0.0f), Get(params, "DLSSG.JitterOffsetY", 0.0f)};
    prepare.motionVectorScale = {Get(params, "DLSSG.MvecScaleX", 1.0f), Get(params, "DLSSG.MvecScaleY", 1.0f)};
    prepare.frameTimeDelta = deltaMs;
    prepare.reset = reset;
    prepare.cameraNear = cameraNear;
    prepare.cameraFar = cameraFar;
    prepare.cameraFovAngleVertical = fov;
    prepare.viewSpaceToMetersFactor = 1.0f;
    prepare.depth = ffxApiGetResourceDX12(depth, FFX_API_RESOURCE_STATE_COPY_DEST);
    prepare.motionVectors = ffxApiGetResourceDX12(mvecs, FFX_API_RESOURCE_STATE_COPY_DEST);
    const char* axes[4] = {"DLSSG.CameraPos", "DLSSG.CameraUp", "DLSSG.CameraRight", "DLSSG.CameraFwd"};
    float* dst[4] = {prepare.cameraPosition, prepare.cameraUp, prepare.cameraRight, prepare.cameraForward};
    for (int a = 0; a < 4; a++)
    {
        std::string n(axes[a]);
        dst[a][0] = Get(params, (n + "X").c_str(), 0.0f);
        dst[a][1] = Get(params, (n + "Y").c_str(), 0.0f);
        dst[a][2] = Get(params, (n + "Z").c_str(), 0.0f);
    }
    if (ffx.dispatch(&context->ctx, &prepare.header) != FFX_API_RETURN_OK)
    {
        Log("Frame generation prepare failed");
        return false;
    }

    ffxDispatchDescFrameGeneration fg{};
    fg.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION;
    fg.commandList = cl;
    fg.presentColor = ffxApiGetResourceDX12(backbuffer, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    fg.outputs[0] = ffxApiGetResourceDX12(work.Get(), FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    fg.numGeneratedFrames = 1;
    fg.reset = reset;
    fg.backbufferTransferFunction = !hdr ? FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB
                                   : settings.backbufferFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SCRGB
                                                                                                 : FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ;
    fg.minMaxLuminance[0] = 0.0001f;
    fg.minMaxLuminance[1] = 1000.0f;
    fg.generationRect = rect;
    fg.frameID = frameId;

    HookList(cl);
    g_gen.count = count;
    g_gen.work = work.Get();
    for (uint32_t i = 0; i < MaxFrames; i++)
        g_gen.frames[i] = frames[i].Get();
    g_gen.done = false;
    t_pso = nullptr;
    t_psoList = nullptr;
    g_gen.thread = GetCurrentThreadId();
    ffxReturnCode_t rc = ffx.dispatch(&context->ctx, &fg.header);
    g_gen.thread = 0;
    if (rc != FFX_API_RETURN_OK)
    {
        Log("Frame generation dispatch failed: %u", rc);
        return false;
    }
    if (!g_gen.done)
    {
        // Not the ML provider: its one frame (t = 1/2) for every slot
        static bool warned = false;
        if (mlProvider && !std::exchange(warned, true))
            Log("The ML compositor didn't run, generated frames are repeated");
        for (uint32_t k = 0; k < count; k++)
            CopyTex(cl, frames[k].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, work.Get(), OutputState);
    }
    return true;
}

NGXResult FrameGenerator::Evaluate(ID3D12GraphicsCommandList* cl, const NGXParameter& params)
{
    auto backbuffer = Get<ID3D12Resource*>(params, "DLSSG.Backbuffer", nullptr);
    auto output = Get<ID3D12Resource*>(params, "DLSSG.OutputInterpolated", nullptr);
    auto outputReal = Get<ID3D12Resource*>(params, "DLSSG.OutputReal", nullptr);
    if (!backbuffer || !output)
    {
        Log("Missing back buffer or output");
        return NGX_FAIL_INVALID_PARAMETER;
    }
    if (outputReal)
        CopyTex(cl, outputReal, OutputState, backbuffer, BackbufferState);

    if (!Get<uint32_t>(params, "DLSSG.EnableInterp", 1))
    {
        generated = 0;
        return NGX_SUCCESS;
    }

    // Frame i (1 based) of n generated frames between two real frames, at time i / (n + 1)
    const uint32_t count = std::clamp(Get<uint32_t>(params, "DLSSG.MultiFrameCount", 1), 1u, MaxFrames);
    const uint32_t index = std::clamp(Get<uint32_t>(params, "DLSSG.MultiFrameIndex", 1), 1u, count);

    if (index == 1)
    {
        g_grave.frame++;
        g_grave.Collect();
        static uint32_t loggedCount = 0;
        if (count != loggedCount)
            Log("Generating %u frame(s) per real frame", loggedCount = count);
        generated = Generate(cl, params, count) ? count : 0;
    }

    auto frame = index <= generated ? frames[index - 1].Get() : nullptr;
    if (frame)
    {
        auto have = output->GetDesc();
        if (have.Width != settings.width || have.Height != settings.height || TypedFormat(have.Format) != settings.format)
            frame = nullptr;
    }
    if (frame)
        CopyTex(cl, output, OutputState, frame, D3D12_RESOURCE_STATE_COPY_SOURCE);
    else
        CopyTex(cl, output, OutputState, backbuffer, BackbufferState);   // nothing generated: show the real frame
    return NGX_SUCCESS;
}

// ----------------------------------------------------------------------------------------------- NGX exports
struct FeatureHandle : NGXHandle
{
    std::unique_ptr<FrameGenerator> generator;
};

static NGXResult Init(ID3D12Device*)
{
    static bool logged = (Log("dlssg-fsr4-mfg: FSR 4 ML frame generation with up to %u generated frames. Free software "
                              "under GPLv3", MaxFrames), true);
    (void)logged;
    return LoadFfx() ? NGX_SUCCESS : NGX_FAIL_FEATURE_NOT_SUPPORTED;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init(unsigned long long, const wchar_t*, ID3D12Device* device, const void*, uint32_t)
{
    return Init(device);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device* device, uint32_t, const void*)
{
    return Init(device);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown()
{
    g_grave.Collect(true);
    return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*) { return NVSDK_NGX_D3D12_Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetScratchBufferSize(uint32_t, const NGXParameter*, size_t* size)
{
    if (!size)
        return NGX_FAIL_INVALID_PARAMETER;
    *size = 0;
    return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetFeatureRequirements(IDXGIAdapter*, const void*, NGXFeatureRequirement* requirement)
{
    if (!requirement)
        return NGX_FAIL_INVALID_PARAMETER;
    requirement->FeatureSupported = 0;
    requirement->MinHWArchitecture = 0;
    strcpy_s(requirement->MinOSVersion, "10.0.0");
    return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* cl, uint32_t feature, NGXParameter* params,
                                                   NGXHandle** handle)
{
    if (!cl || !params || !handle)
        return NGX_FAIL_INVALID_PARAMETER;
    if (feature != NGX_FEATURE_FRAME_GENERATION)
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    ComPtr<ID3D12Device> device;
    if (FAILED(cl->GetDevice(IID_PPV_ARGS(&device))))
        return NGX_FAIL_PLATFORM_ERROR;
    if (Init(device.Get()) != NGX_SUCCESS)
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    static std::atomic_uint32_t nextId = 1;
    auto h = new FeatureHandle{};
    h->Id = nextId++;
    h->generator = std::make_unique<FrameGenerator>(device.Get());
    *handle = h;
    return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle)
{
    if (!handle)
        return NGX_FAIL_INVALID_PARAMETER;
    delete static_cast<FeatureHandle*>(handle);
    return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* cl, const NGXHandle* handle, NGXParameter* params, void*)
{
    if (!cl || !handle || !params)
        return NGX_FAIL_INVALID_PARAMETER;
    return static_cast<const FeatureHandle*>(handle)->generator->Evaluate(cl, *params);
}

static NGXResult GetCurrentSettingsCallback(NGXHandle* handle, NGXParameter* params)
{
    if (!handle || !params)
        return NGX_FAIL_INVALID_PARAMETER;
    params->Set("DLSSG.MustCallEval", 1);
    params->Set("DLSSG.BurstCaptureRunning", 0);
    return NGX_SUCCESS;
}

static NGXResult EstimateVRAMCallback(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                      uint32_t, size_t* estimatedSize)
{
    if (estimatedSize)
        *estimatedSize = 400 * 1024 * 1024;
    return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_PopulateParameters_Impl(NGXParameter* params)
{
    if (!params)
        return NGX_FAIL_INVALID_PARAMETER;
    params->Set("DLSSG.GetCurrentSettingsCallback", reinterpret_cast<void*>(&GetCurrentSettingsCallback));
    params->Set("DLSSG.EstimateVRAMCallback", reinterpret_cast<void*>(&EstimateVRAMCallback));
    params->Set("DLSSG.MultiFrameCountMax", (int)MaxFrames);
    return NGX_SUCCESS;
}

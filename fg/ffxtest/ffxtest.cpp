// ffxtest.cpp - load an amd_fidelityfx_framegeneration_dx12.dll through the public FFX API on this GPU:
//   * enumerate frame-generation and frame-generation-swapchain providers for the device
//     (this runs every provider's IsSupported(device) gate)
//   * create (and destroy) a frame-generation context for each provider version, which builds
//     the provider's pipelines, and report the result and the time it took
// usage: ffxtest.exe <path to dll> [display WxH]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <chrono>
#include <cstring>
#include "../ffxapi/ffx_api.h"
#include "../ffxapi/ffx_api_dx12.h"
#include "../ffxapi/ffx_framegeneration.h"
#include "../ffxapi/ffx_api_framegeneration_dx12.h"

static PfnFfxCreateContext pCreate;
static PfnFfxDestroyContext pDestroy;
static PfnFfxQuery pQuery;
static PfnFfxConfigure pConfigure;

static void msg(uint32_t type, const wchar_t* m) { wprintf(L"    [ffx %s] %s\n", type == 0 ? L"error" : L"warn", m); }

static int list(const char* what, uint64_t type, ID3D12Device* dev, uint64_t* ids, const char** names) {
    uint64_t count = 16;
    ffxQueryDescGetVersions q{};
    q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    q.createDescType = type;
    q.device = dev;
    q.outputCount = &count;
    q.versionIds = ids;
    q.versionNames = names;
    ffxReturnCode_t rc = pQuery(nullptr, &q.header);
    printf("%s providers (query rc=%u): %llu\n", what, rc, (unsigned long long)count);
    for (uint64_t i = 0; i < count; i++) printf("  [%llu] id=%#llx  \"%s\"\n", (unsigned long long)i, (unsigned long long)ids[i], names[i]);
    return (int)count;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: ffxtest <dll> [W H]\n"); return 2; }
    uint32_t W = argc > 3 && strcmp(argv[2], "--warp") ? atoi(argv[2]) : 1920, H = argc > 3 && strcmp(argv[2], "--warp") ? atoi(argv[3]) : 1080;
    IDXGIFactory6* f = nullptr;
    CreateDXGIFactory1(IID_PPV_ARGS(&f));
    IDXGIAdapter1* ad = nullptr;
    bool warp = argc > 2 && !strcmp(argv[argc - 1], "--warp");
    if (warp) f->EnumWarpAdapter(IID_PPV_ARGS(&ad));
    else f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
    DXGI_ADAPTER_DESC1 d{}; ad->GetDesc1(&d);
    wprintf(L"adapter: %s\n", d.Description);
    ID3D12Device* dev = nullptr;
    if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { fprintf(stderr, "no device\n"); return 3; }

    HMODULE m = LoadLibraryA(argv[1]);
    if (!m) { fprintf(stderr, "LoadLibrary(%s) failed: %lu\n", argv[1], GetLastError()); return 4; }
    pCreate = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext");
    pDestroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext");
    pQuery = (PfnFfxQuery)GetProcAddress(m, "ffxQuery");
    pConfigure = (PfnFfxConfigure)GetProcAddress(m, "ffxConfigure");
    printf("dll: %s\n", argv[1]);

    uint64_t ids[16]; const char* names[16];
    uint64_t sids[16]; const char* snames[16];
    int n = list("frame generation", FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION, dev, ids, names);
    list("frame generation swapchain", FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_FOR_HWND_DX12, dev, sids, snames);

    int failures = 0;
    if (warp) return 0;   // enumeration only: the AMD intrinsics cannot run on WARP
    for (int i = 0; i < n; i++) {
        ffxCreateBackendDX12Desc be{};
        be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
        be.device = dev;
        ffxOverrideVersion ov{};
        ov.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
        ov.header.pNext = &be.header;
        ov.versionId = ids[i];
        ffxCreateContextDescFrameGenerationVersion ver{};
        ver.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
        ver.header.pNext = &ov.header;
        ver.version = FFX_FRAMEGENERATION_VERSION;
        ffxCreateContextDescFrameGeneration cd{};
        cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
        cd.header.pNext = &ver.header;
        cd.flags = 0;
        cd.displaySize = {W, H};
        cd.maxRenderSize = {W, H};
        cd.backBufferFormat = FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
        ffxContext ctx = nullptr;
        auto t0 = std::chrono::steady_clock::now();
        ffxReturnCode_t rc = pCreate(&ctx, &cd.header, nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc == FFX_API_RETURN_OK && ctx) {
            ffxConfigureDescGlobalDebug dbg{};
            dbg.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
            dbg.fpMessage = msg;
            dbg.debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_VERBOSE;
            pConfigure(&ctx, &dbg.header);
        }
        HRESULT removed = dev->GetDeviceRemovedReason();
        printf("create \"%s\" %ux%u: rc=%u in %.0f ms, device %s\n", names[i], W, H, rc, ms, SUCCEEDED(removed) ? "ok" : "REMOVED");
        if (rc != FFX_API_RETURN_OK) failures++;
        if (ctx) pDestroy(&ctx, nullptr);
    }
    return failures ? 1 : 0;
}

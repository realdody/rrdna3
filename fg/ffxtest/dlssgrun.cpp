// dlssgrun.cpp - drives an nvngx_dlssg replacement the way Streamline's DLSSG does, on synthetic frames:
// one EvaluateFeature per generated frame (DLSSG.MultiFrameIndex 1..N of DLSSG.MultiFrameCount N), resources in
// the states Streamline hands them over in. Checks where every generated frame lands.
// usage: dlssgrun.exe <nvngx_dlssg.dll> [W H] [--frames N] [--debug]
#include "testutil.h"
#include "../dlssg/NGX.h"
#include <map>
#include <variant>
#include <algorithm>

// Minimal NVSDK_NGX_Parameter
struct Params : NGXParameter
{
    std::map<std::string, std::variant<unsigned long long, float, double, unsigned int, int, void*>> v;
    void Set(const char* n, unsigned long long x) override { v[n] = x; }
    void Set(const char* n, float x) override { v[n] = x; }
    void Set(const char* n, double x) override { v[n] = x; }
    void Set(const char* n, unsigned int x) override { v[n] = x; }
    void Set(const char* n, int x) override { v[n] = x; }
    void Set(const char* n, ID3D11Resource* x) override { v[n] = (void*)x; }
    void Set(const char* n, ID3D12Resource* x) override { v[n] = (void*)x; }
    void Set(const char* n, void* x) override { v[n] = x; }
    template <class T> NGXResult get(const char* n, T* out) const
    {
        auto it = v.find(n);
        if (it == v.end())
            return NGX_FAIL;
        std::visit([out](auto x) {
            using X = decltype(x);
            if constexpr (std::is_pointer_v<T> && std::is_pointer_v<X>) *out = (T)x;
            else if constexpr (!std::is_pointer_v<T> && !std::is_pointer_v<X>) *out = (T)x;
        }, it->second);
        return NGX_SUCCESS;
    }
    NGXResult Get(const char* n, unsigned long long* x) const override { return get(n, x); }
    NGXResult Get(const char* n, float* x) const override { return get(n, x); }
    NGXResult Get(const char* n, double* x) const override { return get(n, x); }
    NGXResult Get(const char* n, unsigned int* x) const override { return get(n, x); }
    NGXResult Get(const char* n, int* x) const override { return get(n, x); }
    NGXResult Get(const char* n, ID3D11Resource** x) const override { void* p; auto r = get(n, &p); *x = (ID3D11Resource*)p; return r; }
    NGXResult Get(const char* n, ID3D12Resource** x) const override { void* p = nullptr; auto r = get(n, &p); if (r == NGX_SUCCESS) *x = (ID3D12Resource*)p; return r; }
    NGXResult Get(const char* n, void** x) const override { return get(n, x); }
    void Reset() override { v.clear(); }
};

typedef NGXResult (*PFN_Init)(unsigned long long, const wchar_t*, ID3D12Device*, const void*, uint32_t);
typedef NGXResult (*PFN_Create)(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle**);
typedef NGXResult (*PFN_Eval)(ID3D12GraphicsCommandList*, const NGXHandle*, NGXParameter*, void*);
typedef NGXResult (*PFN_Release)(NGXHandle*);
typedef NGXResult (*PFN_Populate)(NGXParameter*);
typedef NGXResult (*PFN_Shutdown)();

int main(int argc, char** argv)
{
    if (argc < 2) { fprintf(stderr, "usage: dlssgrun <nvngx_dlssg.dll> [W H] [--frames N] [--debug]\n"); return 2; }
    UINT W = 1920, H = 1080; int N = 1; bool debug = false;
    for (int i = 2; i < argc; i++)
    {
        if (!strcmp(argv[i], "--frames") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--debug")) debug = true;
        else if (i + 1 < argc) { W = atoi(argv[i]); H = atoi(argv[++i]); }
    }
    Gpu g{};
    IDXGIFactory6* fac = nullptr; CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&fac)));
    IDXGIAdapter1* ad = nullptr; CHECK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    if (debug) { ID3D12Debug* d = nullptr; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&d)))) { d->EnableDebugLayer(); d->Release(); } }
    CHECK(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g.dev)));
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    CHECK(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.q)));
    CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.al)));
    CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.al, nullptr, IID_PPV_ARGS(&g.cl)));
    CHECK(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.f))); g.ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);

    HMODULE m = LoadLibraryA(argv[1]);
    if (!m) { fprintf(stderr, "LoadLibrary failed: %lu\n", GetLastError()); return 4; }
    auto init = (PFN_Init)GetProcAddress(m, "NVSDK_NGX_D3D12_Init");
    auto create = (PFN_Create)GetProcAddress(m, "NVSDK_NGX_D3D12_CreateFeature");
    auto eval = (PFN_Eval)GetProcAddress(m, "NVSDK_NGX_D3D12_EvaluateFeature");
    auto release = (PFN_Release)GetProcAddress(m, "NVSDK_NGX_D3D12_ReleaseFeature");
    auto populate = (PFN_Populate)GetProcAddress(m, "NVSDK_NGX_D3D12_PopulateParameters_Impl");
    auto shutdown = (PFN_Shutdown)GetProcAddress(m, "NVSDK_NGX_D3D12_Shutdown");

    Params caps;
    populate(&caps);
    int countMax = 0; caps.Get("DLSSG.MultiFrameCountMax", &countMax);
    printf("DLSSG.MultiFrameCountMax = %d, %ux%u, %d generated frame(s)\n", countMax, W, H, N);
    if (init(0, L".", g.dev, nullptr, 0) != NGX_SUCCESS) { fprintf(stderr, "Init failed\n"); return 5; }

    Params p;
    NGXHandle* handle = nullptr;
    if (create(g.cl, NGX_FEATURE_FRAME_GENERATION, &p, &handle) != NGX_SUCCESS) { fprintf(stderr, "CreateFeature failed\n"); return 6; }

    const auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, DST = D3D12_RESOURCE_STATE_COPY_DEST, UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12Resource* backbuffer = tex(g, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, SRV);
    ID3D12Resource* depth = tex(g, W, H, DXGI_FORMAT_R32_FLOAT, false, DST);
    ID3D12Resource* mvecs = tex(g, W, H, DXGI_FORMAT_R16G16_FLOAT, false, DST);
    ID3D12Resource* outReal = tex(g, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true, UAV);
    std::vector<ID3D12Resource*> outs;
    for (int k = 0; k < N; k++) outs.push_back(tex(g, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true, UAV));
    std::vector<float> dep((size_t)W * H, 0.5f);
    upload(g, depth, dep.data(), W, H, 4, DST, DST);

    int failures = 0;
    for (int scene = 0; scene < 2; scene++)
    {
        const int speed = scene == 0 ? 0 : (N == 4 ? 10 : N == 5 ? 12 : 12);   // positions land on whole pixels (N=5: 2,4,6,8,10)
        std::vector<uint16_t> mv((size_t)W * H * 2);
        auto half = [](float f) { uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = ((x >> 23) & 255) - 112; uint32_t mm = (x >> 13) & 1023;
                                  return (uint16_t)(f == 0 ? s : (s | (e << 10) | mm)); };
        for (size_t i = 0; i < (size_t)W * H; i++) { mv[2 * i] = half((float)-speed); mv[2 * i + 1] = 0; }
        upload(g, mvecs, mv.data(), W, H, 4, DST, DST);
        std::vector<uint8_t> img;
        const int FRAMES = 6;
        for (int fr = 0; fr < FRAMES; fr++)
        {
            image(img, W, H, fr * speed);
            upload(g, backbuffer, img.data(), W, H, 4, SRV, SRV);
            for (int idx = 1; idx <= N; idx++)
            {
                p.Reset();
                p.Set("DLSSG.Backbuffer", backbuffer);
                p.Set("DLSSG.Depth", depth);
                p.Set("DLSSG.MVecs", mvecs);
                p.Set("DLSSG.OutputInterpolated", outs[idx - 1]);
                p.Set("DLSSG.OutputReal", outReal);
                p.Set("DLSSG.MultiFrameIndex", (unsigned)idx);
                p.Set("DLSSG.MultiFrameCount", (unsigned)N);
                p.Set("DLSSG.Reset", (unsigned)(fr == 0 ? 1 : 0));
                p.Set("DLSSG.EnableInterp", 1u);
                p.Set("DLSSG.MvecScaleX", 1.0f); p.Set("DLSSG.MvecScaleY", 1.0f);
                p.Set("DLSSG.CameraNear", 0.1f); p.Set("DLSSG.CameraFar", 1000.0f); p.Set("DLSSG.CameraFOV", 60.0f);
                p.Set("DLSSG.CameraFwdZ", 1.0f); p.Set("DLSSG.CameraUpY", 1.0f); p.Set("DLSSG.CameraRightX", 1.0f);
                if (eval(g.cl, handle, &p, nullptr) != NGX_SUCCESS) { fprintf(stderr, "Evaluate failed\n"); return 7; }
                g.run();   // Streamline presents in between
            }
        }
        for (int k = 0; k < N; k++)
        {
            auto gk = download(g, outs[k], W, H, UAV);
            int base = (FRAMES - 2) * speed, best = -1; double be = 1e9;
            for (int s = 0; s <= speed; s++) { std::vector<uint8_t> ref; image(ref, W, H, base + s); double e = mad(gk, ref, W, H, 32); if (e < be) { be = e; best = s; } }
            double want = (double)speed * (k + 1) / (N + 1);
            bool ok = fabs(best - want) < 0.51 && be < (speed ? 6.0 : 2.0);
            printf("  %s frame %d/%d: previous + %d px (error %.2f), expected +%.1f  %s\n", speed ? "moving" : "static", k + 1, N, best, be, want, ok ? "PASS" : "FAIL");
            failures += !ok;
        }
        auto real = download(g, outReal, W, H, UAV);
        if (mad(real, img, W, H, 0) != 0.0) { printf("  OutputReal is not the real frame  FAIL\n"); failures++; }
    }
    release(handle);
    shutdown();
    if (debug)
    {
        ID3D12InfoQueue* iq = nullptr; int errs = 0;
        if (SUCCEEDED(g.dev->QueryInterface(IID_PPV_ARGS(&iq))))
        {
            for (UINT64 i = 0; i < iq->GetNumStoredMessages(); i++)
            {
                SIZE_T len = 0; iq->GetMessage(i, nullptr, &len); std::vector<char> b(len); auto* msg = (D3D12_MESSAGE*)b.data();
                if (SUCCEEDED(iq->GetMessage(i, msg, &len)) && msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR && errs++ < 10)
                    printf("  D3D12: %.*s\n", (int)msg->DescriptionByteLength, msg->pDescription);
            }
            iq->Release();
        }
        printf("debug layer: %d errors\n", errs);
        failures += errs > 0;
    }
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

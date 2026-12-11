// harness.cpp - D3D12 test harness for the FSR 4.0.2 frame-generation FP8 -> FP16 rewrite.
//
// The AMD shader-intrinsic extension is enabled exactly the way amd_fidelityfx_framegeneration_dx12.dll
// does it (amdxc64.dll!AmdExtD3DCreateInterface -> factory -> intrinsics interface -> Enable()).
// Without that, the driver compiles the magic atomics as ordinary atomics and nothing is tested.
//
//   harness info
//       adapter, extension status, CheckSupport() results, wave-matrix property list
//   harness run <cs.dxil> [--t0 f] [--u0 f] [--cb f] [--t0size n] [--u0size n] [--groups x y z]
//               [--out f] [--iters n]
//       file-driven run (micro tests); --out writes u0 after the dispatch
//   harness pass <fast.dxil> <ref16.dxil> --region S --cbidx k [--groups x y z] [--seed n] [--iters n]
//       whole-pass equivalence: random FP8/F32 data in [0,S) of t0 and u0, F16 expansion at S + 2*i,
//       runs both flavors, decodes the reference's F16 stores back to E4M3 and compares bytes.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <random>

#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { fprintf(stderr, "FAILED 0x%08lX: %s (line %d)\n", (unsigned long)hr_, #x, __LINE__); exit(10); } } while (0)

// GUIDs taken from amd_fidelityfx_framegeneration_dx12.dll 4.0.2
static const GUID IID_AmdFactory    = {0x014937ec, 0x9288, 0x446f, {0xa9, 0xac, 0xd7, 0x5a, 0x8e, 0x3a, 0x98, 0x4f}};
static const GUID IID_AmdWaveMatrix = {0xf714e11a, 0xb54e, 0x4e0f, {0xab, 0xc5, 0xdf, 0x58, 0xb1, 0x81, 0x33, 0xd1}};
static const GUID IID_AmdIntrinsics = {0xba019d53, 0xccab, 0x4cbd, {0xb5, 0x6a, 0x72, 0x30, 0xed, 0x43, 0x30, 0xad}};
static const UINT AMD_SPACE = 0x7FFF0ADE;

typedef HRESULT(WINAPI* PFN_AmdExtD3DCreateInterface)(IUnknown*, REFIID, void**);
template <class F> static F vfn(void* obj, int idx) { return (F)(*(void***)obj)[idx]; }

struct Ctx {
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    UINT64 fv = 0;
    HANDLE ev = nullptr;
    ID3D12RootSignature* rs = nullptr;
    ID3D12DescriptorHeap* heap = nullptr;
    UINT inc = 0;
    bool ext = false;
};

static void wait(Ctx& c) {
    CHECK(c.q->Signal(c.fence, ++c.fv));
    CHECK(c.fence->SetEventOnCompletion(c.fv, c.ev));
    WaitForSingleObject(c.ev, INFINITE);
    HRESULT r = c.dev->GetDeviceRemovedReason();
    if (FAILED(r)) { fprintf(stderr, "DEVICE REMOVED 0x%08lX\n", (unsigned long)r); exit(11); }
}

static void submit(Ctx& c) {
    CHECK(c.cl->Close());
    ID3D12CommandList* l[] = {c.cl};
    c.q->ExecuteCommandLists(1, l);
    wait(c);
    CHECK(c.alloc->Reset());
    CHECK(c.cl->Reset(c.alloc, nullptr));
}

static bool enable_amd(Ctx& c, bool verbose) {
    HMODULE m = GetModuleHandleW(L"amdxc64.dll");
    if (!m) m = LoadLibraryW(L"amdxc64.dll");
    if (!m) { if (verbose) printf("amdxc64.dll: not loaded\n"); return false; }
    auto create = (PFN_AmdExtD3DCreateInterface)GetProcAddress(m, "AmdExtD3DCreateInterface");
    if (!create) { if (verbose) printf("AmdExtD3DCreateInterface: missing\n"); return false; }
    void* factory = nullptr;
    HRESULT hr = create(c.dev, IID_AmdFactory, &factory);
    if (verbose) printf("AmdExtD3DCreateInterface: 0x%08lX\n", (unsigned long)hr);
    if (FAILED(hr) || !factory) return false;
    typedef HRESULT(STDMETHODCALLTYPE* CreateIf)(void*, IUnknown*, REFIID, void**);
    void* wm = nullptr;
    hr = vfn<CreateIf>(factory, 3)(factory, c.dev, IID_AmdWaveMatrix, &wm);
    if (verbose) printf("wave-matrix interface: 0x%08lX\n", (unsigned long)hr);
    if (SUCCEEDED(hr) && wm && verbose) {
        struct Prop { uint64_t m, n, k; uint32_t a, b, c, d; uint8_t sat; uint8_t pad[7]; };
        static_assert(sizeof(Prop) == 0x30, "prop size");
        Prop props[32] = {};
        uint64_t count = 32;
        typedef HRESULT(STDMETHODCALLTYPE* GetProps)(void*, uint64_t*, Prop*);
        hr = vfn<GetProps>(wm, 16)(wm, &count, props);
        printf("wave-matrix properties: 0x%08lX, %llu entries\n", (unsigned long)hr, (unsigned long long)count);
        for (uint64_t i = 0; i < count && i < 32; i++)
            printf("  %llux%llux%llu A=%u B=%u C=%u D=%u sat=%u%s\n", (unsigned long long)props[i].m, (unsigned long long)props[i].n,
                   (unsigned long long)props[i].k, props[i].a, props[i].b, props[i].c, props[i].d, props[i].sat,
                   (props[i].a == 0xb && props[i].b == 0xb) ? "   <- the FP8 entry the DLL looks for" : "");
    }
    if (wm) ((IUnknown*)wm)->Release();
    void* intr = nullptr;
    hr = vfn<CreateIf>(factory, 3)(factory, c.dev, IID_AmdIntrinsics, &intr);
    if (verbose) printf("intrinsics interface: 0x%08lX\n", (unsigned long)hr);
    if (FAILED(hr) || !intr) return false;
    typedef HRESULT(STDMETHODCALLTYPE* CheckSupport)(void*, UINT);
    typedef HRESULT(STDMETHODCALLTYPE* Enable)(void*);
    if (verbose) {
        printf("CheckSupport(0x1f) [checked by DLL]: 0x%08lX\n", (unsigned long)vfn<CheckSupport>(intr, 4)(intr, 0x1f));
        printf("CheckSupport(0x20) [checked by DLL]: 0x%08lX\n", (unsigned long)vfn<CheckSupport>(intr, 4)(intr, 0x20));
    }
    hr = vfn<Enable>(intr, 5)(intr);
    if (verbose) printf("Enable(): 0x%08lX\n", (unsigned long)hr);
    return SUCCEEDED(hr);
}

static void init(Ctx& c, bool verbose) {
    IDXGIFactory6* f = nullptr;
    CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&f)));
    IDXGIAdapter1* ad = nullptr;
    CHECK(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    DXGI_ADAPTER_DESC1 d{};
    ad->GetDesc1(&d);
    if (verbose) wprintf(L"adapter: %s (vendor %04x device %04x)\n", d.Description, d.VendorId, d.DeviceId);
    CHECK(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&c.dev)));
    c.ext = enable_amd(c, verbose);
    if (!c.ext) { fprintf(stderr, "AMD shader intrinsics NOT enabled - wave-matrix tests are meaningless\n"); }

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    CHECK(c.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&c.q)));
    CHECK(c.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&c.alloc)));
    CHECK(c.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, c.alloc, nullptr, IID_PPV_ARGS(&c.cl)));
    CHECK(c.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&c.fence)));
    c.ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);

    // root signature: tables of CBV b0-b3, SRV t0-t7, UAV u0-u7 (space 0), UAV u0 (AMD space)
    D3D12_DESCRIPTOR_RANGE r[4] = {};
    r[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 4, 0, 0, 0};
    r[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 8, 0, 0, 0};
    r[2] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 8, 0, 0, 0};
    r[3] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, AMD_SPACE, 0};
    D3D12_ROOT_PARAMETER p[4] = {};
    for (int i = 0; i < 4; i++) {
        p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[i].DescriptorTable = {1, &r[i]};
        p[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd{4, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ID3DBlob* blob = nullptr; ID3DBlob* err = nullptr;
    CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &err));
    CHECK(c.dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&c.rs)));
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 21, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    CHECK(c.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c.heap)));
    c.inc = c.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

static ID3D12Resource* buffer(Ctx& c, UINT64 size, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES st, bool uav) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = type;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = size; rd.Height = 1; rd.DepthOrArraySize = 1;
    rd.MipLevels = 1; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* res = nullptr;
    CHECK(c.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&res)));
    return res;
}

static void upload(Ctx& c, ID3D12Resource* dst, const void* data, size_t n) {
    ID3D12Resource* up = buffer(c, n, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    void* p = nullptr; CHECK(up->Map(0, nullptr, &p)); memcpy(p, data, n); up->Unmap(0, nullptr);
    c.cl->CopyBufferRegion(dst, 0, up, 0, n);
    submit(c);
    up->Release();
}

static void download(Ctx& c, ID3D12Resource* src, void* data, size_t n) {
    ID3D12Resource* rb = buffer(c, n, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    c.cl->CopyBufferRegion(rb, 0, src, 0, n);
    submit(c);
    void* p = nullptr; D3D12_RANGE rr{0, n}; CHECK(rb->Map(0, &rr, &p)); memcpy(data, p, n); rb->Unmap(0, nullptr);
    rb->Release();
}

static std::vector<char> read_file(const char* path) {
    FILE* f = nullptr;
    if (fopen_s(&f, path, "rb") || !f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> v(n); if (n) fread(v.data(), 1, n, f); fclose(f);
    return v;
}

static void write_file(const char* path, const void* d, size_t n) {
    FILE* f = nullptr;
    if (fopen_s(&f, path, "wb") || !f) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
    fwrite(d, 1, n, f); fclose(f);
}

static ID3D12PipelineState* pso(Ctx& c, const std::vector<char>& cs) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
    d.pRootSignature = c.rs; d.CS = {cs.data(), cs.size()};
    ID3D12PipelineState* p = nullptr;
    HRESULT hr = c.dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&p));
    if (FAILED(hr)) { fprintf(stderr, "CreateComputePipelineState: 0x%08lX\n", (unsigned long)hr); exit(6); }
    return p;
}

struct Bindings { ID3D12Resource *t0, *u0, *cb, *dummy; UINT64 t0size, u0size; };

static void bind(Ctx& c, const Bindings& b) {
    auto cpu = c.heap->GetCPUDescriptorHandleForHeapStart();
    auto at = [&](int i) { D3D12_CPU_DESCRIPTOR_HANDLE h = cpu; h.ptr += (SIZE_T)i * c.inc; return h; };
    for (int i = 0; i < 4; i++) {
        D3D12_CONSTANT_BUFFER_VIEW_DESC cv{b.cb->GetGPUVirtualAddress(), 65536};
        c.dev->CreateConstantBufferView(&cv, at(i));
    }
    for (int i = 0; i < 8; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC s{}; s.Format = DXGI_FORMAT_R32_TYPELESS; s.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; s.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        s.Buffer.NumElements = (UINT)((i == 0 ? b.t0size : 65536) / 4);
        c.dev->CreateShaderResourceView(i == 0 ? b.t0 : b.dummy, &s, at(4 + i));
    }
    for (int i = 0; i < 9; i++) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{}; u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW; u.Buffer.NumElements = (UINT)((i == 0 ? b.u0size : 65536) / 4);
        c.dev->CreateUnorderedAccessView(i == 0 ? b.u0 : b.dummy, nullptr, &u, at(12 + i));
    }
}

// dispatch iters times; returns average GPU ms per dispatch
static double dispatch(Ctx& c, ID3D12PipelineState* p, UINT gx, UINT gy, UINT gz, int iters) {
    ID3D12QueryHeap* qh = nullptr;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
    CHECK(c.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)));
    ID3D12Resource* qb = buffer(c, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    c.cl->SetComputeRootSignature(c.rs);
    ID3D12DescriptorHeap* hs[] = {c.heap};
    c.cl->SetDescriptorHeaps(1, hs);
    auto gpu = c.heap->GetGPUDescriptorHandleForHeapStart();
    auto at = [&](int i) { D3D12_GPU_DESCRIPTOR_HANDLE h = gpu; h.ptr += (UINT64)i * c.inc; return h; };
    c.cl->SetComputeRootDescriptorTable(0, at(0));
    c.cl->SetComputeRootDescriptorTable(1, at(4));
    c.cl->SetComputeRootDescriptorTable(2, at(12));
    c.cl->SetComputeRootDescriptorTable(3, at(20));
    c.cl->SetPipelineState(p);
    c.cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    for (int i = 0; i < iters; i++) {
        c.cl->Dispatch(gx, gy, gz);
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        c.cl->ResourceBarrier(1, &b);
    }
    c.cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
    c.cl->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, qb, 0);
    submit(c);
    UINT64* t = nullptr; CHECK(qb->Map(0, nullptr, (void**)&t));
    UINT64 freq = 0; c.q->GetTimestampFrequency(&freq);
    double ms = double(t[1] - t[0]) * 1000.0 / double(freq) / iters;
    qb->Unmap(0, nullptr); qb->Release(); qh->Release();
    return ms;
}

// ---------------------------------------------------------------- numeric helpers
static float e4m3_to_f32(uint8_t b) {
    int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e ? ldexpf(1.0f + m / 8.0f, e - 7) : ldexpf(m / 8.0f, -6);
    if ((b & 0x7f) == 0x7f) v = NAN;
    return s ? -v : v;
}
static uint16_t f32_to_f16_exact(float f) {   // only for values exactly representable in f16
    uint32_t x; memcpy(&x, &f, 4);
    uint16_t s = (x >> 16) & 0x8000;
    float a = fabsf(f);
    if (a == 0) return s;
    int e; float m = frexpf(a, &e);          // a = m * 2^e, m in [0.5,1)
    int E = e - 1 + 15;
    if (E >= 1) return s | (uint16_t)(E << 10) | (uint16_t)((m * 2 - 1) * 1024);
    return s | (uint16_t)lrintf(ldexpf(a, 24));  // subnormal
}
static float f16_to_f32(uint16_t h) {
    int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float v = e ? ldexpf(1.0f + m / 1024.0f, e - 15) : ldexpf((float)m, -24);
    if (e == 31) v = m ? NAN : INFINITY;
    return s ? -v : v;
}
// f16 value -> e4m3 byte if exactly representable, else -1
static int f16_to_e4m3_exact(uint16_t h) {
    float v = f16_to_f32(h);
    static float tab[256]; static bool init = false;
    if (!init) { for (int i = 0; i < 256; i++) tab[i] = e4m3_to_f32((uint8_t)i); init = true; }
    for (int i = 0; i < 256; i++) {
        if ((i & 0x7f) == 0x7f) continue;
        if (tab[i] == v && (((h >> 15) & 1) == (i >> 7))) return i;
    }
    return -1;
}

// ---------------------------------------------------------------- commands
static int cmd_info() {
    Ctx c; init(c, true);
    D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6};
    c.dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
    printf("shader model: %x\n", sm.HighestShaderModel);
    return c.ext ? 0 : 1;
}

static int cmd_run(int argc, char** argv) {
    const char *cs = argv[0], *t0f = nullptr, *u0f = nullptr, *cbf = nullptr, *outf = nullptr;
    UINT64 t0size = 1 << 20, u0size = 1 << 20; UINT gx = 1, gy = 1, gz = 1; int iters = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--t0") t0f = argv[++i];
        else if (a == "--u0") u0f = argv[++i];
        else if (a == "--cb") cbf = argv[++i];
        else if (a == "--out") outf = argv[++i];
        else if (a == "--t0size") t0size = _strtoui64(argv[++i], nullptr, 0);
        else if (a == "--u0size") u0size = _strtoui64(argv[++i], nullptr, 0);
        else if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--groups") { gx = atoi(argv[++i]); gy = atoi(argv[++i]); gz = atoi(argv[++i]); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    Ctx c; init(c, false);
    if (!c.ext) return 3;
    std::vector<char> t0(t0size), u0(u0size), cb(65536);
    if (t0f) { auto v = read_file(t0f); if (v.size() > t0.size()) t0.resize(v.size()); memcpy(t0.data(), v.data(), v.size()); }
    if (u0f) { auto v = read_file(u0f); if (v.size() > u0.size()) u0.resize(v.size()); memcpy(u0.data(), v.data(), v.size()); }
    if (cbf) { auto v = read_file(cbf); memcpy(cb.data(), v.data(), std::min(v.size(), cb.size())); }
    Bindings b{};
    b.t0size = t0.size(); b.u0size = u0.size();
    b.t0 = buffer(c, b.t0size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
    b.u0 = buffer(c, b.u0size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    b.cb = buffer(c, 65536, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
    b.dummy = buffer(c, 65536, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    upload(c, b.t0, t0.data(), t0.size());
    upload(c, b.u0, u0.data(), u0.size());
    upload(c, b.cb, cb.data(), cb.size());
    bind(c, b);
    auto p = pso(c, read_file(cs));
    double ms = dispatch(c, p, gx, gy, gz, iters);
    printf("dispatch ok, %.4f ms\n", ms);
    if (outf) { download(c, b.u0, u0.data(), u0.size()); write_file(outf, u0.data(), u0.size()); }
    return 0;
}

static uint8_t rand_byte(std::mt19937& g) {
    uint32_t r = g();
    uint8_t s = (r & 1) << 7;
    uint32_t k = (r >> 1) % 100;
    if (k < 10) return s;                                  // +-0
    if (k < 20) return s | (uint8_t)(1 + (r >> 8) % 7);    // subnormal
    return s | (uint8_t)(0x30 + (r >> 8) % 0x19);          // 0.25 .. 3.0
}

static int cmd_pass(int argc, char** argv) {
    const char *fastf = argv[0], *reff = argv[1];
    UINT64 S = 128ull << 20; UINT gx = 2, gy = 2, gz = 1; int iters = 1, cbidx = -1; uint32_t seed = 1;
    uint32_t bx = 0x7fffffff, by = 0x7fffffff;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--region") S = _strtoui64(argv[++i], nullptr, 0);
        else if (a == "--groups") { gx = atoi(argv[++i]); gy = atoi(argv[++i]); gz = atoi(argv[++i]); }
        else if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--seed") seed = (uint32_t)atoi(argv[++i]);
        else if (a == "--cbidx") cbidx = atoi(argv[++i]);
        else if (a == "--bounds") { bx = (uint32_t)atoi(argv[++i]); by = (uint32_t)atoi(argv[++i]); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    Ctx c; init(c, false);
    if (!c.ext) return 3;
    const UINT64 N = 3 * S;
    std::mt19937 g(seed);
    std::vector<uint8_t> t0(N), u0(N);
    for (UINT64 i = 0; i < S; i++) { t0[i] = rand_byte(g); u0[i] = rand_byte(g); }
    uint16_t lut[256];
    for (int i = 0; i < 256; i++) lut[i] = f32_to_f16_exact(e4m3_to_f32((uint8_t)i));
    for (UINT64 i = 0; i < S; i++) {
        uint16_t a = lut[t0[i]], b = lut[u0[i]];
        memcpy(&t0[S + 2 * i], &a, 2); memcpy(&u0[S + 2 * i], &b, 2);
    }
    std::vector<uint32_t> cb(16384, 0);
    for (int i = 0; i < 92; i++) { cb[4 * i] = bx; cb[4 * i + 1] = by; cb[4 * i + 2] = 0x7fffffff; cb[4 * i + 3] = 0x7fffffff; }  // tensorSizes
    (void)cbidx;

    Bindings b{};
    b.t0size = N; b.u0size = N;
    b.t0 = buffer(c, N, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
    b.u0 = buffer(c, N, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    b.cb = buffer(c, 65536, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
    b.dummy = buffer(c, 65536, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    upload(c, b.t0, t0.data(), N);
    upload(c, b.cb, cb.data(), 65536);
    bind(c, b);

    std::vector<uint8_t> out_fast(N), out_ref(N);
    double ms[2] = {0, 0};
    const char* files[2] = {fastf, reff};
    for (int k = 0; k < 2; k++) {
        auto p = pso(c, read_file(files[k]));
        upload(c, b.u0, u0.data(), N);
        dispatch(c, p, gx, gy, gz, 1);
        download(c, b.u0, k == 0 ? out_fast.data() : out_ref.data(), N);
        if (iters > 1) ms[k] = dispatch(c, p, gx, gy, gz, iters);
        p->Release();
    }
    // decode the reference's FP8 stores (F16 at S + 2i) back into bytes
    UINT64 fp8_stores = 0, offgrid = 0;
    std::vector<uint8_t> ref8(out_ref.begin(), out_ref.begin() + S);
    for (UINT64 i = 0; i < S; i++) {
        uint16_t h0, h1;
        memcpy(&h0, &u0[S + 2 * i], 2); memcpy(&h1, &out_ref[S + 2 * i], 2);
        if (h0 != h1) {
            fp8_stores++;
            int e = f16_to_e4m3_exact(h1);
            if (e < 0) { if (offgrid++ < 5) printf("  ref FP8 store at %llu not on the E4M3 grid: f16 %04x\n", (unsigned long long)i, h1); e = 0; }
            ref8[i] = (uint8_t)e;
        }
    }
    UINT64 changed = 0, mism = 0, fast_hi = 0;
    for (UINT64 i = 0; i < S; i++) {
        if (out_fast[i] != u0[i]) changed++;
        if (out_fast[i] != ref8[i]) {
            if (mism < 8) printf("  mismatch at %#llx: fast %02x ref %02x (init %02x)\n", (unsigned long long)i, out_fast[i], ref8[i], u0[i]);
            mism++;
        }
    }
    for (UINT64 i = S; i < N; i++) if (out_fast[i] != u0[i]) fast_hi++;
    printf("bytes written: %llu (fp8 stores in ref: %llu)  mismatches: %llu  offgrid: %llu  fast writes above region: %llu\n",
           (unsigned long long)changed, (unsigned long long)fp8_stores, (unsigned long long)mism, (unsigned long long)offgrid,
           (unsigned long long)fast_hi);
    if (iters > 1) printf("time: fast %.4f ms  ref16(native F16 loads) %.4f ms  ratio %.3f\n", ms[0], ms[1], ms[0] / ms[1]);
    bool ok = mism == 0 && offgrid == 0 && changed > 0 && fast_hi == 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: harness info | run <cs.dxil> ... | pass <fast.dxil> <ref.dxil> ...\n"); return 2; }
    std::string cmd = argv[1];
    if (cmd == "info") return cmd_info();
    if (cmd == "run" && argc >= 3) return cmd_run(argc - 2, argv + 2);
    if (cmd == "pass" && argc >= 4) return cmd_pass(argc - 2, argv + 2);
    fprintf(stderr, "bad arguments\n");
    return 2;
}

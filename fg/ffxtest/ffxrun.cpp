// ffxrun.cpp - run real frame generation through amd_fidelityfx_framegeneration_dx12.dll
// (manual dispatch, no swapchain) on synthetic frames and check the generated frame.
//
//   scene "static": the same image every frame, zero motion  -> generated frame must equal it
//   scene "move":   the image moves +SPEED px/frame (MVs given) -> generated frame must look like
//                   the image moved +SPEED/2 (compared against shifts 0, SPEED/2, SPEED)
// usage: ffxrun.exe <dll> <version substring, e.g. 4.0.2 or 3.1> [W H] [--dump prefix]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include "../ffxapi/ffx_api.h"
#include "../ffxapi/ffx_api_dx12.h"
#include "../ffxapi/ffx_framegeneration.h"
#include "../mfg/d3d12hook.h"
#include <map>
#include <fstream>
#include <sstream>

// ---------------------------------------------------------------- tracing (--trace)
static bool g_trace = false;
static std::map<std::string, std::string> g_names;          // container hash -> shader name
static std::map<void*, std::string> g_pso;                   // PSO -> shader name
static std::map<void*, int> g_rs;                            // root signature -> id
typedef HRESULT(STDMETHODCALLTYPE* PFN_CCPS)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
typedef HRESULT(STDMETHODCALLTYPE* PFN_CPS)(ID3D12Device*, const D3D12_PIPELINE_STATE_STREAM_DESC*, REFIID, void**);
typedef HRESULT(STDMETHODCALLTYPE* PFN_CRS)(ID3D12Device*, UINT, const void*, SIZE_T, REFIID, void**);
static PFN_CCPS o_CCPS; static PFN_CPS o_CPS; static PFN_CRS o_CRS;
static std::string shader_name(const void* code, size_t n) {
    char h[33]; DxbcHash(code, n, h);
    auto it = g_names.find(h); return it != g_names.end() ? it->second : std::string("?") + h;
}
static HRESULT STDMETHODCALLTYPE h_CCPS(ID3D12Device* d, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid, void** out) {
    HRESULT hr = o_CCPS(d, desc, iid, out);
    if (SUCCEEDED(hr) && out && *out) g_pso[*out] = shader_name(desc->CS.pShaderBytecode, desc->CS.BytecodeLength) + " rs" + std::to_string(g_rs[desc->pRootSignature]);
    return hr;
}
static HRESULT STDMETHODCALLTYPE h_CPS(ID3D12Device* d, const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID iid, void** out) {
    HRESULT hr = o_CPS(d, desc, iid, out);
    std::string nm = "stream-pso";
    const char* p = (const char*)desc->pPipelineStateSubobjectStream; size_t off = 0;
    while (off < desc->SizeInBytes) {       // subobjects are pointer-aligned
        auto type = *(const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE*)(p + off);
        size_t sz = type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS ? sizeof(void*) + sizeof(D3D12_SHADER_BYTECODE) :
                    type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE ? 2 * sizeof(void*) : 0;
        if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS) { auto bc = (const D3D12_SHADER_BYTECODE*)(p + off + sizeof(void*)); nm = shader_name(bc->pShaderBytecode, bc->BytecodeLength); }
        if (!sz) break;
        off += sz;
    }
    if (SUCCEEDED(hr) && out && *out) g_pso[*out] = nm;
    return hr;
}
static HRESULT STDMETHODCALLTYPE h_CRS(ID3D12Device* d, UINT mask, const void* b, SIZE_T n, REFIID iid, void** out) {
    HRESULT hr = o_CRS(d, mask, b, n, iid, out);
    if (SUCCEEDED(hr) && out && *out) { int id = (int)g_rs.size() + 1; g_rs[*out] = id; }
    return hr;
}
typedef void(STDMETHODCALLTYPE* PFN_SPS)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
typedef void(STDMETHODCALLTYPE* PFN_DISP)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
typedef void(STDMETHODCALLTYPE* PFN_SCRS)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
typedef void(STDMETHODCALLTYPE* PFN_SCDT)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
typedef void(STDMETHODCALLTYPE* PFN_SCCBV)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
typedef void(STDMETHODCALLTYPE* PFN_SC32)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
typedef void(STDMETHODCALLTYPE* PFN_CR)(ID3D12GraphicsCommandList*, ID3D12Resource*, ID3D12Resource*);
typedef void(STDMETHODCALLTYPE* PFN_CTR)(ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT, const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*);
static PFN_SPS o_SPS; static PFN_DISP o_DISP; static PFN_SCRS o_SCRS; static PFN_SCDT o_SCDT; static PFN_SCCBV o_SCCBV; static PFN_SC32 o_SC32;
static PFN_CR o_CR; static PFN_CTR o_CTR;
static std::string g_cur;
static void STDMETHODCALLTYPE h_SPS(ID3D12GraphicsCommandList* c, ID3D12PipelineState* p) { if (g_trace) g_cur = g_pso.count(p) ? g_pso[p] : "unknown-pso"; o_SPS(c, p); }
static void STDMETHODCALLTYPE h_DISP(ID3D12GraphicsCommandList* c, UINT x, UINT y, UINT z) { if (g_trace) printf("  dispatch %-34s %ux%ux%u\n", g_cur.c_str(), x, y, z); o_DISP(c, x, y, z); }
static void STDMETHODCALLTYPE h_SCRS(ID3D12GraphicsCommandList* c, ID3D12RootSignature* r) { if (g_trace) printf("  root signature rs%d\n", g_rs[r]); o_SCRS(c, r); }
static void STDMETHODCALLTYPE h_SCDT(ID3D12GraphicsCommandList* c, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h) { o_SCDT(c, i, h); }
static void STDMETHODCALLTYPE h_SCCBV(ID3D12GraphicsCommandList* c, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) { o_SCCBV(c, i, a); }
static void STDMETHODCALLTYPE h_SC32(ID3D12GraphicsCommandList* c, UINT i, UINT n, const void* d, UINT o) { if (g_trace) printf("    root constants param %u: %u values\n", i, n); o_SC32(c, i, n, d, o); }
static void STDMETHODCALLTYPE h_CR(ID3D12GraphicsCommandList* c, ID3D12Resource* d, ID3D12Resource* s) { if (g_trace) printf("  CopyResource\n"); o_CR(c, d, s); }
static void STDMETHODCALLTYPE h_CTR(ID3D12GraphicsCommandList* c, const D3D12_TEXTURE_COPY_LOCATION* d, UINT x, UINT y, UINT z, const D3D12_TEXTURE_COPY_LOCATION* s, const D3D12_BOX* b) { if (g_trace) printf("  CopyTextureRegion dst=%p src=%p\n", (void*)d->pResource, (void*)s->pResource); o_CTR(c, d, x, y, z, s, b); }
static void install_trace(ID3D12Device* dev, ID3D12GraphicsCommandList* cl) {
    std::ifstream f("fg/ffxtest/shader_names.txt"); std::string h, n;
    while (f >> h >> n) g_names[h] = n;
    o_CCPS = (PFN_CCPS)HookVtable(dev, DEV_CreateComputePipelineState, (void*)h_CCPS);
    o_CRS = (PFN_CRS)HookVtable(dev, DEV_CreateRootSignature, (void*)h_CRS);
    ID3D12Device2* d2 = nullptr;
    if (SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&d2)))) { o_CPS = (PFN_CPS)HookVtable(d2, DEV_CreatePipelineState, (void*)h_CPS); d2->Release(); }
    o_SPS = (PFN_SPS)HookVtable(cl, CL_SetPipelineState, (void*)h_SPS);
    o_DISP = (PFN_DISP)HookVtable(cl, CL_Dispatch, (void*)h_DISP);
    o_SCRS = (PFN_SCRS)HookVtable(cl, CL_SetComputeRootSignature, (void*)h_SCRS);
    o_SCDT = (PFN_SCDT)HookVtable(cl, CL_SetComputeRootDescriptorTable, (void*)h_SCDT);
    o_SCCBV = (PFN_SCCBV)HookVtable(cl, CL_SetComputeRootConstantBufferView, (void*)h_SCCBV);
    o_SC32 = (PFN_SC32)HookVtable(cl, CL_SetComputeRoot32BitConstants, (void*)h_SC32);
    o_CR = (PFN_CR)HookVtable(cl, CL_CopyResource, (void*)h_CR);
    o_CTR = (PFN_CTR)HookVtable(cl, CL_CopyTextureRegion, (void*)h_CTR);
}

#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { fprintf(stderr, "FAILED 0x%08lX: %s (line %d)\n", (unsigned long)hr_, #x, __LINE__); exit(10); } } while (0)

static PfnFfxCreateContext pCreate; static PfnFfxDestroyContext pDestroy; static PfnFfxQuery pQuery;
static PfnFfxConfigure pConfigure; static PfnFfxDispatch pDispatch;
static void msg(uint32_t type, const wchar_t* m) { wprintf(L"    [ffx %s] %s\n", type == 0 ? L"error" : L"warn", m); }

struct Gpu {
    ID3D12Device* dev; ID3D12CommandQueue* q; ID3D12CommandAllocator* al; ID3D12GraphicsCommandList* cl;
    ID3D12Fence* f; UINT64 fv = 0; HANDLE ev;
    void run() {
        CHECK(cl->Close()); ID3D12CommandList* l[] = {cl}; q->ExecuteCommandLists(1, l);
        CHECK(q->Signal(f, ++fv)); CHECK(f->SetEventOnCompletion(fv, ev)); WaitForSingleObject(ev, 20000);
        HRESULT r = dev->GetDeviceRemovedReason();
        if (FAILED(r)) { fprintf(stderr, "DEVICE REMOVED 0x%08lX\n", (unsigned long)r); exit(11); }
        CHECK(al->Reset()); CHECK(cl->Reset(al, nullptr));
    }
};

static ID3D12Resource* tex(Gpu& g, UINT w, UINT h, DXGI_FORMAT fmt, bool uav, D3D12_RESOURCE_STATES st) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{}; rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; rd.Width = w; rd.Height = h; rd.DepthOrArraySize = 1;
    rd.MipLevels = 1; rd.Format = fmt; rd.SampleDesc.Count = 1; rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* r = nullptr;
    CHECK(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)));
    return r;
}

static void barrier(Gpu& g, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    if (a == b) return;
    D3D12_RESOURCE_BARRIER br{}; br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; br.Transition.pResource = r;
    br.Transition.StateBefore = a; br.Transition.StateAfter = b; br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    g.cl->ResourceBarrier(1, &br);
}

// upload rows of bpp-byte pixels into a texture in COPY_DEST, leave it in `after`
static void upload(Gpu& g, ID3D12Resource* t, const void* data, UINT w, UINT h, UINT bpp, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_DESC rd = t->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT rows; UINT64 rowSize, total;
    g.dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &rowSize, &total);
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1; bd.DepthOrArraySize = 1;
    bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* up = nullptr;
    CHECK(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up)));
    uint8_t* p = nullptr; CHECK(up->Map(0, nullptr, (void**)&p));
    for (UINT y = 0; y < h; y++) memcpy(p + fp.Offset + y * fp.Footprint.RowPitch, (const uint8_t*)data + (size_t)y * w * bpp, (size_t)w * bpp);
    up->Unmap(0, nullptr);
    barrier(g, t, before, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dst{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}; dst.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION src{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}; src.PlacedFootprint = fp;
    g.cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    barrier(g, t, D3D12_RESOURCE_STATE_COPY_DEST, after);
    g.run();
    up->Release();
}

static std::vector<uint8_t> download(Gpu& g, ID3D12Resource* t, UINT w, UINT h, D3D12_RESOURCE_STATES st) {
    D3D12_RESOURCE_DESC rd = t->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT rows; UINT64 rowSize, total;
    g.dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &rowSize, &total);
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1; bd.DepthOrArraySize = 1;
    bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* rb = nullptr;
    CHECK(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)));
    barrier(g, t, st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION src{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}; src.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION dst{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}; dst.PlacedFootprint = fp;
    g.cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    barrier(g, t, D3D12_RESOURCE_STATE_COPY_SOURCE, st);
    g.run();
    std::vector<uint8_t> out((size_t)w * h * 4);
    uint8_t* p = nullptr; CHECK(rb->Map(0, nullptr, (void**)&p));
    for (UINT y = 0; y < h; y++) memcpy(&out[(size_t)y * w * 4], p + fp.Offset + y * fp.Footprint.RowPitch, (size_t)w * 4);
    rb->Unmap(0, nullptr); rb->Release();
    return out;
}

// synthetic content: smooth gradients + sharp-edged blocks + fine texture, horizontally periodic-safe
static void image(std::vector<uint8_t>& px, UINT w, UINT h, int shift) {
    px.resize((size_t)w * h * 4);
    for (UINT y = 0; y < h; y++)
        for (UINT x = 0; x < w; x++) {
            int sx = (int)x - shift;
            float u = sx / 64.0f, v = y / 64.0f;
            float r = 0.5f + 0.4f * sinf(u * 1.3f + v * 0.7f);
            float gg = 0.5f + 0.4f * cosf(u * 0.6f - v * 1.1f);
            float b = ((((sx >> 5) ^ (int)(y >> 5)) & 1) ? 0.85f : 0.15f);
            if (((sx >> 2) & 1) && (y % 97) < 12) r = 1.0f - r;   // fine detail stripes
            uint8_t* p = &px[((size_t)y * w + x) * 4];
            p[0] = (uint8_t)(r * 255); p[1] = (uint8_t)(gg * 255); p[2] = (uint8_t)(b * 255); p[3] = 255;
        }
}

static double mad(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, UINT w, UINT h, UINT margin) {
    double s = 0; size_t n = 0;
    for (UINT y = margin; y < h - margin; y++)
        for (UINT x = margin; x < w - margin; x++)
            for (int c = 0; c < 3; c++) { s += fabs((double)a[((size_t)y * w + x) * 4 + c] - b[((size_t)y * w + x) * 4 + c]); n++; }
    return s / n;
}

static void write_ppm(const char* path, const std::vector<uint8_t>& px, UINT w, UINT h) {
    FILE* f = nullptr; if (fopen_s(&f, path, "wb") || !f) return;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    for (size_t i = 0; i < (size_t)w * h; i++) fwrite(&px[i * 4], 1, 3, f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: ffxrun <dll> <version substring> [W H] [--dump prefix]\n"); return 2; }
    UINT W = 1920, H = 1080; const char* dump = nullptr; int N = 1; bool opti = false, debug = false;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trace")) g_trace = true;
        else if (!strcmp(argv[i], "--opti")) opti = true;        // outputs[1..] like OptiScaler: no UAV, COMMON
        else if (!strcmp(argv[i], "--debug")) debug = true;      // D3D12 debug layer, report errors
        else if (i + 1 < argc) { W = atoi(argv[i]); H = atoi(argv[++i]); }
    }
    Gpu g{};
    IDXGIFactory6* fac = nullptr; CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&fac)));
    IDXGIAdapter1* ad = nullptr; CHECK(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)));
    if (debug) { ID3D12Debug* dbgl = nullptr; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbgl)))) { dbgl->EnableDebugLayer(); dbgl->Release(); } else printf("debug layer unavailable\n"); }
    CHECK(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g.dev)));
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    CHECK(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.q)));
    CHECK(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.al)));
    CHECK(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.al, nullptr, IID_PPV_ARGS(&g.cl)));
    CHECK(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.f))); g.ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);

    bool trace = g_trace; g_trace = false;
    if (trace) install_trace(g.dev, g.cl);
    HMODULE m = LoadLibraryA(argv[1]);
    if (!m) { fprintf(stderr, "LoadLibrary failed\n"); return 4; }
    pCreate = (PfnFfxCreateContext)GetProcAddress(m, "ffxCreateContext"); pDestroy = (PfnFfxDestroyContext)GetProcAddress(m, "ffxDestroyContext");
    pQuery = (PfnFfxQuery)GetProcAddress(m, "ffxQuery"); pConfigure = (PfnFfxConfigure)GetProcAddress(m, "ffxConfigure");
    pDispatch = (PfnFfxDispatch)GetProcAddress(m, "ffxDispatch");

    uint64_t ids[16], count = 16; const char* names[16];
    ffxQueryDescGetVersions qv{}; qv.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    qv.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION; qv.device = g.dev; qv.outputCount = &count; qv.versionIds = ids; qv.versionNames = names;
    pQuery(nullptr, &qv.header);
    int pick = -1;
    for (uint64_t i = 0; i < count; i++) if (strstr(names[i], argv[2])) { pick = (int)i; break; }
    if (pick < 0) { fprintf(stderr, "no frame-generation provider matching \"%s\" on this device\n", argv[2]); return 5; }
    printf("provider \"%s\" (%#llx), %ux%u\n", names[pick], (unsigned long long)ids[pick], W, H);

    ffxCreateBackendDX12Desc be{}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = g.dev;
    ffxOverrideVersion ov{}; ov.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION; ov.header.pNext = &be.header; ov.versionId = ids[pick];
    ffxCreateContextDescFrameGenerationVersion ver{}; ver.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
    ver.header.pNext = &ov.header; ver.version = FFX_FRAMEGENERATION_VERSION;
    ffxCreateContextDescFrameGeneration cd{}; cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION; cd.header.pNext = &ver.header;
    cd.displaySize = {W, H}; cd.maxRenderSize = {W, H}; cd.backBufferFormat = FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    ffxContext ctx = nullptr;
    ffxReturnCode_t rc = pCreate(&ctx, &cd.header, nullptr);
    if (rc) { fprintf(stderr, "ffxCreateContext rc=%u\n", rc); return 6; }
    ffxConfigureDescGlobalDebug dbg{}; dbg.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG; dbg.fpMessage = msg;
    dbg.debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_WARNINGS;
    pConfigure(&ctx, &dbg.header);

    const D3D12_RESOURCE_STATES RD = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    ID3D12Resource* color = tex(g, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, RD);
    ID3D12Resource* depth = tex(g, W, H, DXGI_FORMAT_R32_FLOAT, false, RD);
    ID3D12Resource* mvs = tex(g, W, H, DXGI_FORMAT_R16G16_FLOAT, false, RD);
    ID3D12Resource* outs[4];
    D3D12_RESOURCE_STATES outState[4];
    for (int k = 0; k < 4; k++) {
        bool common = opti && k > 0;
        outState[k] = common ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        outs[k] = tex(g, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, !common, outState[k]);
    }
    ID3D12Resource* out = outs[0];
    std::vector<float> dep((size_t)W * H, 0.5f);
    upload(g, depth, dep.data(), W, H, 4, RD, RD);

    ID3D12QueryHeap* qh = nullptr; D3D12_QUERY_HEAP_DESC qhd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
    CHECK(g.dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh)));
    D3D12_HEAP_PROPERTIES rbp{}; rbp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = 16; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* qb = nullptr; CHECK(g.dev->CreateCommittedResource(&rbp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&qb)));
    UINT64 freq = 0; g.q->GetTimestampFrequency(&freq);

    int failures = 0;
    const int SPEED = N == 4 ? 10 : 12;   // every generated position (k+1)/(N+1) lands on a whole pixel
    for (int scene = 0; scene < 2; scene++) {
        int speed = scene == 0 ? 0 : SPEED;
        std::vector<uint16_t> mv((size_t)W * H * 2);
        // motion vector: current pixel -> its position in the previous frame (pixel space), as half floats
        auto half = [](float f) { uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = ((x >> 23) & 255) - 112; uint32_t mm = (x >> 13) & 1023;
                                  return (uint16_t)(f == 0 ? s : (s | (e << 10) | mm)); };
        for (size_t i = 0; i < (size_t)W * H; i++) { mv[2 * i] = half((float)-speed); mv[2 * i + 1] = 0; }
        upload(g, mvs, mv.data(), W, H, 4, RD, RD);
        double ms = 0;
        std::vector<uint8_t> img, gen, prevImg;
        const int FRAMES = 6;
        for (int fr = 0; fr < FRAMES; fr++) {
            uint64_t frameID = (uint64_t)scene * 100 + fr + 1;
            prevImg = img;
            image(img, W, H, fr * speed);
            upload(g, color, img.data(), W, H, 4, RD, RD);

            ffxConfigureDescFrameGeneration cfg{}; cfg.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
            cfg.frameGenerationEnabled = true; cfg.allowAsyncWorkloads = false; cfg.flags = FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY; cfg.generationRect = {0, 0, (int)W, (int)H}; cfg.frameID = frameID;
            rc = pConfigure(&ctx, &cfg.header);
            if (rc) { fprintf(stderr, "configure rc=%u\n", rc); return 7; }

            ffxDispatchDescFrameGenerationPrepareV2 pr{}; pr.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
            pr.frameID = frameID; pr.commandList = g.cl; pr.renderSize = {W, H}; pr.motionVectorScale = {1.0f, 1.0f};
            pr.frameTimeDelta = 16.6f; pr.reset = fr == 0; pr.cameraNear = 0.1f; pr.cameraFar = 1000.0f; pr.cameraFovAngleVertical = 1.0f;
            pr.viewSpaceToMetersFactor = 1.0f;
            pr.depth = ffxApiGetResourceDX12(depth, FFX_API_RESOURCE_STATE_COMPUTE_READ);
            pr.motionVectors = ffxApiGetResourceDX12(mvs, FFX_API_RESOURCE_STATE_COMPUTE_READ);
            float up[3] = {0, 1, 0}, right[3] = {1, 0, 0}, fwd[3] = {0, 0, 1}, pos[3] = {0, 0, 0};
            memcpy(pr.cameraUp, up, 12); memcpy(pr.cameraRight, right, 12); memcpy(pr.cameraForward, fwd, 12); memcpy(pr.cameraPosition, pos, 12);
            g_trace = trace && scene == 1 && fr == 3;
            if (g_trace) printf("---- trace: prepare dispatch\n");
            g.cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            rc = pDispatch(&ctx, &pr.header);
            if (rc) { fprintf(stderr, "prepare rc=%u\n", rc); return 8; }

            ffxDispatchDescFrameGeneration fg{}; fg.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION;
            fg.commandList = g.cl; fg.presentColor = ffxApiGetResourceDX12(color, FFX_API_RESOURCE_STATE_COMPUTE_READ);
            for (int k = 0; k < N; k++) fg.outputs[k] = ffxApiGetResourceDX12(outs[k], outState[k] == D3D12_RESOURCE_STATE_COMMON ? FFX_API_RESOURCE_STATE_COMMON : FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
            fg.numGeneratedFrames = (uint32_t)N; fg.reset = fr == 0; fg.backbufferTransferFunction = FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
            fg.minMaxLuminance[0] = 0; fg.minMaxLuminance[1] = 1000; fg.generationRect = {0, 0, (int)W, (int)H}; fg.frameID = frameID;
            if (g_trace) printf("---- trace: frame generation dispatch (color=%p out0=%p out1=%p depth=%p mvs=%p)\n", (void*)color, (void*)outs[0], (void*)outs[1], (void*)depth, (void*)mvs);
            rc = pDispatch(&ctx, &fg.header);
            g_trace = false;
            if (rc) { fprintf(stderr, "frame generation dispatch rc=%u\n", rc); return 9; }
            g.cl->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            g.cl->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, qb, 0);
            g.run();
            UINT64* t = nullptr; CHECK(qb->Map(0, nullptr, (void**)&t)); if (fr >= 2) ms += double(t[1] - t[0]) * 1000.0 / freq; qb->Unmap(0, nullptr);
        }
        gen = download(g, out, W, H, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (N > 1) {
            for (int k = 0; k < N; k++) {
                auto gk = download(g, outs[k], W, H, outState[k]);
                int base = (FRAMES - 2) * speed, best = -1; double be = 1e9;
                for (int s = 0; s <= speed; s++) {
                    std::vector<uint8_t> ref; image(ref, W, H, base + s);
                    double e = mad(gk, ref, W, H, 32); if (e < be) { be = e; best = s; }
                }
                double want = (double)speed * (k + 1) / (N + 1);
                // static scene: exact; moving: right position, error in the range of the stock single frame
                bool ok = fabs(best - want) < 0.51 && be < (speed ? 6.0 : 2.0);
                printf("  output[%d]: best match = previous + %d px (error %.2f), expected +%.1f  %s\n", k, best, be, want, ok ? "PASS" : "FAIL");
                failures += !ok;
            }
        }
        const UINT margin = 32;
        if (speed == 0) {
            double e = mad(gen, img, W, H, margin);
            bool ok = e < 2.0;
            printf("static scene: mean |generated - input| = %.3f /255  %s   (GPU %.3f ms/frame)\n", e, ok ? "PASS" : "FAIL", ms / (FRAMES - 2));
            failures += !ok;
        } else {
            std::vector<uint8_t> half0, halfMid, halfEnd;
            image(half0, W, H, (FRAMES - 2) * speed);              // previous frame
            image(halfMid, W, H, (FRAMES - 2) * speed + speed / 2); // ideal interpolated frame
            image(halfEnd, W, H, (FRAMES - 1) * speed);            // current frame
            double e0 = mad(gen, half0, W, H, margin), em = mad(gen, halfMid, W, H, margin), e1 = mad(gen, halfEnd, W, H, margin);
            bool ok = N > 1 || (em < 0.6 * std::min(e0, e1) && em < 12.0);   // N > 1: checked per output above
            printf("moving scene (+%d px/frame): error vs previous %.2f, vs half-way %.2f, vs current %.2f  %s   (GPU %.3f ms/frame)\n",
                   speed, e0, em, e1, ok ? "PASS" : "FAIL", ms / (FRAMES - 2));
            failures += !ok;
            if (dump) {
                write_ppm((std::string(dump) + "_generated.ppm").c_str(), gen, W, H);
                write_ppm((std::string(dump) + "_ideal.ppm").c_str(), halfMid, W, H);
            }
        }
    }
    pDestroy(&ctx, nullptr);
    if (debug) {
        ID3D12InfoQueue* iq = nullptr; int errs = 0;
        if (SUCCEEDED(g.dev->QueryInterface(IID_PPV_ARGS(&iq)))) {
            for (UINT64 i = 0; i < iq->GetNumStoredMessages(); i++) {
                SIZE_T len = 0; iq->GetMessage(i, nullptr, &len); std::vector<char> b(len); auto* m = (D3D12_MESSAGE*)b.data();
                if (SUCCEEDED(iq->GetMessage(i, m, &len)) && m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR) { if (errs++ < 10) printf("  D3D12 %s: %.*s\n", m->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION ? "CORRUPTION" : "ERROR", (int)m->DescriptionByteLength, m->pDescription); }
            }
            iq->Release();
        }
        printf("debug layer: %d errors\n", errs);
        failures += errs > 0;
    }
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}

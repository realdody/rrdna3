// testutil.h - D3D12 helpers shared by the frame generation test tools
#pragma once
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
#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { fprintf(stderr, "FAILED 0x%08lX: %s (line %d)\n", (unsigned long)hr_, #x, __LINE__); exit(10); } } while (0)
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


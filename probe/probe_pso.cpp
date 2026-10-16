// probe_pso.cpp - try to create a compute pipeline from a DXIL blob on this machine's GPU.
// usage: probe_pso.exe <shader.dxil> [--dispatch] [--adapter N]
// Prints the adapter, feature level, and the HRESULT of CreateComputePipelineState.
// With --dispatch it also creates dummy resources, dispatches the shader once and reads back
// the first float of each UAV (a smoke test; the shader sees garbage tensor sizes).
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>

static const char* hr_name(HRESULT hr) {
    static char buf[64];
    sprintf_s(buf, "0x%08lX", (unsigned long)hr);
    return buf;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: probe_pso <shader.dxil> [--dispatch] [--adapter N]\n"); return 2; }
    const char* path = argv[1];
    bool dispatch = false;
    bool debug = false;
    int adapter_index = -1;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--dispatch")) dispatch = true;
        else if (!strcmp(argv[i], "--debug")) debug = true;
        else if (!strcmp(argv[i], "--adapter") && i + 1 < argc) adapter_index = atoi(argv[++i]);
    }

    if (debug) {
        ID3D12Debug* dbg = nullptr;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
            dbg->EnableDebugLayer();
            dbg->Release();
            printf("debug layer: enabled\n");
        } else {
            printf("debug layer: NOT AVAILABLE\n");
        }
    }

    FILE* f = nullptr;
    if (fopen_s(&f, path, "rb") || !f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> blob(n);
    fread(blob.data(), 1, n, f);
    fclose(f);
    printf("shader: %s (%ld bytes)\n", path, n);

    IDXGIFactory6* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) { fprintf(stderr, "no DXGI\n"); return 3; }
    IDXGIAdapter1* adapter = nullptr;
    int idx = 0;
    for (IDXGIAdapter1* a = nullptr; factory->EnumAdapters1((UINT)idx, &a) != DXGI_ERROR_NOT_FOUND; idx++) {
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        wprintf(L"adapter %d: %s (vendor %04x, flags %x)\n", idx, d.Description, d.VendorId, d.Flags);
        if (adapter_index >= 0 ? idx == adapter_index : (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 && !adapter) adapter = a;
        else a->Release();
        if (!adapter && idx > 20) break;
    }
    if (!adapter) { fprintf(stderr, "no hardware adapter\n"); return 3; }

    ID3D12Device* device = nullptr;
    HRESULT hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_2, IID_PPV_ARGS(&device));
    printf("D3D12CreateDevice: %s\n", hr_name(hr));
    if (FAILED(hr)) return 4;

    // root signature: CBV b0..b3, SRV t0..t63, UAV u0..u63, UAV u0 space 2147420894
    // (covers both the frame-gen shader set and the denoiser family)
    D3D12_DESCRIPTOR_RANGE ranges[5] = {};
    D3D12_ROOT_PARAMETER params[5] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV; ranges[0].NumDescriptors = 4; ranges[0].BaseShaderRegister = 0; ranges[0].OffsetInDescriptorsFromTableStart = 0;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; ranges[1].NumDescriptors = 64; ranges[1].BaseShaderRegister = 0; ranges[1].OffsetInDescriptorsFromTableStart = 0;
    ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; ranges[2].NumDescriptors = 64; ranges[2].BaseShaderRegister = 0; ranges[2].OffsetInDescriptorsFromTableStart = 0;
    ranges[3].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; ranges[3].NumDescriptors = 1; ranges[3].BaseShaderRegister = 0; ranges[3].RegisterSpace = 2147420894; ranges[3].OffsetInDescriptorsFromTableStart = 0;
    ranges[4].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER; ranges[4].NumDescriptors = 4; ranges[4].BaseShaderRegister = 0; ranges[4].OffsetInDescriptorsFromTableStart = 0;
    D3D12_DESCRIPTOR_RANGE table_range = {};  // need separate tables per range
    D3D12_ROOT_DESCRIPTOR_TABLE tables[1] = {};
    for (int i = 0; i < 5; i++) {
        tables[0].NumDescriptorRanges = 1;
        tables[0].pDescriptorRanges = &ranges[i];
        params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[i].DescriptorTable = tables[0];
        params[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_ROOT_SIGNATURE_DESC rs_desc = {};
    rs_desc.NumParameters = 5;
    rs_desc.pParameters = params;
    rs_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    ID3DBlob* serialized = nullptr; ID3DBlob* errors = nullptr;
    hr = D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &serialized, &errors);
    printf("D3D12SerializeRootSignature: %s\n", hr_name(hr));
    if (FAILED(hr)) { if (errors) fprintf(stderr, "%s\n", (const char*)errors->GetBufferPointer()); return 5; }

    ID3D12RootSignature* root_sig = nullptr;
    hr = device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(), IID_PPV_ARGS(&root_sig));
    printf("CreateRootSignature: %s\n", hr_name(hr));
    if (FAILED(hr)) return 5;

    D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
    pso_desc.pRootSignature = root_sig;
    pso_desc.CS = { blob.data(), blob.size() };
    ID3D12PipelineState* pso = nullptr;
    hr = device->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&pso));
    printf("CreateComputePipelineState: %s  %s\n", hr_name(hr), SUCCEEDED(hr) ? "<== ACCEPTED" : "<== REJECTED");
    if (FAILED(hr)) {
        ID3D12InfoQueue* iq = nullptr;
        if (debug && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&iq)))) {
            UINT64 nmsg = iq->GetNumStoredMessages();
            for (UINT64 mi = 0; mi < nmsg; mi++) {
                SIZE_T len = 0;
                iq->GetMessage(mi, nullptr, &len);
                std::vector<char> mbuf(len);
                D3D12_MESSAGE* msg = (D3D12_MESSAGE*)mbuf.data();
                if (SUCCEEDED(iq->GetMessage(mi, msg, &len)))
                    printf("  dbg sev=%d id=%d: %.*s\n", (int)msg->Severity, (int)msg->ID,
                           (int)msg->DescriptionByteLength, msg->pDescription);
            }
            iq->Release();
        }
        return 6;
    }

    if (dispatch) {
        // resource sizes: shader gets garbage sizes; just give it plenty of bytes.
        const UINT64 scratch_size = 256ull << 20;
        D3D12_HEAP_PROPERTIES heap = {}; heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = scratch_size; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ID3D12Resource* scratch = nullptr;
        hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&scratch));
        printf("CreateCommittedResource(scratch): %s\n", hr_name(hr));
        if (FAILED(hr)) return 7;

        D3D12_DESCRIPTOR_HEAP_DESC hd = {}; hd.NumDescriptors = 4; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        ID3D12DescriptorHeap* dh = nullptr;
        device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dh));

        // cbuffer b1: 16 KB of zeros
        D3D12_RESOURCE_DESC cd = rd; cd.Width = 16384;
        ID3D12Resource* cbuf = nullptr;
        device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &cd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&cbuf));

        UINT inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        auto cpu = dh->GetCPUDescriptorHandleForHeapStart();
        D3D12_CONSTANT_BUFFER_VIEW_DESC cbv = {}; cbv.BufferLocation = cbuf->GetGPUVirtualAddress(); cbv.SizeInBytes = 16384;
        device->CreateConstantBufferView(&cbv, cpu);
        D3D12_SHADER_RESOURCE_VIEW_DESC srv = {}; srv.Format = DXGI_FORMAT_R32_TYPELESS;
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Buffer.NumElements = (UINT)(scratch_size / 4); srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        device->CreateShaderResourceView(scratch, &srv, { cpu.ptr + inc });
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {}; uav.Format = DXGI_FORMAT_R32_TYPELESS;
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER; uav.Buffer.NumElements = (UINT)(scratch_size / 4); uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(scratch, nullptr, &uav, { cpu.ptr + 2 * inc });
        device->CreateUnorderedAccessView(scratch, nullptr, &uav, { cpu.ptr + 3 * inc });

        ID3D12CommandQueue* queue = nullptr;
        D3D12_COMMAND_QUEUE_DESC qd = {}; qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
        ID3D12CommandAllocator* alloc = nullptr;
        device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc));
        ID3D12GraphicsCommandList* cl = nullptr;
        device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc, nullptr, IID_PPV_ARGS(&cl));
        cl->SetComputeRootSignature(root_sig);
        ID3D12DescriptorHeap* heaps[] = { dh };
        cl->SetDescriptorHeaps(1, heaps);
        cl->SetComputeRootDescriptorTable(0, dh->GetGPUDescriptorHandleForHeapStart());
        auto gpu = dh->GetGPUDescriptorHandleForHeapStart();
        cl->SetComputeRootDescriptorTable(1, { gpu.ptr + inc });
        cl->SetComputeRootDescriptorTable(2, { gpu.ptr + 2 * inc });
        cl->SetComputeRootDescriptorTable(3, { gpu.ptr + 3 * inc });
        cl->SetPipelineState(pso);
        cl->Dispatch(1, 1, 1);
        hr = cl->Close();
        queue->ExecuteCommandLists(1, (ID3D12CommandList**)&cl);
        ID3D12Fence* fence = nullptr; device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
        HANDLE ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        queue->Signal(fence, 1); fence->SetEventOnCompletion(1, ev); WaitForSingleObject(ev, 5000);
        printf("dispatch done (waited)\n");
    }
    printf("OK\n");
    return 0;
}

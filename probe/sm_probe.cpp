// sm_probe.cpp - what is this device's maximum shader model?
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>

int main() {
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 1;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        adapter->GetDesc1(&d);
        if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break;
        adapter->Release();
        adapter = nullptr;
    }
    if (!adapter) return 2;
    D3D_FEATURE_LEVEL levels[2] = { D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_0 };
    for (int li = 0; li < 2; li++) {
        D3D_FEATURE_LEVEL fl = levels[li];
        ID3D12Device* device = nullptr;
        HRESULT hr = D3D12CreateDevice(adapter, fl, IID_PPV_ARGS(&device));
        if (FAILED(hr)) { printf("FL %04x: create failed %08lx\n", fl, (unsigned long)hr); continue; }
        D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_8 };
        hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
        printf("FL %04x: max shader model = %d.%d (hr %08lx)\n", fl, (sm.HighestShaderModel >> 4) & 0xF, sm.HighestShaderModel & 0xF, (unsigned long)hr);
        device->Release();
    }
    adapter->Release();
    factory->Release();
    return 0;
}

# Ray Regeneration (FSR 4 ML denoiser) on RDNA3

This is the toolchain that makes AMD's machine-learning **Ray Regeneration** denoiser
(`amd_fidelityfx_denoiser_dx12.dll`, FidelityFX SDK 2.3 / Ray Regeneration 1.2) run on
**RDNA3** GPUs (tested on an RX 7800 XT). This project rewrites AMD's shaders to **FP16** wave-matrix code with software FP8↔FP16
conversion, and patches the DLL's FP8 capability gate so the feature arms on RDNA3.

## Install process

Simply download the DLL from the latest release here https://github.com/realdody/rrdna3/releases and throw it into your game's binary folder, it should ask you to replace the existing DLL.


## Instructions for building the DLL yourself

1. **Extract** every DXBC shader container from the DLL:

   ```
   python extract_containers.py amd_fidelityfx_denoiser_dx12.dll containers
   ```

2. **Classify** which containers use AMD "shader intrinsics" (needed for the bulk build):

   ```
   python decode_wmma.py containers wmma.json
   ```

3. **Rewrite + probe.** For every container this converts:
   - FP8 matrix loads/stores → F16 container construction / software quantization,
   - `MulAcc F32x16x16 FP8xFP8` → `F32x16x16 F16` (same magic protocol, swapped opcode),
   - the explicit `Float8Cvt` conversion markers → integer FP8↔F16 conversion code,
   - FP8 element fills / copies / lengths retargeted to F16/F32,

   then asks the real driver compiler to build each pipeline (`probe/probe_pso.exe`, run
   once first: `probe\build.bat`):

   ```
   python build_replacements.py            # bulk, using wmma.json
   python build_replacements.py <hash>...  # or specific containers
   ```

   Output: `out/<hash>.f16.dxil` and a patcher-ready copy in `replacements/<hash>.dxil`.

4. **Patch the DLL** — the rewritten containers are appended to a new `.mld16` section, each
   container's `(size, pointer)` record is rewired, and the FP8 capability gate is fixed
   (the wave-matrix property scan is bypassed and the `CheckSupport` failure branches are
   removed; the interface-acquire check is kept):

   ```
   python patch_deno_dll.py --ignore-fp8-check amd_fidelityfx_denoiser_dx12.dll amd_fidelityfx_denoiser_dx12.f16.dll replacements
   ```

5. **Verify**:

   ```
   python verify_deno_dll.py amd_fidelityfx_denoiser_dx12.f16.dll replacements
   ```

## Requirements

- Windows, an RDNA3 AMD GPU with a recent driver, Python 3.
- Visual Studio with C++ build tools (for the probes) and the Windows SDK `dxc.exe`
  (`DXC` env var overrides the default path).
- A  copy of AMD's Ray Regeneration 1.2 DLL.

## Testing

Tested in Crimson Desert on a 7800XT.

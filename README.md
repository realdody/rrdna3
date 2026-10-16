# Ray Regeneration (FSR 4 ML denoiser) on RDNA3

This is the toolchain that makes AMD's machine-learning **Ray Regeneration** denoiser
(`amd_fidelityfx_denoiser_dx12.dll`, FidelityFX SDK 2.3 / Ray Regeneration 1.2) run on
**RDNA3** GPUs (tested on an RX 7800 XT). The shipped DLL contains FP8 wave-matrix shaders
which the RDNA3 driver refuses to compile (pipeline creation fails / device removed). This
project rewrites those shaders to **FP16** wave-matrix code with software FP8↔FP16
conversion, and patches the DLL's FP8 capability gate so the feature arms on RDNA3.

What runs in the DLL: an ML denoiser (`mld_base_v0_wmma_fp8_*`) — à-trous filters, a U-Net
and tile encoders — plus helper passes that contain no AMD intrinsics and are left untouched.

## Pipeline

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

   then asks the *real driver compiler* to build each pipeline (`probe/probe_pso.exe`, run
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
- A legally obtained copy of the denoiser DLL — **no AMD or game binaries are distributed
  here**.

## Testing

Ray Regeneration 1.2 ships in FFX SDK 2.3 and (at the time of writing) is exposed by
Crimson Desert. Swap the patched DLL in as `amd_fidelityfx_denoiser_dx12.dll` (keep the
original backed up). Notes:

- The first launch compiles the rewritten pipelines with the driver — expect several minutes
  of compile the first time; afterwards the driver caches them (later launches are quick).
- Single-player games only.
- On an RX 7800 XT the game's own denoiser ran ~69 fps and Ray Regeneration ~28 fps; the ML
  pass trades frame rate for sharper shadows and better AO/GI, and, as on other vendors'
  hardware in this title, leaves some grain in very dark areas — that is the technology's
  trade-off, not specific to RDNA3.

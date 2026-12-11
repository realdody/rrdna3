# FSR 4.0.2 ML Frame Generation on RDNA3 (FP8 → FP16 wave-matrix)

Ports the ML frame-generation path of `amd_fidelityfx_framegeneration_dx12.dll` **4.0.2.4555**
to GPUs without FP8 wave-matrix hardware (RDNA3), and opens the availability gates.

## What is in the DLL

- 486 shader containers; the ML frame interpolator is `mlfi_{4k,8k}_pass*` (two model variants).
- 156 of them use AMD wave-matrix intrinsics. Most are already **F16** WMMA, which RDNA3 has.
- **32 use FP8**: passes 156–186 (16 per variant). Their operations:
  - FP8 A/B matrix loads (weights from `t0`, activations from `u0`)
  - FP8 MulAcc
  - Acc→FP8 saturating copies, FP8 copies
  - FP8 B stores
- pass156 is an F16 pass whose epilogue quantizes to FP8. A classifier that only counts phase-1
  immediates misses it, and the network output is then garbage. `classify.py` uses the
  rewriter's own complete FP8 check instead.

## Rewrite (`rewrite_fg.py`, flavor `fast`)

An FP8 container is kept as an F16 container holding exactly E4M3-representable values:

| FP8 operation | replacement |
|---|---|
| A/B load | Native **U8** matrix load (same memory layout; lane *l* gets row/column *l*'s 16 bytes in regs 0..3), then E4M3→F16 bit conversion (mask/add/shift + one `half` ×256, exact incl. subnormals) |
| MulAcc FP8×FP8 | MulAcc F16×F16 (F32 accumulate) |
| Acc→FP8 (sat) | Acc rounded onto the E4M3 grid in f32 (clamp 448, quantum from exponent, `round_ne`), then the native Acc→F16 copy |
| FP8 copies | F16 copies |
| FP8 B store | Exact F16→E4M3 encoding, native **U8** matrix store |

No LDS, no barriers, no lookup tables, no extra control flow.

### What went wrong with Ray Regeneration (and is avoided here)

- **Integer emulation of float conversion.** That meant ~40 ops per FP8→F32 and ~60 per F32→FP8,
  under a self-imposed "no 16-bit math" rule, even though the shaders were compiled with native
  16-bit types.
- **The "speed-up" was a 256-entry LDS lookup table built at shader entry.** It used
  `SV_GroupThreadID.x` as the lane, which in 8×8 groups is 0..7, so most of the table was never
  written. The output was ugly because shaders read uninitialised LDS.
- **Accumulator stores went through 16 KB of LDS plus a barrier per store.** That cost occupancy.
- **Hand-written buffer loads replaced the driver's matrix loads.** On WMMA-heavy passes, plain
  loads alone are slower than the driver's own matrix loads, even with no conversion at all;
  this was measured here.
- **The "probe" never enabled the AMD extension.** It compiled the intrinsics as ordinary atomics,
  so it validated nothing.

## Gates (`patch_fg_dll.py`)

- `ffxProvider_MLFrameGeneration::IsSupported` requires Windows 11, Shader Model 6.6, and
  `EnableAMDExtensions`. The last of these needs a 16×16×16 FP8×FP8 entry in the driver's
  wave-matrix property list. RDNA3 lists only F16 and int8/int4, and `CheckSupport(0x20)`
  returns `E_NOINTERFACE`.
- `ffxProvider_MLFrameGenerationSwapChain::IsSupported` requires AMD family `0x98` (GFX12/RDNA4).

The patcher has three gate modes:

- `--gate any` (default):
  - Bypasses the scan and the `CheckSupport` failures, and opens the swapchain gate.
  - Also reports success when the AMD extension is missing or `Enable()` fails.
  - **The feature is offered on every GPU** with Windows 11 and SM 6.6.
  - Frames are only correct where AMD's WMMA intrinsics exist (RDNA3/RDNA4). Other GPUs will
    run the intrinsic atomics as plain atomics and produce garbage.
- `--gate rdna3`: same, but a missing extension or failed `Enable()` still means unsupported.
- `--gate none`: shaders only.

## Build & test

Requirements:
- Python 3 with numpy, capstone and pefile.
- Visual Studio C++ (to build the test tools).
- The Windows SDK `dxc.exe` and `dxcompiler.dll`.
- The RDNA3 GPU itself, for the tests.

```
fg\harness\build.bat & fg\ffxtest\build.bat
python fg/build_fg.py amd_fidelityfx_framegeneration_dx12.dll [--gate any|rdna3] [--skip-tests]
fg\ffxtest\ffxrun.exe fg\dist\amd_fidelityfx_framegeneration_dx12.dll 4.0.2 1920 1080
```

What runs during the build and test:

- `harness.exe` enables the AMD extension exactly like the DLL does (GUIDs taken from it).
  `harness info` prints the driver's wave-matrix property list.
- `test_micro.py`: HLSL kernels emitting the same intrinsic sequences, checked against numpy:
  - native F16 GEMM
  - all E4M3 codes through the A and B paths
  - 1M quantization cases (ties, subnormals, saturation, inf/NaN)
  - FP8 round trips and FP8 GEMM
- `test_passes.py`: every rewritten shader against a `ref16` build of the same shader.
  - `ref16` uses the driver's native F16 loads/stores on an F16 expansion of the data and an
    independent integer quantizer.
  - Run with 4 seeds/grids, including tiles straddling the tensor bounds (masked epilogue).
  - Must be bit-identical.
- `ffxrun.exe`: real frame generation through the FFX API (manual dispatch).
  - Static scene must be reproduced exactly.
  - Moving scene must land half-way.

## Results (RX 7800 XT)

- All 32 shaders are bit-identical to the native-F16 reference. Together they are about
  0.92× the GPU time of that reference: they read half the bytes.
- Passes 166, 176 and 186 are slower (1.4–1.9×). There every WMMA needs freshly converted
  weights.
- Possible next step: pre-convert the FP8 weights to F16 inside the DLL.
- Real ML frame generation, GPU time per generated frame:

| Resolution | Static scene | Moving scene vs half-way | GPU time |
|---|---|---|---|
| 1080p | exact | 0.06/255 | 2.9 ms |
| 1440p | exact | 0.10/255 | 4.5 ms |
| 4K | exact | 0.09/255 | 8.3 ms |
| 8K | exact | 0.09/255 | 27 ms |

## Multi frame generation (`fg/mfg`)

AMD's 4.0.2 providers ignore `numGeneratedFrames > 1`; they only ever fill `outputs[0]`. The ML
pipeline is:
1. Prepare: dilate, forward motion, and splats of the flow to t = ½.
2. Network passes 0–189 (time-dependent only through those splats).
3. `pass190`, the final compositor. It warps the previous and current frames with the
   network's flows to t = ½ and blends 4 candidates plus their average with per-pixel network
   weights.

**Shared optical flow:** the network runs once (t = ½). For each other frame only `pass190` runs
again, as a variant built by `make_pass190.py`:
- frame-0 flows ×2t, frame-1 flows ×2(1−t);
- each rgb0/rgb1 weight pair tilted (1−t) : t, keeping its sum;
- the average term becomes (1−t)·rgb0 + t·rgb1.

At t = ½ the variant equals the original.

Feeding the network flows splatted to t ≠ ½ instead does not work past the midpoint: the model
is anchored on the previous frame.

**Shim** (`shim.cpp`):
- It is built as `amd_fidelityfx_framegeneration_dx12.dll`.
- It loads the patched AMD DLL renamed to `amd_fidelityfx_framegeneration_dx12_ml.dll`, so the
  name prefix that OptiScaler matches on still fits.
- On `ffxDispatch` with N = 2..4 it forwards N = 1, hooks the provider's own pass190 dispatch
  (bindings live, frame history not yet advanced), and re-dispatches the variants into
  `outputs[0]`, copying each to `outputs[k]`. `outputs[k]` is the frame at time (k+1)/(N+1).
- It exports `ffxMfgMaxGeneratedFrames()` (= 4) for callers.
- Set `FFX_MFG_LOG=1` for debug output.

**Custom DLSSG** (`fg/dlssg`, what to use with OptiScaler): an `nvngx_dlssg` replacement.
- It drives the ML provider directly and contains the same pass190 hook.
- On `DLSSG.MultiFrameIndex` 1 it runs prepare plus one ML dispatch, rendering every frame of
  the set into its own textures. Each evaluate copies its frame out.
- It reports `DLSSG.MultiFrameCountMax` = 5 (up to 6�). Its frames don't go through FFX's
  4 outputs, so this is not limited by them.
- Install: copy `fg/dist/custom/FSR4 MFG` into `OptiScaler\custom`, then choose it as the
  FG Nvngx. It logs to `dlssg_fsr4_mfg.log` next to the DLL.
- The FFX API shim (`fg/mfg/shim.cpp`) remains for callers that pass `numGeneratedFrames > 1`
  themselves.

`dlssgrun <nvngx_dlssg.dll> --frames N --debug` drives the custom DLSSG the way Streamline does
(one evaluate per generated frame).

`ffxrun --frames N [--opti] [--debug]` checks every output's position, under the D3D12 debug
layer if asked.

GPU time per real frame, RX 7800 XT, with N generated frames:

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1080p | 3.0 ms | 3.3 ms | 3.3 ms | 3.6 ms |
| 1440p | 4.6 ms | 4.9 ms | 4.9 ms | 5.4 ms |
| 4K | 8.3 ms | 9.5 ms | 9.6 ms | 10.2 ms |

Build: `python fg/mfg/build_mfg.py` (after `fg/build_fg.py`) → `fg/dist/mfg/`.

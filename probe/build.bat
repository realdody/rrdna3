@echo off
rem build.bat - compile the D3D12 probes with the Visual Studio toolchain.
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSDIR=%%i
if not defined VSDIR (
    echo Visual Studio with C++ build tools not found - open a Developer Command Prompt and run:
    echo   cl /O2 /EHsc probe_pso.cpp /link d3d12.lib dxgi.lib dxguid.lib
    exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /W3 "%~dp0probe_pso.cpp" /Fe:"%~dp0probe_pso.exe" /Fo:"%~dp0probe_pso.obj" /link d3d12.lib dxgi.lib dxguid.lib
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /W3 "%~dp0sm_probe.cpp" /Fe:"%~dp0sm_probe.exe" /Fo:"%~dp0sm_probe.obj" /link d3d12.lib dxgi.lib dxguid.lib
if errorlevel 1 exit /b 1
echo built probe_pso.exe and sm_probe.exe

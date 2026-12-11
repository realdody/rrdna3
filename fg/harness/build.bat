@echo off
rem build.bat - compile the D3D12 test harness with the Visual Studio toolchain.
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSDIR=%%i
if not defined VSDIR (
    echo Visual Studio with C++ build tools not found
    exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /W3 /std:c++17 "%~dp0harness.cpp" /Fe:"%~dp0harness.exe" /Fo:"%~dp0harness.obj" /link d3d12.lib dxgi.lib
if errorlevel 1 exit /b 1
echo built harness.exe

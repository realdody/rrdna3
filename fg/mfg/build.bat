@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /W3 /std:c++17 /LD "%~dp0shim.cpp" /Fe:"%~dp0amd_fidelityfx_framegeneration_dx12.dll" /Fo:"%~dp0shim.obj" /link d3d12.lib || exit /b 1

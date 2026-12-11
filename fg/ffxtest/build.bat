@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /W3 /std:c++17 "%~dp0ffxtest.cpp" /Fe:"%~dp0ffxtest.exe" /Fo:"%~dp0ffxtest.obj" /link d3d12.lib dxgi.lib || exit /b 1
cl /nologo /O2 /EHsc /W3 /std:c++17 "%~dp0ffxrun.cpp" /Fe:"%~dp0ffxrun.exe" /Fo:"%~dp0ffxrun.obj" /link d3d12.lib dxgi.lib || exit /b 1
cl /nologo /O2 /EHsc /W3 /std:c++20 "%~dp0dlssgrun.cpp" /Fe:"%~dp0dlssgrun.exe" /Fo:"%~dp0dlssgrun.obj" /link d3d12.lib dxgi.lib || exit /b 1

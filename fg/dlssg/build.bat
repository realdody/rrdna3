@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /W3 /std:c++20 /LD "%~dp0dlssg_fsr4.cpp" /Fe:"%~dp0nvngx_dlssg.dll" /Fo:"%~dp0dlssg_fsr4.obj" /link d3d12.lib || exit /b 1

@echo off
rem Show the patched SASS (patched instructions in green), then run the patched cubin.
rem
rem   run_patched.bat <patched.cubin> [cubin_runner options...]
rem
rem   e.g. run_patched.bat ..\EOSS_Base\eoss-framework\testKernel.cubin.patched
rem        run_patched.bat k.cubin.patched --kernel _Z3addffPf --grid 32 --block 2 --arg f32:5 --arg f32:6 --arg buf:f32[64]
rem
rem Set ORIG=<path> if the original isn't <patched> minus ".patched".
setlocal
set HERE=%~dp0
if "%~1"=="" (
    echo usage: run_patched.bat ^<patched.cubin^> [cubin_runner options...]
    exit /b 1
)

if not exist "%HERE%cubin_runner.exe" (
    echo [build] cubin_runner.exe
    pushd "%HERE%"
    nvcc -O2 cubin_runner.cpp -o cubin_runner.exe -lcuda || (popd & exit /b 1)
    popd
)

set PY=%HERE%..\EOSS_Base\eoss-framework\.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
set FORCE_COLOR=1
if defined ORIG (
    "%PY%" "%HERE%sass_diff.py" "%~1" --orig "%ORIG%"
) else (
    "%PY%" "%HERE%sass_diff.py" "%~1"
)

echo.
echo ===================== run =====================
"%HERE%cubin_runner.exe" %*
exit /b %ERRORLEVEL%

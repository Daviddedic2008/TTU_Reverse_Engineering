Set-Location C:\TTU_Reverse_Engineering\hploc
Write-Host "=== Bistro, 30 views ==="
& .\start\start_test.exe scenes\bistro.bin scenes\bistro_fly.txt start\ttu_start.patched.cubin 30 1024 2>&1 | Tee-Object -FilePath start\bistro.log
Write-Host "=== Power Plant, 30 views ==="
& .\start\start_test.exe scenes\powerplant.bin scenes\powerplant_fly.txt start\ttu_start.patched.cubin 30 1024 2>&1 | Tee-Object -FilePath start\powerplant.log
"done" | Out-File start\start.done

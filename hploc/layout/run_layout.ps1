Set-Location C:\TTU_Reverse_Engineering\hploc
Write-Host "=== Glass dragon, 30 views ==="
& .\layout\layout_test.exe ..\scenes\cornell_glassdragon.bin layout\glassdragon_views.txt start\ttu_start.patched.cubin 30 1024 2>&1 | Tee-Object -FilePath sweep_logs\layout_dragon.log
Write-Host "=== Bistro, 30 views ==="
& .\layout\layout_test.exe scenes\bistro.bin scenes\bistro_fly.txt start\ttu_start.patched.cubin 30 1024 2>&1 | Tee-Object -FilePath sweep_logs\layout_bistro.log
"done" | Out-File layout\layout.done

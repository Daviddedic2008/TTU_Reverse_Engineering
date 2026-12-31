O="C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0"
timeout 300 nvcc -O2 -Xcompiler -O2 -std=c++17 -I"$O/include" $1.cu $(ls ../cpu_builder/encode_check.cpp ../rt_format/blas.cpp 2>/dev/null) -o $1.exe -lcuda -ladvapi32 2>&1 | grep -i "error"; rm -f $1.exp $1.lib

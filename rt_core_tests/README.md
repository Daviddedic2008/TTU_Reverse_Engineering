# RT core tests

Small benchmarks of what the RT core spends on triangle blocks. All but `kplace.cu` build their own trees and trace them with `../qploc/compiled/ttu_trace.cubin`.

| File | Question |
|---|---|
| `kbits.cu` | does decoding a block cost more when its vertices use more bits? |
| `kcold.cu` | does the packing cost more when blocks come from memory, not cache? |
| `kspec.cu` | does the untested content of a block cost anything? |
| `kplace.cu` | on which parts of the GPU do small launches land? (no tracing) |

The usage is at the top of each file.

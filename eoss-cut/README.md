# eoss-cut

The benchmark traces rays with raw RT-core (TTU) instructions, which `nvcc` cannot produce. EOSS encodes them, and `patch.py` writes them into a
compiled CUDA kernel. **Running the benchmark only needs `ttu_trace_status.cubin`.** The rest is here to show, and check, how it was made.

| File | What it is |
|---|---|
| `ttu_trace_status.cubin` | the finished trace kernel, loaded by `bench` |
| `placeholder.cu`, `placeholder.cubin` | the kernel before patching: markers and a run of filler instructions to overwrite |
| `patch.py` | the patcher: loads the ray, starts the traversal, reads the hit and the status words |
| `eoss/` | EOSS, cut to the code that `patch.py` runs |
| `isa_89.json` | EOSS's instruction description for SM 8.9, cut to the 10 instruction types used |

Check it (needs Python 3.10+ and `cuobjdump` from the CUDA toolkit in PATH):

```
python3 patch.py        # prints "identical to ttu_trace_status.cubin"
```

## The cut

- Functions, classes and constants that `patch.py` never uses are removed. Branches it never takes raise `NotImplementedError("cut")`.
- The encoder's rule checking is off and removed; the byte-for-byte check above replaces it.
- `isa_89.json` went from 60 MB to 10 KB: only `mov` (3 forms), `nop`, `ttuopen`, `ttumacrofuse`, `ttust`, `ttugo` and `ttuld` (2 forms), and only the fields
  the encoder reads.
- Removed: other GPU generations, the command line and text interfaces, measurement campaigns, plots, tests.

So this is not a general EOSS: it encodes these 10 instruction types only. EOSS is MIT-licensed (per its `pyproject.toml`); the full version is in `EOSS_Base/` on the
other branches.

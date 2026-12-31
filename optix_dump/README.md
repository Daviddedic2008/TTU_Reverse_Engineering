# OptiX traversal code

`optix_elfscan.cpp` extracts OptiX's own traversal code when a pipeline is created. [FINDINGS.md](FINDINGS.md) says how OptiX builds the RT core control words
from the ray flags, and covers the experiments with stopping at the first hit (no effect so far).

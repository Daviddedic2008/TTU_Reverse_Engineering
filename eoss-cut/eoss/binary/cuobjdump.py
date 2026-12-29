"""Canonical cuobjdump/nvdisasm subprocess wrappers and SASS dump parsing.

Resolution order for the cuobjdump binary: ``$CUOBJDUMP`` environment
variable, then ``shutil.which``, then ``/usr/local/cuda/bin/cuobjdump``.
"""

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional

def cuobjdump_path() -> str:
    """Resolve the cuobjdump executable path."""
    env = os.environ.get("CUOBJDUMP")
    if env:
        raise NotImplementedError("cut")
    found = shutil.which("cuobjdump")
    if found:
        return found
    raise NotImplementedError("cut")

def get_sass_dump(binary_path: str, timeout: int = 120) -> str:
    """Run ``cuobjdump -sass`` and return stdout. Raises RuntimeError on failure."""
    result = subprocess.run(
        [cuobjdump_path(), "-sass", str(binary_path)],
        capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        raise NotImplementedError("cut")
    return result.stdout

# ---------------------------------------------------------------------------
# SASS dump parsing
# ---------------------------------------------------------------------------

FUNC_RE = re.compile(r"Function\s*:\s*(\S+)")
INSTR_RE = re.compile(
    r"/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/")

@dataclass
class SassInstruction:
    """One instruction line from a cuobjdump SASS dump."""

    offset: int          # SASS offset (bytes) within the function's section
    text: str            # disassembly text, e.g. "FADD R2, R5, R2"
    encoding: int        # low 64 bits of the encoding as printed (big-endian hex)
    raw_line: str

def parse_sass_instructions(sass: str, kernel_name: Optional[str] = None) -> List[SassInstruction]:
    """Parse instruction lines from a SASS dump.

    If ``kernel_name`` is given, only instructions belonging to that
    ``Function :`` block are returned.
    """
    out: List[SassInstruction] = []
    in_target = kernel_name is None
    for line in sass.split("\n"):
        fm = FUNC_RE.search(line)
        if fm:
            in_target = (kernel_name is None) or (fm.group(1) == kernel_name)
            continue
        if not in_target:
            raise NotImplementedError("cut")
        m = INSTR_RE.search(line)
        if not m:
            continue
        offset = int(m.group(1), 16)
        encoding = int(m.group(3), 16)
        # Disassembly text sits between the offset comment and encoding comment
        text = m.group(2).strip().rstrip(";").strip()
        out.append(SassInstruction(offset=offset, text=text,
                                   encoding=encoding, raw_line=line))
    return out

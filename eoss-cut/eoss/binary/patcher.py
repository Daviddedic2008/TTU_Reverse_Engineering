"""Unified binary patcher for CUDA binaries.

One implementation replacing:

* the opcode-scan patcher from VisualModifier/patch_sass.py
  (``patch_by_opcode`` with full / lower-half / opcode-only modes and
  control-field overrides),
* the generic patch-at-offset primitives from OSIRIS/patch_and_measure.py
  (``patch_at`` with an explicit :class:`PatchPolicy`, ``nop_at``).

Experiment-specific slot logic (RESET/TRIGGER/MEASURE triples) lives in
``eoss.runtime.measure``; this module is pure binary mechanics.
"""

import os
from pathlib import Path
from typing import List, Optional

from ..enc import control as ctrl
from . import elf

class BinaryPatcher:
    """Load a CUDA binary, patch instructions, write it back."""

    def __init__(self, binary_path):
        self.binary_path = Path(binary_path).resolve()
        with open(self.binary_path, "rb") as f:
            self.data = bytearray(f.read())
        self._sections: Optional[List[elf.TextSection]] = None

    # -- introspection -----------------------------------------------------

    @property
    def sections(self) -> List[elf.TextSection]:
        """All CUDA .text sections (cached)."""
        if self._sections is None:
            self._sections = elf.find_cuda_text_sections(self.data)
        return self._sections

    # -- point patching ----------------------------------------------------

    def patch_at(self, file_off: int, new: bytes,
                 policy: ctrl.PatchPolicy = ctrl.PatchPolicy.REPLACE_FULL) -> None:
        """Patch the 16-byte instruction at ``file_off`` per ``policy``."""
        ctrl.patch_at(self.data, file_off, new, policy)

    # -- opcode-scan patching (from patch_sass.py) --------------------------

    # -- output --------------------------------------------------------------

    def save(self, output_path=None, make_executable: bool = True) -> Path:
        """Write the patched binary. Returns the output path."""
        out = Path(output_path) if output_path else self.binary_path.with_suffix(
            self.binary_path.suffix + ".patched")
        with open(out, "wb") as f:
            f.write(self.data)
        if make_executable:
            os.chmod(out, 0o755)
        return out

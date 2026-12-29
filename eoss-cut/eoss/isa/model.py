"""ISA specification model: a queryable view over the per-architecture
ISA JSON produced by the offline spec stage.

Top-level JSON keys: DEFAULTS, INSTRUCTIONS, PARAMETERS, CONSTANTS,
TABLES, SCHEDULING, SHADER_TYPES, SPECIAL_REGISTERS, SPECIAL_REGISTER_ALIASES.

Each INSTRUCTIONS entry has: INSTRUCTION, OPCODE, OPCCODES (alias map),
ARGUMENTS (field -> {bits, alias, width}), CONDITIONS (with parsed AST
``tree``), PROPERTIES, PREDICATES, FORMAT (LINES/TEXT/TOKENS/FIELDS/DEFAULTS),
LATENCY_INFO.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class InstructionClass:
    """One instruction class (opcode-modifier combination) from the ISA JSON."""

    name: str
    data: dict

class ISASpec:
    """Machine-readable ISA specification for one architecture."""

    def __init__(self, data: dict, source: Optional[Path] = None, sm: Optional[str] = None):
        self._data = data
        self.source = source
        self.sm = sm
        self._instructions: Dict[str, InstructionClass] = {}
        self._opcode_index: Optional[Dict[int, List[InstructionClass]]] = None

    # -- loading ------------------------------------------------------------

    @classmethod
    def load(cls, sm=None, path=None) -> "ISASpec":
        """Load the ISA spec for an SM version (e.g. ``120``/``"120"``)
        or from an explicit JSON path."""
        if path is None:
            if sm is None:
                raise NotImplementedError("cut")
            raise NotImplementedError("cut")
        path = Path(path)
        with open(path) as f:
            data = json.load(f)
        if sm is None:
            # infer from filename json_<sm>_with_conditions.json
            raise NotImplementedError("cut")
        return cls(data, source=path, sm=str(sm) if sm else None)

    # -- top-level sections ---------------------------------------------------

    @property
    def defaults(self) -> dict:
        return self._data.get("DEFAULTS", {})

    @property
    def tables(self) -> dict:
        return self._data.get("TABLES", {})

    # -- instructions -----------------------------------------------------------

    @property
    def instructions(self) -> Dict[str, InstructionClass]:
        if not self._instructions:
            self._instructions = {
                name: InstructionClass(name, entry)
                for name, entry in self._data.get("INSTRUCTIONS", {}).items()
            }
        return self._instructions

    def get(self, name: str) -> Optional[InstructionClass]:
        return self.instructions.get(name)

    # -- opcode lookups ---------------------------------------------------------

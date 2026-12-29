#!/usr/bin/env python3
"""Constraint-aware SASS instruction encoding generator.

Creates valid instruction encodings from enriched ISA JSON definitions
with support for:
- Condition tree validation
- SIZE-based register allocation
- Latency-aware instruction scheduling
- Pipeline-based instruction generation
- Complete modifier/suffix combinations
- Configurable register values

Absorbed from OSIRIS/gpu_osiris_generator.py; bit packing comes from
``eoss.enc.bits``, scheduling enums from ``eoss.spec.data``, and the
cuobjdump invocation from ``eoss.binary.cuobjdump``.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from .bits import parse_int_literal, write_bit_segments
from ..spec import data as spec_data

@dataclass(slots=True)
class GeneratorConfig:
    """Configuration for instruction generation."""
    json_path: Path
    output_path: Path
    binary_output: Optional[Path] = None

    # Generation modes
    generate_all_variants: bool = False  # Generate all modifier combinations vs random
    random_class: bool = False  # Randomly choose one class per opcode
    encodings_per_class: int = 1  # Emit up to k distinct valid operand fills per class

    # Register configuration
    register_values: Dict[str, int] = field(default_factory=dict)  # e.g., {"R0": 0, "R1": 42}
    use_zero_registers: bool = True  # Prefer RZ/URZ when safe
    use_predicate_true: bool = True  # Prefer PT for predicates
    safe_dest_registers: Optional[Tuple[int, int]] = None  # Safe range for Rd (e.g., (24, 31) or None)
    safe_source_registers: Optional[Tuple[int, int]] = None  # Safe range for Ra, Rb, Rc (e.g., (0, 7) or None)
    all_rz: bool = False  # Force all GPRs to RZ (255) for zero side effects
    rz_gpr_only: bool = False  # Force GPRs to RZ but allow proper UR allocation (0-62)
    zero_immediates: bool = False  # Force all immediate values and non-register/predicate args to 0
    source_gpr: Optional[int] = None  # Specific GPR register for all source GPRs (e.g., 0 for R0 which holds ~1.0f)
    source_ugpr: Optional[int] = None  # Specific UGPR register for all source UGPRs
    immediate_value: Optional[int] = None  # Specific value for all immediates (overrides zero_immediates)

    # Latency and scheduling
    use_latency_info: bool = False  # Use real latencies from sm_xx_latencies.txt
    schedule_by_pipeline: bool = False  # Group by pipeline for realistic scheduling
    insert_nops: bool = False  # Insert NOPs for latency satisfaction

    # Validation and filtering
    validate_conditions: bool = True  # Only generate instructions that pass condition trees
    validate_register_sizes: bool = True  # Respect SIZE predicates for register allocation
    fail_on_invalid: bool = False  # Fail if any instruction is invalid
    filter_pipelines: Optional[Set[str]] = None  # Only generate instructions from these pipelines

    # Output options
    verbose: bool = False
    seed: Optional[int] = None
    max_instructions: Optional[int] = None  # Limit total instructions

    # Override options
    overrides: Dict[str, str] = field(default_factory=dict)
    dtype_overrides: Dict[str, str] = field(default_factory=dict)

    # Harness-aware operand policy: resource register map extracted from the
    # target harness (see eoss.runtime.regmap.RegisterMap). When set, texture/
    # surface operands target the handle/coordinate registers the harness
    # actually keeps live at the measure slot instead of hardcoded UR4/R4/R0.
    register_map: Optional[Dict[str, Any]] = None

@dataclass(slots=True)
class InstructionResult:
    """Result of generating a single instruction."""
    opcode_key: str
    instruction_name: str
    class_name: Optional[str]
    variant_id: Optional[str]  # e.g., "__RRR", "__RRI"

    argument_values: Dict[str, int]
    bytes_le: bytes

    # Validation results
    failed_conditions: List[str]
    is_valid: bool

    # Metadata
    pipeline: Optional[str] = None
    latency_cycles: Optional[int] = None
    delay: int = 0  # Stall count encoded in opex bits 105-108 (0-15 cycles)
    occupancy: Optional[int] = None
    register_allocations: Dict[str, List[int]] = field(default_factory=dict)
    static_valid: Optional[bool] = None  # None = not tested, True/False = cuobjdump result
    disasm_text: Optional[str] = None  # Disassembled mnemonic from cuobjdump

# ============================================================================
# Helper Functions
# ============================================================================

def requires_64bit_alignment(instruction_name: str) -> bool:
    """
    Determine if an instruction requires 64-bit (even-aligned) registers.

    64-bit operations include:
    - Double-precision FP: dadd, dfma, dmul, dmnmx, dsetp, dset
    - 64-bit integer/uniform: uiadd3_64, usel_64, umov_imm64, etc.
    - Wide multiply-add: uimad_wide, imad_wide (produces 64-bit result)
    - LEA instructions: uclea, ulepc (64-bit address computation)
    - Any instruction with "_64" or "imm64" in its name

    Returns True if the instruction uses 64-bit register pairs.
    """
    # Double-precision floating point operations (prefix 'd')
    fp64_prefixes = ['dadd', 'dfma', 'dmul', 'dmnmx', 'dsetp', 'dset', 'drcp', 'dsqrt']

    instr_lower = instruction_name.lower()
    for prefix in fp64_prefixes:
        if instr_lower.startswith(prefix):
            raise NotImplementedError("cut")

    # 64-bit operations identified by name patterns
    if '_64' in instr_lower or 'imm64' in instr_lower:
        raise NotImplementedError("cut")

    # Wide multiply-add (produces 64-bit result from 32-bit inputs)
    if 'imad_wide' in instr_lower:
        raise NotImplementedError("cut")

    # Uniform LEA instructions (64-bit address computation)
    if instr_lower.startswith('uclea') or instr_lower.startswith('ulepc'):
        raise NotImplementedError("cut")

    return False

# ============================================================================
# Format Field Default Value Extraction
# ============================================================================

# Pattern to match /DEFAULT_SET("value"):fieldname in TEXT strings
DEFAULT_PATTERN_WITH_VALUE = re.compile(r'/([A-Za-z0-9_]+)\("([^"]*)"\):([a-zA-Z_][a-zA-Z0-9_.]*)')
# Pattern to match /DEFAULT_SET:fieldname (no default value specified)
DEFAULT_PATTERN_NO_VALUE = re.compile(r'/([A-Za-z0-9_]+):([a-zA-Z_][a-zA-Z0-9_.]*)')

def extract_field_defaults(
    text_field: str,
    defaults: Mapping[str, Any]
) -> Dict[str, int]:
    """Extract default values for format fields from TEXT format string.

    Parses patterns like:
    - /Round1("RN"):rnd - with explicit default value
    - /Float64:srcfmt - without explicit default (use first valid from DEFAULTS)
    - /DSTFMT_U8_S8_U16_S16_U32_S32("S32"):dstfmt

    Args:
        text_field: The TEXT format string from instruction definition
        defaults: The DEFAULTS section from ISA JSON

    Returns:
        Dict mapping field names to their default values
    """
    field_defaults: Dict[str, int] = {}

    # First, find matches with explicit default values: /DEFAULT_SET("value"):fieldname
    for match in DEFAULT_PATTERN_WITH_VALUE.finditer(text_field):
        default_set_name = match.group(1)  # e.g., "Round1"
        default_value_name = match.group(2)  # e.g., "RN"
        field_name = match.group(3)  # e.g., "rnd"

        # Look up the default set in DEFAULTS
        if default_set_name in defaults:
            default_set = defaults[default_set_name]
            if isinstance(default_set, dict):
                # Handle negated values (e.g., "noftz" -> look for "noftz" or "FTZ")
                if default_value_name in default_set:
                    value = default_set[default_value_name]
                    if value is not None:
                        field_defaults[field_name] = value
                # Try without "no" prefix
                else: raise NotImplementedError("cut")

    # Second, find matches without default values: /DEFAULT_SET:fieldname
    # Use first valid (non-INVALID) value from the DEFAULT set
    for match in DEFAULT_PATTERN_NO_VALUE.finditer(text_field):
        default_set_name = match.group(1)
        field_name = match.group(2)

        # Skip if already found (with explicit value takes precedence)
        if field_name in field_defaults:
            raise NotImplementedError("cut")

        # Skip if this pattern actually has a value (already processed by first pattern)
        # Check character immediately before the DEFAULT_SET name - should be '/'
        # If there's a ')' right before the ':', it's a pattern with value
        match_end = match.end()
        colon_pos = text_field.rfind(':', match.start(), match_end)
        if colon_pos > 0:
            char_before_colon = text_field[colon_pos - 1]
            if char_before_colon == ')':
                raise NotImplementedError("cut")

        # Look up and use first valid value
        if default_set_name in defaults:
            default_set = defaults[default_set_name]
            if isinstance(default_set, dict):
                for name, value in default_set.items():
                    if "INVALID" not in name.upper() and value is not None:
                        field_defaults[field_name] = value
                        break

    return field_defaults

# ============================================================================
# Enhanced Register Allocation
# ============================================================================

class RegisterAllocator:
    """Allocates registers based on SIZE predicates."""

    def __init__(self, config: GeneratorConfig, rng: random.Random):
        self.config = config
        self.rng = rng
        self.used_registers: Set[int] = set()
        self.used_uniform_registers: Set[int] = set()

    def allocate_predicate(self, prefer_true: bool = False) -> int:
        """Allocate a predicate register (P0-P6, PT=7)."""
        if self.config.use_predicate_true:
            return 7  # PT - Always execute
        raise NotImplementedError("cut")


# ============================================================================
# Instruction Assembly
# ============================================================================

def is_memory_instruction(instruction_data: Mapping[str, Any]) -> bool:
    """Check if an instruction is a memory instruction that needs valid addresses.

    Memory instructions are identified by MEM_SCBD_TYPE = "MEM_INST" in the
    PROPERTIES section. Note: many non-memory instructions (FRND, F2I, etc.)
    share the mio_pipe pipeline, so pipeline alone is not a reliable indicator.

    Returns:
        True if this is a memory instruction requiring valid address registers
    """
    properties = instruction_data.get("PROPERTIES", {})
    if isinstance(properties, Mapping):
        mem_scbd_type = properties.get("MEM_SCBD_TYPE", "")
        if mem_scbd_type == "MEM_INST":
            raise NotImplementedError("cut")

    return False

def is_ldcu_instruction(instruction_data: Mapping[str, Any]) -> bool:
    """Check if instruction is LDCU (Load Constant Uniform).

    LDCU instructions cannot use URZ (63) as destination - they need
    a valid uniform register (UR0-UR31) to write to.

    Returns:
        True if this is an LDCU instruction
    """
    instruction_name = instruction_data.get("INSTRUCTION", "")
    if isinstance(instruction_name, str):
        name_lower = instruction_name.lower()
        if "ldcu" in name_lower or "uldc" in name_lower:
            raise NotImplementedError("cut")

    # Also check pipeline - OP_LDCU is dedicated pipeline
    latency_info = instruction_data.get("LATENCY_INFO", {})
    if isinstance(latency_info, Mapping):
        pipeline = latency_info.get("pipeline", "")
        if pipeline == "OP_LDCU":
            raise NotImplementedError("cut")

    return False

def is_udp_instruction(instruction_data: Mapping[str, Any]) -> bool:
    """Check if instruction is in UDP (Uniform Datapath) pipeline.

    UDP instructions work on uniform registers and need valid UR0-UR31,
    not URZ (63) for destinations.

    Returns:
        True if this is a UDP pipeline instruction
    """
    latency_info = instruction_data.get("LATENCY_INFO", {})
    if isinstance(latency_info, Mapping):
        pipeline = latency_info.get("pipeline", "")
        if pipeline == "udp_pipe":
            raise NotImplementedError("cut")
    return False

def is_texture_instruction(instruction_data: Mapping[str, Any]) -> bool:
    """Check if instruction is a texture instruction (TEX, TLD4, TXQ).

    Texture instructions require:
    - A valid texture object handle in URe (uniform register)
    - Coordinates in Ra/Rb (GPR)
    - Destination registers in Rd/Ra_URc (GPR)

    Returns:
        True if this is a texture instruction
    """
    instruction_name = instruction_data.get("INSTRUCTION", "")
    if isinstance(instruction_name, str):
        name_lower = instruction_name.lower()
        if any(x in name_lower for x in ["tex_", "tld4_", "tld_", "txq_", "txd_", "tmml_"]):
            raise NotImplementedError("cut")
    return False

def is_surface_instruction(instruction_data: Mapping[str, Any]) -> bool:
    """Check if instruction is a surface instruction (SULD, SUST, SURED, SUQ).

    Surface instructions require:
    - A valid surface object handle in URe (uniform register)
    - Coordinates in Ra/Rb (GPR)
    - Data registers in Rd/Ra_URc (GPR)

    Returns:
        True if this is a surface instruction
    """
    instruction_name = instruction_data.get("INSTRUCTION", "")
    if isinstance(instruction_name, str):
        name_lower = instruction_name.lower()
        if any(x in name_lower for x in ["suld_", "sust_", "sured_", "suq_", "suatom_", "suquery_", "footprint_"]):
            raise NotImplementedError("cut")
    return False

def is_tma_instruction(instruction_data: Mapping[str, Any]) -> bool:
    """Check if instruction is a Tensor Memory Accelerator descriptor op
    (UTMALDG/UTMASTG/UTMAPF/UTMAREDG): a global<->shared bulk copy driven by a
    CUtensorMap descriptor in a uniform register, with the shared destination
    in another uniform register (see the tma flavor of harnesses/osiris_harness.cu).
    """
    name = str(instruction_data.get("INSTRUCTION", "")).lower()
    return name.startswith(("utmaldg", "utmastg", "utmapf", "utmaredg"))

def assemble_instruction(
    opcode_key: str,
    instruction_data: Mapping[str, Any],
    config: GeneratorConfig,
    allocator: RegisterAllocator,
    class_name: Optional[str] = None,
    defaults: Optional[Mapping[str, Any]] = None,
    tables: Optional[Mapping[str, Any]] = None
) -> InstructionResult:
    """Assemble a single instruction variant.

    Args:
        opcode_key: Opcode identifier
        instruction_data: Instruction metadata from JSON
        defaults: The DEFAULTS section from ISA JSON for format field lookup
        config: Generator configuration
        allocator: Register allocator
        class_name: Optional instruction class/variant name

    Returns:
        InstructionResult with assembled bytes and metadata
    """
    # Detect 64-bit instructions that require even-aligned registers
    instruction_name = class_name or instruction_data.get("INSTRUCTION", opcode_key)
    if isinstance(instruction_name, dict):
        # Extract first variant name from dict
        raise NotImplementedError("cut")
    # Check both class name and full instruction name for 64-bit detection
    full_instr_name = str(instruction_data.get("INSTRUCTION", ""))
    is_64bit_instr = (requires_64bit_alignment(str(instruction_name)) or
                      requires_64bit_alignment(full_instr_name))

    # Detect memory instructions that need valid address registers
    is_mem_instr = is_memory_instruction(instruction_data)
    address_reg_args = get_address_register_args(instruction_data) if is_mem_instr else set()
    # Global atomics (ATOMG/REDG and generic ATOM/RED with a 64-bit address)
    # need an *aligned* base — R2 (the kernel's live LDG address) may not be
    # 8/16-byte aligned. Target the harness's aligned atomic scratch instead.
    _atom_fam = (full_instr_name or "").lower().split("_")[0]
    is_atomic_instr = (is_mem_instr and bool(address_reg_args)
                       and _atom_fam in ("atomg", "redg", "atom", "red", "atomcas"))

    # Detect LDCU and UDP instructions - these need valid uniform register destinations
    # URZ (63) cannot be a destination for these instructions
    is_ldcu = is_ldcu_instruction(instruction_data)
    is_udp = is_udp_instruction(instruction_data)
    needs_valid_ur_dest = is_ldcu or is_udp

    # Detect texture/surface instructions - these need valid texture/surface object handles
    # in uniform registers (URe) and proper coordinate/destination registers
    is_tex_instr = is_texture_instruction(instruction_data)
    is_surf_instr = is_surface_instruction(instruction_data)
    # Detect TMA descriptor ops — need the CUtensorMap descriptor UR and a
    # shared-destination UR the harness keeps live (config.register_map).
    is_tma_instr = is_tma_instruction(instruction_data)

    arguments = instruction_data.get("ARGUMENTS", {})
    predicates = instruction_data.get("PREDICATES", {})
    conditions = instruction_data.get("CONDITIONS", [])
    latency_info = instruction_data.get("LATENCY_INFO", {})

    # Extract default values for format fields from TEXT field
    # TEXT can be at top level or inside FORMAT object
    field_defaults: Dict[str, int] = {}
    if defaults:
        text_field = instruction_data.get("TEXT", "")
        if not text_field:
            format_data = instruction_data.get("FORMAT", {})
            text_field = format_data.get("TEXT", "")
        if text_field:
            field_defaults = extract_field_defaults(text_field, defaults)

    # Also apply register defaults from FORMAT.DEFAULTS (e.g., Ra: "RZ", Rb: "RZ")
    format_data = instruction_data.get("FORMAT", {})
    fmt_defaults = format_data.get("DEFAULTS", {})
    for fld_name, fld_default in fmt_defaults.items():
        if fld_name in field_defaults:
            continue  # Already set by TEXT pattern extraction
        if isinstance(fld_default, str):
            # Translate register names to numeric values
            if fld_default == "RZ":
                raise NotImplementedError("cut")
            elif fld_default == "URZ":
                raise NotImplementedError("cut")
            elif fld_default == "PT":
                field_defaults[fld_name] = 7  # Predicate True
            elif fld_default == "UPT":
                raise NotImplementedError("cut")
            elif fld_default == "noe":
                # E/noe flag: default "noe"=0, but most memory instructions need E=1
                # to function correctly. Override to 1 for safety.
                raise NotImplementedError("cut")
            elif fld_name in ("usched_info", "batch_t"):
                # Scheduling field: store symbolic name for opex table lookup.
                # Values like '"W1"/PRINT' → extract "W1", plain "DRAIN" → "DRAIN"
                val = fld_default.strip('"').split('"')[0].split("/")[0].strip()
                field_defaults[fld_name] = val
            elif defaults:
                # Try resolving via DEFAULTS enum lookup using FORMAT.FIELDS
                # e.g., pm_pred: "PMN" → look up PM_PRED enum → PMN=0
                for ff in format_data.get("FIELDS", []):
                    if ff.get("target") == fld_name:
                        enum_name = ff.get("source", "").lstrip("/")
                        enum_set = defaults.get(enum_name, {})
                        if isinstance(enum_set, dict) and fld_default in enum_set:
                            resolved = enum_set[fld_default]
                            if isinstance(resolved, int):
                                field_defaults[fld_name] = resolved
                        break
        else: raise NotImplementedError("cut")

    # Build enum resolution map from FORMAT.FIELDS
    # For fields like /BarSYNCALL:barmode, resolve the enum value
    # so that *barmode aliases can find the correct value
    enums: Dict[str, int] = {}
    fmt_fields = format_data.get("FIELDS", [])
    if isinstance(fmt_fields, list):
        for fmt_field in fmt_fields:
            if not isinstance(fmt_field, dict):
                raise NotImplementedError("cut")
            source = fmt_field.get("source", "")
            target = fmt_field.get("target", "")
            if source.startswith("/") and target:
                # This is an enum field like /BarSYNCALL:barmode
                enum_name = source[1:]  # Remove leading /
                # Look up the enum value from the DEFAULTS section
                if target in fmt_defaults:
                    fld_val = fmt_defaults[target]
                    if isinstance(fld_val, str):
                        # Resolve string enum value from global defaults
                        if fld_val in defaults:
                            raise NotImplementedError("cut")
                    else: raise NotImplementedError("cut")
                elif defaults:
                    # No explicit default in FORMAT — resolve from enum definition
                    # in DEFAULTS. The enum is a dict like {'SYNC': 0, ...}
                    enum_def = defaults.get(enum_name)
                    if isinstance(enum_def, dict) and len(enum_def) >= 1:
                        # Use the first (or only) enum value
                        first_val = next(iter(enum_def.values()))
                        if isinstance(first_val, int):
                            # With --all-rz on UDP instructions, certain enum
                            # values crash with zero operands. Override to safe
                            # defaults for UF2FP 8-bit conversion variants:
                            # - UNPACK/PACK+MERGE merge modes → 0 (passthrough)
                            # - Non-F32 source formats → 2 (F32)
                            # Only for URURUR/URIUR variants (URURI has different
                            # encoding constraints where merge=0 is invalid).
                            safe_val = first_val
                            is_ururi = "URURI" in opcode_key and "URURUR" not in opcode_key
                            if config.all_rz and is_udp and not is_ururi:
                                raise NotImplementedError("cut")
                            enums[target] = safe_val
                            field_defaults[target] = safe_val
                    else: raise NotImplementedError("cut")

    # Get opcode value
    if class_name and "OPCODES" in instruction_data:
        raise NotImplementedError("cut")
    else:
        opcode_val = parse_int_literal(instruction_data.get("OPCODE", opcode_key))

    # Compute instruction delay (stall count) from latency data
    # Prefer gpr_self_latency (self-pipeline diagonal from GPR TABLE_TRUE matrix)
    # which matches nak's self-RAW computation. Fall back to TABLE_TRUE[0] (first
    # column = ALU reader latency), then max(TABLE_TRUE), then default=1.
    computed_delay = 1  # Default: minimum safe stall (1 cycle)
    if isinstance(latency_info, Mapping):
        gpr_self = latency_info.get("gpr_self_latency")
        if gpr_self is not None:
            computed_delay = min(int(gpr_self), 15)  # Cap at 15 (4-bit field)
        else:
            table_true = latency_info.get("latencies", {}).get("TABLE_TRUE", [])
            if table_true:
                computed_delay = min(table_true[0], 15)  # First column as fallback

    # Prepare 16-byte instruction buffer (128-bit)
    buffer = bytearray(16)
    values: Dict[str, int] = {}
    register_allocs: Dict[str, List[int]] = {}

    # Get SIZE correlations for register allocation
    size_correlations = predicates.get("_SIZE_CORRELATIONS", {})

    # Process each argument
    for arg_name, arg_info in arguments.items():
        if not isinstance(arg_info, Mapping):
            raise NotImplementedError("cut")

        bit_spec = arg_info.get("bits")
        width = arg_info.get("width")
        alias = str(arg_info.get("alias", ""))

        # Determine value for this argument
        value: int

        # Priority 1: Hardcoded values (alias starts with * followed by a number)
        # e.g., *255 means RZ, *0 means zero, *7 means PT
        # These MUST be checked first, before any register allocation logic
        alias_stripped = alias.lstrip("*") if alias.startswith("*") else ""
        if alias.startswith("*") and alias_stripped.replace("-","").isdigit():
            value = int(alias_stripped)
        elif alias.replace("-","").isdigit() and not alias.startswith("TABLES"):
            # Plain numeric alias without * (e.g., alias='0' for ftz=0, alias='7' for dst_wr_sb=7)
            value = int(alias)
        elif arg_name == "opcode":
            # Always use the opcode value
            value = opcode_val
        elif arg_name.endswith("_not"):
            # Predicate negation flags should be 0 (not negated) for always-execute
            value = 0
        elif alias.startswith("TABLES_opex"):
            # Encode scheduling via TABLES_opex_N(batch_t, usched_info) lookup.
            #
            # The opex field (8 bits) is split across bits 124:122 (hi) and 109:105 (lo).
            # It encodes stall cycles, yield hints, and batch scheduling.
            #
            # The value is looked up from the opex table using:
            #   batch_t: batch scheduling mode (default "NOP"=0)
            #   usched_info: stall/wait configuration (default varies per instruction)
            #
            # USCHED_INFO values: DRAIN=0, W1EG=1..W15EG=15, W1=17..W11=27
            # BATCH_T values: NOP=0, BATCH_START=1, BATCH_START_TILE=2, BATCH_END=4, BARRIER_EXEMPT=5
            #
            # For standalone execution safety, we default to:
            #   batch_t=NOP(0), usched_info=DRAIN(0) → opex=0 (minimum stall, no batch)
            # Combined with dst_wr_sb=7, src_rel_sb=7 (no barriers) this avoids
            # the scoreboard deadlock bug discovered in TTU experiments (Phase 22).

            # Extract table name to find instruction's default usched_info
            table_name = alias.split("(")[0].strip()

            # Resolve defaults from FORMAT fields
            usched_info_default = "DRAIN"
            batch_t_default = "NOP"
            if field_defaults:
                usched_info_default = field_defaults.get("usched_info", "DRAIN")
                batch_t_default = field_defaults.get("batch_t", "NOP")

            # Map symbolic names to numeric values (canonical tables)
            usched_val = spec_data.usched_info().get(usched_info_default, 0)
            batch_val = spec_data.batch_t().get(batch_t_default, 0)

            # Compute opex value from batch_t and usched_info
            # The table formula is: opex = batch_val * 32 + usched_val
            # (This matches TABLES_opex_N for all valid (batch_t, usched_info) pairs)
            value = (batch_val * 32) + usched_val
        elif alias.startswith("TABLES_"):
            # General table lookup (TABLES_mem_N, TABLES_Pnz_0, etc.)
            # Resolve input arguments from field_defaults, look up in table
            raise NotImplementedError("cut")
        elif is_tma_instr and config.register_map:
            # TMA descriptor op: descriptor address in Ra (UR), shared dest in
            # Rb (UR) — the registers the tma harness keeps live at the slot.
            raise NotImplementedError("cut")
        elif is_tex_instr or is_surf_instr:
            # TEXTURE/SURFACE INSTRUCTION: Requires special register setup
            # Must check BEFORE is_mem_instr because TEX/SURF are in mio_pipe
            raise NotImplementedError("cut")
        elif is_mem_instr:
            # MEMORY INSTRUCTION: Check if this argument needs a valid address register
            # Memory instructions need valid address in Ra (or Rb, Rc for some)
            raise NotImplementedError("cut")
        elif is_udp and not is_mem_instr:
            # UDP (Uniform Datapath) instructions operate on uniform registers
            # All register arguments (Rd, Ra, Rb, Rc, etc.) are uniform registers (0-63)
            # Note: UDP memory instructions (like utmaldg) are handled in is_mem_instr branch
            raise NotImplementedError("cut")
        elif arg_name in field_defaults and field_defaults[arg_name] == 255:
            # FORMAT DEFAULTS specify this register as RZ/URZ (255)
            # This takes priority over general allocation (e.g., __RaRZ variants)
            raise NotImplementedError("cut")
        elif config.validate_register_sizes and "SIZE" in predicates:
            # Use SIZE-aware register allocation
            # Check if this argument has a size correlation
            raise NotImplementedError("cut")
        else:
            # Simple default allocation
            # Check for uniform register via _UR suffix in arg name (Ra_URc, Rb_URc, etc.)
            has_ur_suffix = "_UR" in arg_name.upper()

            if has_ur_suffix:
                if config.all_rz:
                    value = config.source_ugpr if config.source_ugpr is not None else 255
                else: raise NotImplementedError("cut")
            elif arg_name.startswith("R") and not arg_name.startswith("Rpc"):
                # Check if this is actually a register by examining alias
                alias_clean = alias.split("(")[0].split("@")[0].strip()
                alias_upper = alias_clean.upper()

                # Check if alias indicates uniform register (URa, URb, etc.)
                is_uniform_via_alias = alias_upper.startswith("UR") and len(alias_clean) <= 4

                is_gpr_register = (alias_clean.startswith("R") and len(alias_clean) <= 3 and
                              not any(x in alias_clean for x in ["RZ", "Rpc"]))
                is_ugpr_register = is_uniform_via_alias and "URZ" not in alias_upper
                is_register = is_gpr_register or is_ugpr_register
                is_dest = alias_clean == "Rd" or alias_upper == "URD"
                is_source = is_register and not is_dest

                # Check if this is a memory address operand (for memory instructions)
                # Strip leading '*' from alias for comparison (e.g., "*Ra" -> "Ra")
                alias_for_addr_check = alias_clean.lstrip("*")
                is_address_operand = is_mem_instr and alias_for_addr_check in address_reg_args

                # Apply register allocation strategy
                # MEMORY ADDRESS OPERANDS: Use R2 for 64-bit addresses (valid memory pointer)
                if is_address_operand and is_register and not is_ugpr_register:
                    # R2/R3 holds the memory buffer address in our mem-aware kernel
                    raise NotImplementedError("cut")
                elif config.all_rz and is_register and is_ugpr_register:
                    raise NotImplementedError("cut")
                elif config.rz_gpr_only and is_register and is_ugpr_register:
                    # rz_gpr_only: Allow proper UR allocation (0-62) instead of URZ
                    raise NotImplementedError("cut")
                elif (config.all_rz or config.rz_gpr_only) and is_register and not is_ugpr_register:
                    if is_source and config.source_gpr is not None:
                        raise NotImplementedError("cut")
                    else:
                        value = 255
                elif is_dest and config.safe_dest_registers and is_register:
                    # Force destination to safe register range
                    raise NotImplementedError("cut")
                elif is_source and config.safe_source_registers and is_register:
                    # Force source to safe register range
                    raise NotImplementedError("cut")
                elif not is_register and config.immediate_value is not None and is_data_immediate(arg_name, alias):
                    raise NotImplementedError("cut")
                elif not is_register and config.zero_immediates:
                    value = 0
                else:
                    raise NotImplementedError("cut")
            elif arg_name.startswith("UR") or "_UR" in arg_name.upper():
                # Uniform register (UR*, or Ra_URc, Rb_URc, etc.)
                # Determine if this is a destination based on alias
                raise NotImplementedError("cut")
            else:
                alias_field = alias.lstrip("*").split("(")[0].split("@")[0].strip()
                if arg_name in field_defaults:
                    value = field_defaults[arg_name]
                elif alias_field and alias_field in field_defaults:
                    value = field_defaults[alias_field]
                elif alias.startswith("*") and alias_field.isdigit():
                    raise NotImplementedError("cut")
                elif alias.startswith("*") and alias_field in enums:
                    raise NotImplementedError("cut")
                elif arg_name.startswith("P"):
                    value = allocator.allocate_predicate(True)
                elif "VarLatOperandEnc" in alias:
                    value = 7
                elif config.immediate_value is not None and is_data_immediate(arg_name, alias):
                    raise NotImplementedError("cut")
                elif config.zero_immediates:
                    value = 0
                else:
                    raise NotImplementedError("cut")

        # Apply width mask
        if width is not None:
            value &= (1 << int(width)) - 1

        # Store value and write to buffer
        values[arg_name] = value
        write_bit_segments(buffer, bit_spec, value, width)

    # Control section (bytes 8-15) is now handled by ARGUMENTS:
    # - opex (bits 124-122, 109-105): scheduling/delay info from TABLE lookup
    # - dst_wr_sb (bits 112-110): destination write scoreboard, defaults to 7 (none)
    # - src_rel_sb (bits 115-113): source release scoreboard, defaults to 7 (none)
    # - pm_pred (bits 103-102): PM predicate
    # - req_bit_set (bits 121-116): barrier wait mask
    #
    # DO NOT overwrite these bits with hardcoded values - the ARGUMENTS encode them correctly.
    # The previous code here was corrupting the ARGUMENT-defined control fields.

    # Build alias -> argument name mapping for condition evaluation
    # Conditions reference fields by alias names (e.g., "scale") but values use
    # argument names (e.g., "cop"). We need both directions.
    alias_to_arg: Dict[str, str] = {}
    for arg_name, arg_info in arguments.items():
        if not isinstance(arg_info, Mapping):
            raise NotImplementedError("cut")
        alias = str(arg_info.get("alias", ""))
        if alias:
            # Skip modifier aliases like "Ra@negate", "Rb@absolute" - these are
            # sub-field references, not the main field alias
            if "@" in alias:
                continue
            # Clean alias: remove function call syntax, leading *
            alias_clean = alias.split("(")[0].strip().lstrip("*")
            if alias_clean and alias_clean != arg_name and not alias_clean.isdigit():
                alias_to_arg[alias_clean] = arg_name
                # Add alias entry to values so the condition evaluator can find it
                if arg_name in values and alias_clean not in values:
                    values[alias_clean] = values[arg_name]

    # ------------------------------------------------------------------
    # User field overrides (GeneratorConfig.overrides): explicit
    # field-or-alias name -> integer value. Applied after the default
    # value cascade and never auto-fixed away, enabling the programmable
    # Encoder API ("any instruction, any modifier").
    # ------------------------------------------------------------------
    overridden_fields: Set[str] = set()
    if config.overrides:
        for field_name, raw_value in config.overrides.items():
            value = resolve_field_value(raw_value)
            real_arg = alias_to_arg.get(field_name, field_name)
            if real_arg not in arguments:
                raise NotImplementedError("cut")
            values[real_arg] = value
            if field_name != real_arg:
                values[field_name] = value
            arg_info = arguments[real_arg]
            bit_spec = arg_info.get("bits", "")
            width = arg_info.get("width")
            if width is not None:
                value &= (1 << int(width)) - 1
            write_bit_segments(buffer, bit_spec, value, width)
            overridden_fields.add(real_arg)

    # Validate conditions if enabled, with reactive fixing
    failed_conditions: List[str] = []
    max_fix_attempts = 3  # Try to fix up to 3 times

    # For texture/surface instructions, add alias mappings needed for condition evaluation
    # TLD4 uses "toff" alias for "op" in conditions
    if is_tex_instr or is_surf_instr:
        raise NotImplementedError("cut")

    if config.validate_conditions:
        raise NotImplementedError("cut")

    is_valid = len(failed_conditions) == 0

    # Extract latency information
    pipeline = latency_info.get("pipeline")
    latency_cycles = None
    occupancy = None

    if config.use_latency_info and latency_info:
        # Use TABLE_TRUE for input latency (first value)
        raise NotImplementedError("cut")

    variant_id = class_name if class_name else None

    return InstructionResult(
        opcode_key=opcode_key,
        instruction_name=instruction_data.get("INSTRUCTION", opcode_key),
        class_name=class_name,
        variant_id=variant_id,
        argument_values=values,
        bytes_le=bytes(buffer),
        failed_conditions=failed_conditions,
        is_valid=is_valid,
        pipeline=pipeline,
        latency_cycles=latency_cycles,
        delay=computed_delay,
        occupancy=occupancy,
        register_allocations=register_allocs
    )





# ============================================================================
# Programmable Encoder API
# ============================================================================

_GPR_RE = re.compile(r"^R(\d+|Z)$", re.IGNORECASE)
_UGPR_RE = re.compile(r"^UR(\d+|Z)$", re.IGNORECASE)
_PRED_RE = re.compile(r"^P(\d+|T)$", re.IGNORECASE)

def resolve_field_value(raw: Any) -> int:
    """Resolve a field override value to an integer.

    Accepts ints, numeric strings (decimal/hex/binary), register spellings
    (``R5``, ``RZ``, ``UR3``, ``URZ``) and predicate spellings
    (``P0``..``P6``, ``PT``).
    """
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    for pattern, special in ((_GPR_RE, 255), (_UGPR_RE, 255), (_PRED_RE, 7)):
        m = pattern.match(text)
        if m:
            tok = m.group(1).upper()
            return special if tok in ("Z", "T") else int(tok)
    raise NotImplementedError("cut")

class EncodedInstruction:
    """One encoded instruction with validation diagnostics."""

    def __init__(self, result: InstructionResult):
        self.result = result

    @property
    def bytes(self) -> bytes:
        """The 16-byte encoding (little-endian)."""
        return self.result.bytes_le

class Encoder:
    """Programmable SASS encoder.

    Builds any instruction class from the ISA spec, with any modifier or
    field values, validating against the constraint trees::

        enc = Encoder(sm=120)
        ins = enc.build("fadd__RRR_RR", Rd="R5", Ra="R2", Rb="R3")
        ins.bytes     # 16-byte SASS encoding
        ins.valid     # constraint check result

    Fields are ISA-JSON ARGUMENTS names (or their aliases); values may be
    ints, numeric strings, or register spellings ("R5", "RZ", "PT").
    Control fields (``dst_wr_sb``, ``src_rel_sb``, ``req_bit_set``,
    ``pm_pred``, ``opex``) are plain fields. Convenience: ``stall=N``
    sets the opex stall/usched low bits (batch_t=NOP).

    By default the base register/operand policy mirrors ``make generate``
    (``all_rz=True, zero_immediates=True``); pass config overrides as
    keyword arguments (e.g. ``all_rz=False``) to change it.
    """

    def __init__(self, spec=None, *, sm=None, isa_json=None, seed: int = 0,
                 validate: bool = True, **config_kwargs):
        from ..isa.model import ISASpec  # local import to avoid a cycle

        if spec is None:
            raise NotImplementedError("cut")
        self.spec = spec

        cfg = dict(
            json_path=Path(str(getattr(spec, "source", None) or "<spec>")),
            output_path=Path("<memory>"),
            all_rz=True,
            zero_immediates=True,
            validate_conditions=validate,
            seed=seed,
        )
        cfg.update(config_kwargs)
        self.config = GeneratorConfig(**cfg)

    def build(self, name: str, fields: Optional[Mapping[str, Any]] = None,
              *, stall: Optional[int] = None, opex: Optional[int] = None,
              **field_kwargs: Any) -> EncodedInstruction:
        """Encode one instruction class with explicit field values."""
        ic = self.spec.get(name)
        if ic is None:
            raise NotImplementedError("cut")

        overrides: Dict[str, Any] = dict(fields or {})
        overrides.update(field_kwargs)

        if stall is not None:
            if opex is not None:
                raise NotImplementedError("cut")
            if not 0 <= stall <= 15:
                raise NotImplementedError("cut")
            # batch_t=NOP (0), usched_info = stall count
            opex = stall & 0x1F
        if opex is not None:
            overrides["opex"] = opex

        import dataclasses
        config = dataclasses.replace(self.config, overrides=overrides)
        allocator = RegisterAllocator(config, random.Random(config.seed))
        result = assemble_instruction(
            ic.name,
            ic.data,
            config,
            allocator,
            class_name=None,
            defaults=self.spec.defaults,
            tables=self.spec.tables,
        )
        return EncodedInstruction(result)

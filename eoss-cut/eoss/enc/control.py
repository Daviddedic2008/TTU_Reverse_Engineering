"""SASS control-field (scheduling) layout and patching policies.

128-bit SASS instruction control layout (bytes 13-15), as used across the
framework::

    Byte  13:    yield(b0) | delay/stall(b1-b4) | opex_lo(b5) | dst_wr_sb_lo(b6-b7)
    Byte  14:    dst_wr_sb_hi(b0) | src_rel_sb(b1-b3) | req_bit_set_lo(b4-b7)
    Byte  15:    req_bit_set_hi(b0-b1) | opex_hi(b2-b4) | reserved(b5-b7)

Equivalently, viewed relative to the upper 64-bit word (bytes 8-15)::

    stall:      bits 41-44  (4 bits, == delay)      wr_bar (dst_wr_sb): bits 46-48
    yield:      bit  45     (== opex_lo)            rd_bar (src_rel_sb): bits 49-51
    wt_bar (req_bit_set): bits 52-57 (6 bits)       batch_t/opex_hi: bits 58-60

The ``stall``/``delay`` field plus the ``yield``/``opex_lo`` bit together form
the Rosetta String's 5-bit ``usched_info`` (opex low bits).

This module is the single source of truth for this layout. It replaces three
previously divergent patching policies:

* measurement normalization (delay forced to 4)      -> :func:`merge_measure`
* runtime-validation merging (stall forced to 1)     -> :func:`merge_validate`
* full / lower-half replacement (binary editor)      -> :func:`replace_full` / :func:`replace_lower`

Note: ``modifier.html`` (VisualModifier) mirrors the upper-word view in
JavaScript; this file is the canonical spec.
"""

from enum import Enum

INSTRUCTION_SIZE = 16

# NOP encoding: opcode 0x918, PT predicate, 4-cycle stall.
# A 128-bit SM70+ NOP that the GPU executes as a no-op on all architectures.

# Delay (stall) field: byte 13, bits 1-4.
#: Normalized delay used for timing measurements (matches NOP delay;
#: must be >= 2 for pipeline flush).

# opex_lo bit within byte 13 (usched_info bit 4 / classic "yield").

# Barrier sentinel: 7 means "no scoreboard barrier" for 3-bit fields.

class PatchPolicy(Enum):
    """How the control bytes (13-15) are handled when patching."""

    #: Keep the harness instruction's control bytes entirely; only the
    #: delay field is normalized to DELAY_NORMALIZED (timing measurements).
    MERGE_MEASURE = "merge_measure"

    #: Like MERGE_MEASURE but the delay bits are taken from the patched-in
    #: instruction instead of being normalized.
    MERGE_DELAY = "merge_delay"

    #: Runtime-validation merge: preserve harness yield/dst_wr_sb bits
    #: (mask 0xC1), take the instruction's opex_lo bit, force stall=1.
    #: (Stall=0 means yield/pause on NVIDIA hardware and would inflate
    #: timing reads to ~61 cycles.)
    MERGE_VALIDATE = "merge_validate"

    #: Preserve the harness control bytes 13-15 completely (bytes 0-12 only).
    PRESERVE_CONTROL = "preserve_control"

    #: Replace only the low 10 bytes (opcode, operands, and the SR-selector
    #: byte at byte 9); preserve bytes 10-15 (scheduling/control) — used by
    #: the contention SR-fuzzing experiment.
    MERGE_LOW10 = "merge_low10"

    #: Replace the entire 16-byte instruction, control included.
    REPLACE_FULL = "replace_full"

# ---------------------------------------------------------------------------
# Field-level access (upper-word view; works on a 16-byte instruction)
# ---------------------------------------------------------------------------

def read_control(instr: bytes) -> dict:
    """Read control fields from a 16-byte instruction.

    Returns dict with keys: stall, yield_, wr_bar, rd_bar, wt_bar.
    """
    enc = int.from_bytes(instr[8:16], "little")
    return {
        "stall":  (enc >> 41) & 0xF,
        "yield_": (enc >> 45) & 0x1,
        "wr_bar": (enc >> 46) & 0x7,
        "rd_bar": (enc >> 49) & 0x7,
        "wt_bar": (enc >> 52) & 0x3F,
    }

def write_control(instr: bytes, *, stall=None, yield_=None, wr_bar=None,
                  rd_bar=None, wt_bar=None) -> bytes:
    """Return a copy of ``instr`` with selected control fields overwritten.

    Unspecified fields (``None``) are preserved from the original.
    """
    enc = int.from_bytes(instr[8:16], "little")

    stall = (enc >> 41) & 0xF if stall is None else stall
    yield_ = (enc >> 45) & 0x1 if yield_ is None else yield_
    wr_bar = (enc >> 46) & 0x7 if wr_bar is None else wr_bar
    rd_bar = (enc >> 49) & 0x7 if rd_bar is None else rd_bar
    wt_bar = (enc >> 52) & 0x3F if wt_bar is None else wt_bar

    enc &= ~(0x1FFFF << 41)  # clear bits 41-57
    enc |= (stall & 0xF) << 41
    enc |= (yield_ & 0x1) << 45
    enc |= (wr_bar & 0x7) << 46
    enc |= (rd_bar & 0x7) << 49
    enc |= (wt_bar & 0x3F) << 52

    return instr[0:8] + enc.to_bytes(8, "little")


# ---------------------------------------------------------------------------
# Whole-instruction merge policies
# ---------------------------------------------------------------------------

def replace_full(new: bytes, orig: bytes) -> bytes:  # noqa: ARG001 - uniform API
    """Full 16-byte replacement (control included)."""
    return bytes(new[:INSTRUCTION_SIZE])

_POLICY_FUNCS = {
    PatchPolicy.REPLACE_FULL: replace_full,
}

def apply_policy(policy: PatchPolicy, new: bytes, orig: bytes) -> bytes:
    """Apply a :class:`PatchPolicy` to produce patched 16-byte instruction."""
    return _POLICY_FUNCS[policy](new, orig)

def patch_at(data: bytearray, off: int, new: bytes,
             policy: PatchPolicy = PatchPolicy.REPLACE_FULL) -> None:
    """Patch ``data`` in place at byte offset ``off`` using ``policy``.

    ``new`` is the full 16-byte instruction to patch in; ``data[off:off+16]``
    holds the original instruction whose control bytes may be preserved.
    """
    orig = bytes(data[off:off + INSTRUCTION_SIZE])
    data[off:off + INSTRUCTION_SIZE] = apply_policy(policy, new, orig)

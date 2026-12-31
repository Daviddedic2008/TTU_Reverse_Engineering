"""Print the SASS of a patched cubin, highlighting patched instructions in green.

Only the patched instructions are shown (no "old" lines). The original cubin is
read for its bytes only, to know which 16-byte instructions changed -- it is
never executed.

Disassembly comes from cuobjdump (via eoss.binary.cuobjdump); instructions
cuobjdump cannot render are decoded with the EOSS ISA decoder (eoss.tui.decode).

usage: python sass_diff.py PATCHED [--orig ORIGINAL] [--sm 89] [--only-changed]
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

EOSS_DIR = Path(os.environ.get(
    "EOSS_DIR", Path(__file__).resolve().parent.parent / "EOSS_Base" / "eoss-framework"))

GREEN, DIM, BOLD, RESET = "\x1b[32m", "\x1b[2m", "\x1b[1m", "\x1b[0m"


def import_eoss():
    """Load the repo root as the `eoss` package (the venv's editable install may be stale)."""
    try:
        import eoss  # noqa: F401
        return
    except ImportError:
        pass
    spec = importlib.util.spec_from_file_location(
        "eoss", EOSS_DIR / "__init__.py", submodule_search_locations=[str(EOSS_DIR)])
    if spec is None:
        sys.exit(f"cannot find eoss at {EOSS_DIR} (set EOSS_DIR)")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eoss"] = mod
    spec.loader.exec_module(mod)


def default_original(patched: Path) -> Path:
    # TUI editor convention: foo.cubin -> foo.cubin.patched
    if patched.suffix == ".patched":
        return patched.with_suffix("")
    return patched


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("patched")
    ap.add_argument("--orig", help="unpatched cubin (default: PATCHED minus '.patched')")
    ap.add_argument("--sm", default="89", help="ISA spec for the EOSS fallback decoder")
    ap.add_argument("--only-changed", action="store_true", help="print patched instructions only")
    ap.add_argument("--no-color", action="store_true")
    a = ap.parse_args()

    if a.no_color or not sys.stdout.isatty() and not os.environ.get("FORCE_COLOR"):
        global GREEN, DIM, BOLD, RESET
        GREEN = DIM = BOLD = RESET = ""
    if os.name == "nt":
        os.system("")  # enable ANSI escape processing in the Windows console

    import_eoss()
    from eoss.binary.cuobjdump import get_sass_dump, parse_sass_instructions, list_functions
    from eoss.binary.elf import find_cuda_text_sections, iter_instructions

    patched = Path(a.patched)
    orig = Path(a.orig) if a.orig else default_original(patched)
    pdata = patched.read_bytes()
    odata = orig.read_bytes() if orig.is_file() and orig != patched else None
    if odata is None:
        print(f"[warn] no original cubin found ({orig}); cannot tell which instructions changed")
    elif len(odata) != len(pdata):
        print(f"[warn] size differs from {orig} ({len(odata)} vs {len(pdata)} bytes); "
              "comparing .text sections by name and offset")

    # name -> {section offset: 16-byte instruction}
    def text_map(data):
        out = {}
        for sec in find_cuda_text_sections(data):
            base, _size, name = sec
            out[name] = {abs_off - base: ins for abs_off, ins in iter_instructions(data, sec)}
        return out

    pmap = text_map(pdata)
    omap = text_map(odata) if odata is not None else {}

    # cuobjdump rejects the whole file if any instruction is undecodable. In that
    # case unchanged instructions take their text from the original's dump (same
    # bytes, same text) and only patched ones go through the EOSS decoder.
    try:
        sass, sass_trusts_changed = get_sass_dump(str(patched)), True
    except Exception as e:
        reason = str(e).split("nvdisasm error", 1)[-1].strip(" :") or str(e)
        print(f"[warn] cuobjdump rejects the patched cubin ({reason}); "
              "decoding patched instructions with EOSS")
        sass, sass_trusts_changed = "", False
        if odata is not None:
            try:
                sass = get_sass_dump(str(orig))
            except Exception:
                pass

    decoder = None

    def eoss_text(off, ins):
        nonlocal decoder
        if decoder is None:
            from eoss.isa import ISASpec
            from eoss.tui.decode import Decoder
            decoder = Decoder(ISASpec.load(sm=a.sm))
        return decoder.decode(off, ins).text

    total_changed = 0
    for name, instrs in pmap.items():
        func = name[len(".text."):] if name.startswith(".text.") else name
        cuo = {}
        if func in list_functions(sass):
            cuo = {i.offset: i.text for i in parse_sass_instructions(sass, func)}
        old = omap.get(name, {})
        changed = {off for off, ins in instrs.items() if old and old.get(off) != ins}
        total_changed += len(changed)

        print(f"\n{BOLD}== {func}{RESET}  ({len(instrs)} instructions, "
              f"{GREEN}{len(changed)} patched{RESET})")
        for off in sorted(instrs):
            ins = instrs[off]
            is_new = off in changed
            if a.only_changed and not is_new:
                continue
            text = cuo.get(off) if (sass_trusts_changed or not is_new) else None
            src = ""
            if text is None or is_new and text.startswith("?"):
                text, src = eoss_text(off, ins), "  [eoss]"
            hexs = ins[::-1].hex()  # 128-bit word, MSB first
            line = f"  /*{off:04x}*/  {text:<48} /* 0x{hexs} */{src}"
            if is_new:
                print(f"{GREEN}+ {line[2:]}{RESET}")
            else:
                print(f"{DIM}{line}{RESET}")

    if odata is not None:
        print(f"\n{GREEN}{total_changed} patched instruction(s){RESET} vs {orig.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

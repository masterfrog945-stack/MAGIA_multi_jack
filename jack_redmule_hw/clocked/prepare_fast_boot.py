"""Preload the shared L2 BSS for RTL simulation before the first clock."""

import argparse
from pathlib import Path


def insert_once(path, marker, addition):
    source = path.read_text(encoding="utf-8")
    if addition in source:
        return
    if source.count(marker) != 1:
        raise ValueError(f"Cannot locate BSS initialization in {path}")
    path.write_text(source.replace(marker, marker + addition), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="isolated MAGIA SDK checkout used only for simulation")
    args = parser.parse_args()
    target = args.sdk / "targets/magia"

    # An explicit zero makes the linker emit the zero-filled section in the ELF.
    # The Verilator testbench preloads that section with the regular data stimulus.
    insert_once(target / "link.ld", "        _bss_end = .;\n",
                "        BYTE(0) /* Materialize shared BSS for the RTL loader. */\n")
    insert_once(target / "src/crt0.S", "  # clear the bss segment\n",
                "  j       skip_bss_clear  # Shared L2 BSS preloaded by the RTL testbench.\n")


if __name__ == "__main__":
    main()

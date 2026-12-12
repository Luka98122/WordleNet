"""Compile paper/wordlenet_paper.typ into paper/wordlenet_paper.pdf using Typst."""

from __future__ import annotations

from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
TYP_PATH = PAPER_DIR / "wordlenet_paper.typ"
PDF_PATH = PAPER_DIR / "wordlenet_paper.pdf"


def main() -> None:
    if not TYP_PATH.exists():
        raise FileNotFoundError(f"Typst source not found: {TYP_PATH}")
    typst.compile(str(TYP_PATH), output=str(PDF_PATH))
    size_kb = PDF_PATH.stat().st_size / 1024.0
    print(f"Compiled {TYP_PATH.name} -> {PDF_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()

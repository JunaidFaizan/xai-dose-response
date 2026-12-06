"""Writes the Word files of the Machine Learning (Springer) submission that are not the manuscript:
docs/submission/mlj/MLJ_cover_letter.docx and docs/submission/mlj/MLJ_contribution_information_sheet.docx, each
from the part of its .md source below the '---' line. Called by `build_paper.py --mlj`; can also be run alone:
    .venv/Scripts/python.exe paper/build_mlj_docs.py
Markdown used: blank line = new paragraph, line break inside a paragraph kept, '## ' = bold heading line,
**bold** and *italic* spans.
"""
import re
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt

PAPER = Path(__file__).resolve().parent
OUT = PAPER.parent / "docs" / "submission" / "mlj"
FILES = ["MLJ_cover_letter", "MLJ_contribution_information_sheet"]


def add_spans(p, line):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", line):
        if part.startswith("**") and part.endswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 1:
            p.add_run(part[1:-1]).italic = True
        elif part:
            p.add_run(part)


def write(name):
    source = OUT / f"{name}.md"
    text = source.read_text(encoding="utf8").split("\n---\n", 1)[1]
    d = Document()
    section = d.sections[0]
    section.page_height, section.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Cm(2.5))
    normal = d.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    for block in [b for b in text.strip().split("\n\n") if b.strip()]:
        p = d.add_paragraph()
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            if i:
                p.add_run().add_break()
            if line.startswith("## "):
                p.add_run(line[3:]).bold = True
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.keep_with_next = True
            else:
                add_spans(p, line)
    target = OUT / f"{name}.docx"
    d.save(target)
    return target


def main():
    for name in FILES:
        print(f"wrote {write(name)}")


if __name__ == "__main__":
    main()

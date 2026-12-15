"""Minimal Markdown -> .docx converter for the report documents (headings, paragraphs, bullet and
numbered lists, pipe tables, images, **bold**, *italic*, `code`, > quotes).

Usage: python md_to_docx.py input.md output.docx
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def add_inline(par, text):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9)
        elif part.startswith("*") and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(part)


def convert(src, dst):
    src = Path(src)
    lines = src.read_text(encoding="utf-8").splitlines()
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip() or ln.strip() == "---":
            i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            doc.add_heading(m.group(2).replace("**", "").replace("`", ""), level=min(len(m.group(1)), 3) if len(m.group(1)) > 1 else 0)
            i += 1; continue
        img = re.match(r"^!\[(.*?)\]\((.*?)\)", ln.strip())
        if img:
            p = (src.parent / img.group(2)).resolve()
            if p.exists():
                doc.add_picture(str(p), width=Inches(6.0))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph(); add_inline(cap, img.group(1)); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs and setattr(cap.runs[0], "italic", True)
            i += 1; continue
        if ln.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            t = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows))
            t.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c, val in enumerate(row):
                    cell = t.cell(r, c); cell.text = ""
                    add_inline(cell.paragraphs[0], val)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(9); run.bold = run.bold or r == 0
            doc.add_paragraph()
            continue
        if ln.lstrip().startswith(">"):
            buf = [ln.lstrip()[1:].strip()]; i += 1
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                buf.append(lines[i].lstrip()[1:].strip()); i += 1
            p = doc.add_paragraph(style="Intense Quote"); add_inline(p, " ".join(buf))
            continue
        b = re.match(r"^(\s*)[-*]\s+(.*)", ln)
        n = re.match(r"^(\s*)\d+\.\s+(.*)", ln)
        if b or n:
            p = doc.add_paragraph(style="List Bullet" if b else "List Number")
            buf = [(b or n).group(2)]; i += 1
            while (i < len(lines) and lines[i].startswith("  ") and lines[i].strip()
                   and not re.match(r"^\s*([-*]|\d+\.)\s", lines[i])):
                buf.append(lines[i].strip()); i += 1
            add_inline(p, " ".join(buf))
            continue
        buf = [ln.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|>|\s*[-*]\s|\s*\d+\.\s)", lines[i]):
            buf.append(lines[i].strip()); i += 1
        add_inline(doc.add_paragraph(), " ".join(buf))
    doc.save(dst)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])

"""Render the paper source as a PDF."""

import html
import re

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from prepare import ROOT


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="#203d60">\1</link>', text)
    return re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)


def main():
    styles = {
        "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=13.2, spaceAfter=6),
        "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=18, leading=21, spaceAfter=12),
        "h2": ParagraphStyle("h2", fontName="Times-Bold", fontSize=12.5, leading=15, spaceBefore=10, spaceAfter=6, keepWithNext=True),
        "h3": ParagraphStyle("h3", fontName="Times-Bold", fontSize=10.5, leading=13.2, spaceBefore=6, spaceAfter=4, keepWithNext=True),
        "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=9, leading=11.5),
        "caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=9, leading=11, spaceAfter=8),
    }
    blocks = (ROOT / "report.md").read_text().strip().split("\n\n")
    story = []
    for block in blocks:
        if block.startswith("# "):
            story.append(Paragraph(inline(block[2:]), styles["title"]))
        elif block.startswith("## "):
            if block == "## references":
                story.append(PageBreak())
            story.append(Paragraph(inline(block[3:]), styles["h2"]))
        elif block.startswith("### "):
            story.append(Paragraph(inline(block[4:]), styles["h3"]))
        elif block.startswith("!["):
            match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", block)
            if not match:
                raise ValueError(f"invalid figure: {block}")
            caption, name = match.groups()
            path = ROOT / name
            width, height = ImageReader(str(path)).getSize()
            story.append(KeepTogether([Image(str(path), width=504, height=504 * height / width),
                                      Paragraph(inline(caption), styles["caption"])]))
        elif block.startswith("|"):
            rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in block.splitlines()]
            rows = [r for r in rows if not all(re.fullmatch(r"[: -]+", c) for c in r)]
            cells = [[Paragraph(inline(c), styles["cell"]) for c in r] for r in rows]
            widths = [504 / len(rows[0])] * len(rows[0])
            table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f2f4")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.grey),
                ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            table.keepWithNext = True
            gap = Spacer(1, 8)
            gap.keepWithNext = True
            story.extend([table, gap])
        else:
            story.append(Paragraph(inline(" ".join(block.splitlines())), styles["body"]))

    def footer(canvas, document):
        canvas.setFont("Times-Roman", 9)
        canvas.drawCentredString(306, 29, str(document.page))

    path = ROOT / "report.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=(612, 792), leftMargin=54, rightMargin=54,
                            topMargin=44, bottomMargin=46, title="Shakespeare modernization", author="Rishabh Sinha")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    reader = PdfReader(path)
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.add_metadata({"/Title": "Shakespeare modernization with alignment filtering and prompted language models",
                         "/Author": "Rishabh Sinha", "/Creator": "", "/Producer": ""})
    with path.open("wb") as output:
        writer.write(output)
    print(f"report: {len(reader.pages)} pages")


if __name__ == "__main__":
    main()

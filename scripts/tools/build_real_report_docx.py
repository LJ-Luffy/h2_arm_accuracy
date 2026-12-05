#!/usr/bin/env python3
"""将实机报告 Markdown 中的标题、表格和配图写成可编辑的 Word 文档。"""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re
from unicodedata import east_asian_width
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
PAGE_WIDTH = 11906
MARGIN = 1134
TEXT_WIDTH = PAGE_WIDTH - 2 * MARGIN
EMU_PER_TWIP = 635
EMU_PER_CM = 360000

XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
INLINE = re.compile(r"(\*\*[^*]+\*\*|\x60[^\x60]+\x60)")
HEADING = re.compile(r"(#{1,3}) (.+)")
PICTURE = re.compile(r"!\[([^\]]+)\]\(([^)]+)\)")
CAPTION = re.compile(r"\*(图 \d+ .+)\*")
FONT = ('<w:rFonts w:ascii="Liberation Sans" w:hAnsi="Liberation Sans" '
        'w:eastAsia="Noto Sans CJK SC" w:cs="Liberation Sans"/>')
RULE = '<w:{name} w:val="single" w:sz="{size}" w:color="{color}"/>'


def runs(value):
    result = []
    for part in INLINE.split(value):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        if bold:
            part = part[2:-2]
        elif part.startswith("\x60") and part.endswith("\x60"):
            part = part[1:-1]
        formatting = "<w:rPr><w:b/></w:rPr>" if bold else ""
        result.append(f'<w:r>{formatting}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(result)


def paragraph(value, style="Normal", *, align=None, new_page=False):
    alignment = f'<w:jc w:val="{align}"/>' if align else ""
    page_break = "<w:pageBreakBefore/>" if new_page else ""
    return (f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{page_break}{alignment}</w:pPr>'
            f'{runs(value)}</w:p>')


def style(identifier, name, size, properties="", *, bold=False, color="17232D"):
    default = ' w:default="1"' if identifier == "Normal" else ""
    base = '<w:basedOn w:val="Normal"/>' if identifier != "Normal" else ""
    weight = "<w:b/><w:bCs/>" if bold else ""
    return (f'<w:style w:type="paragraph" w:styleId="{identifier}"{default}>'
            f'<w:name w:val="{name}"/>{base}<w:qFormat/><w:pPr>{properties}</w:pPr>'
            f'<w:rPr>{FONT}{weight}<w:color w:val="{color}"/><w:sz w:val="{size}"/>'
            f'<w:szCs w:val="{size}"/><w:lang w:val="en-US" w:eastAsia="zh-CN"/></w:rPr></w:style>')


def styles():
    keep = "<w:keepNext/><w:keepLines/>"
    center = '<w:jc w:val="center"/>'
    entries = [
        style("Normal", "Normal", 22, '<w:widowControl/><w:wordWrap/>'
              '<w:spacing w:after="112" w:line="325" w:lineRule="exact"/>'),
        style("Title", "Title", 36,
              keep + '<w:spacing w:after="125" w:line="550" w:lineRule="exact"/>' + center, bold=True),
        style("Subtitle", "Subtitle", 22, keep + '<w:spacing w:after="235"/>' + center, color="53626D"),
        style("Heading1", "heading 1", 29,
              keep + '<w:spacing w:before="190" w:after="95" w:line="420" w:lineRule="exact"/>'
              '<w:outlineLvl w:val="0"/>', bold=True),
        style("Heading2", "heading 2", 24,
              keep + '<w:spacing w:before="130" w:after="75" w:line="360" w:lineRule="exact"/>'
              '<w:outlineLvl w:val="1"/>', bold=True),
        style("Figure", "Report Figure", 20,
              keep + '<w:spacing w:before="75" w:after="20" w:line="240" w:lineRule="auto"/>' + center),
        style("Caption", "Caption", 20, '<w:keepLines/><w:spacing w:before="40" w:after="120"/>'
              + center, color="394A58"),
        style("TableCaption", "Report Table Caption", 21,
              keep + '<w:spacing w:before="95" w:after="75"/>' + center, bold=True),
        style("TableCell", "Report Table Cell", 20, '<w:spacing w:after="0" w:line="252" w:lineRule="auto"/>'),
        style("TableHead", "Report Table Header", 20,
              keep + '<w:spacing w:after="0" w:line="256" w:lineRule="auto"/>', bold=True),
        style("Footer", "footer", 18, center, color="53626D"),
    ]
    return f'{XML}<w:styles xmlns:w="{W}">{"".join(entries)}</w:styles>'


def picture(path, description, index, *, max_width=TEXT_WIDTH, height_cm=None):
    with Image.open(path) as source:
        width, height = source.size
    height_cm = height_cm or (7.7 if height > width else 13.0)
    scale = min(max_width * EMU_PER_TWIP / width, height_cm * EMU_PER_CM / height)
    x, y = round(width * scale), round(height * scale)
    description = escape(description, quote=True)
    label = f'Figure {index}'
    shape = f"""
<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">
<wp:extent cx="{x}" cy="{y}"/><wp:docPr id="{index}" name="{label}" descr="{description}"/>
<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>
<a:graphic><a:graphicData uri="{PIC}"><pic:pic>
<pic:nvPicPr><pic:cNvPr id="{index}" name="{label}" descr="{description}"/><pic:cNvPicPr/></pic:nvPicPr>
<pic:blipFill><a:blip r:embed="image{index}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{x}" cy="{y}"/></a:xfrm>
<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing>"""
    return f'<w:p><w:pPr><w:pStyle w:val="Figure"/></w:pPr><w:r>{shape}</w:r></w:p>'


def photo_pair(items):
    # Each photograph has its own caption and remains an editable inline figure.
    left = round(.37 * TEXT_WIDTH)
    widths = (left, TEXT_WIDTH - left)
    grid = "".join(f'<w:gridCol w:w="{wid}"/>' for wid in widths)
    row = []
    for (path, description, index, caption), width in zip(items, widths):
        image = picture(path, description, index, max_width=width - 185, height_cm=7.2)
        row.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>'
                   f'<w:vAlign w:val="top"/></w:tcPr>{image}{paragraph(caption, "Caption")}</w:tc>')
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_WIDTH}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
            f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(row)}</w:tr></w:tbl>')


def cells(line):
    return [cell.strip() for cell in line.strip("|").split("|")]


def text_units(value):
    return sum(2 if east_asian_width(ch) in ("W", "F") else 1 for ch in value.replace("**", ""))


def table(block):
    header, _, *rows = block
    if not rows or any(len(row) != len(header) for row in rows):
        raise ValueError("报告表格的列数不一致或缺少数据行")
    weights = [max(text_units(value) for value in column) + 5 for column in zip(header, *rows)]
    widths = [int(TEXT_WIDTH * weight / sum(weights)) for weight in weights]
    widths[-1] += TEXT_WIDTH - sum(widths)
    top_bottom = "".join(RULE.format(name=name, size=9, color="56646E") for name in ("top", "bottom"))
    line = RULE.format(name="bottom", size=5, color="85929B")
    margins = "".join(f'<w:{side} w:w="{length}" w:type="dxa"/>' for side, length in
                      (("top", 84), ("left", 92), ("bottom", 84), ("right", 92)))
    grid = "".join(f'<w:gridCol w:w="{width}"/>' for width in widths)
    output = [f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_WIDTH}" w:type="dxa"/><w:jc w:val="center"/>'
              f'<w:tblBorders>{top_bottom}</w:tblBorders><w:tblLayout w:type="fixed"/>'
              f'<w:tblCellMar>{margins}</w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    for index, row in enumerate([header, *rows]):
        heading = index == 0
        header_flag = "<w:tblHeader/>" if heading else ""
        output.append(f'<w:tr><w:trPr><w:cantSplit/>{header_flag}</w:trPr>')
        for column, (value, width) in enumerate(zip(row, widths)):
            appearance = f'<w:tcBorders>{line}</w:tcBorders><w:shd w:fill="EEF3F6"/>' if heading else ""
            style_id = "TableHead" if heading else "TableCell"
            alignment = "left" if column == 0 else "right"
            output.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{appearance}'
                          f'<w:vAlign w:val="center"/></w:tcPr>{paragraph(value, style_id, align=alignment)}</w:tc>')
        output.append("</w:tr>")
    output.append("</w:tbl>")
    return "".join(output)


def document_content(source):
    """处理报告中的段落、三级标题、图题和 Markdown 表格。"""
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    output, images = [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if match := HEADING.fullmatch(line):
            style_id = ("Title", "Heading1", "Heading2")[len(match[1]) - 1]
            new_page = style_id == "Heading1" and match[2].partition(" ")[0] in ("6", "7", "8")
            output.append(paragraph(match[2], style_id, new_page=new_page))
        elif match := PICTURE.fullmatch(line):
            path = source.parent / match[2]
            images.append(path)
            index = len(images)
            captions_and_photo = i + 2 < len(lines) and path.suffix.lower() in (".jpg", ".jpeg")
            if (captions_and_photo and (caption := CAPTION.fullmatch(lines[i]))
                    and (following := PICTURE.fullmatch(lines[i + 1]))
                    and (next_caption := CAPTION.fullmatch(lines[i + 2]))
                    and Path(following[2]).suffix.lower() in (".jpg", ".jpeg")):
                second = source.parent / following[2]
                images.append(second)
                output.append(photo_pair([(path, match[1], index, caption[1]),
                                          (second, following[1], index + 1, next_caption[1])]))
                i += 3
            else:
                output.append(picture(path, match[1], index))
        elif line.startswith("|"):
            rows = [cells(line)]
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            output.append(table(rows))
        elif match := CAPTION.fullmatch(line):
            output.append(paragraph(match[1], "Caption"))
        elif line.startswith("**表 ") and line.endswith("**"):
            output.append(paragraph(line[2:-2], "TableCaption"))
        elif line.startswith("测试日期"):
            output.append(paragraph(line, "Subtitle"))
        else:
            output.append(paragraph(line))
    return "".join(output), images


def relationships(entries):
    parts = (f'<Relationship Id="{i}" Type="{R}/{kind}" Target="{target}"/>' for i, kind, target in entries)
    return f'{XML}<Relationships xmlns="{REL}">{"".join(parts)}</Relationships>'


def build(source, output):
    content, paths = document_content(source)
    section = (f'<w:sectPr><w:footerReference w:type="default" r:id="footer"/>'
               f'<w:pgSz w:w="{PAGE_WIDTH}" w:h="16838"/><w:pgMar w:top="{MARGIN}" w:bottom="{MARGIN}" '
               f'w:left="{MARGIN}" w:right="{MARGIN}" w:header="450" w:footer="570" w:gutter="0"/></w:sectPr>')
    document = (f'{XML}<w:document xmlns:w="{W}" xmlns:r="{R}" xmlns:a="{A}" xmlns:wp="{WP}" '
                f'xmlns:pic="{PIC}"><w:body>{content}{section}</w:body></w:document>')
    footer = (f'{XML}<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
              '<w:fldSimple w:instr="PAGE"/></w:p></w:ftr>')
    types = f'''{XML}<Types xmlns="{CT}">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="jpg" ContentType="image/jpeg"/>
<Default Extension="jpeg" ContentType="image/jpeg"/>
<Default Extension="png" ContentType="image/png"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/footer.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
</Types>'''
    targets = [f"media/figure{i}{p.suffix.lower()}" for i, p in enumerate(paths, 1)]
    mappings = [("styles", "styles", "styles.xml"), ("footer", "footer", "footer.xml")]
    mappings.extend((f"image{i}", "image", value) for i, value in enumerate(targets, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", relationships([("document", "officeDocument", "word/document.xml")]))
        archive.writestr("word/document.xml", document)
        archive.writestr("word/_rels/document.xml.rels", relationships(mappings))
        archive.writestr("word/styles.xml", styles())
        archive.writestr("word/footer.xml", footer)
        for path, target in zip(paths, targets):
            archive.write(path, f"word/{target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "docs/实机定位精度测试报告.md")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/宇树H2右臂定位精度测试报告.docx")
    args = parser.parse_args()
    build(args.source, args.out)
    print(args.out)


if __name__ == "__main__":
    main()

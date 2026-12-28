"""Check that report generation kept the template's styles and page setup.

Requires python-docx (system Python on this PC). Run from project root:
    python scripts/audit_report_format.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

from docx import Document
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
TPL = ROOT / "report" / "template.docx"
REP = ROOT / "report" / "实验五报告.docx"


def canonical_part(path: Path, name: str) -> bytes:
    """Canonical XML: python-docx may re-serialize namespace prefixes only."""
    with zipfile.ZipFile(path) as z:
        return etree.tostring(etree.fromstring(z.read(name)), method="c14n", with_comments=False)


def main() -> None:
    for name in ("word/styles.xml", "word/theme/theme1.xml", "word/header1.xml",
                 "word/footer1.xml", "word/settings.xml"):
        try:
            same = canonical_part(TPL, name) == canonical_part(REP, name)
            print(f"{name}: {'IDENTICAL' if same else 'CHANGED'}")
        except KeyError as e:
            print(f"{name}: missing ({e})")
    dt, dr = Document(TPL), Document(REP)
    print("section counts:", len(dt.sections), len(dr.sections))
    for i, (a, b) in enumerate(zip(dt.sections, dr.sections)):
        print("section", i,
              "page same:", (a.page_width, a.page_height) == (b.page_width, b.page_height),
              "margins same:", (a.left_margin, a.right_margin, a.top_margin, a.bottom_margin) ==
              (b.left_margin, b.right_margin, b.top_margin, b.bottom_margin),
              "header same:", [p.text for p in a.header.paragraphs] == [p.text for p in b.header.paragraphs],
              "footer same:", [p.text for p in a.footer.paragraphs] == [p.text for p in b.footer.paragraphs])
    print("template paragraphs:", len(dt.paragraphs), "report paragraphs:", len(dr.paragraphs))
    gh = [p.text for p in dr.paragraphs if p.text.startswith("GitHub")]
    print("first-page GitHub line:", gh[0] if gh else "MISSING")
    print("Headings:", [p.text for p in dr.paragraphs if p.style.name.startswith("Heading")])


if __name__ == "__main__":
    main()

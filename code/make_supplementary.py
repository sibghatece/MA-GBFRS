"""
make_supplementary.py  -  one Word file with all supplementary figures and tables

Reads what make_assets.py wrote in ../assets:
  FigS1-FigS6 (*.tiff, 1200 dpi), Table_S1.csv, Table_S2.csv, data/Supp_<protocol>_<noise>.csv
and writes ../assets/Supplementary_Material.docx:
  Figs. S1-S6 (portrait pages), then Tables S1-S16 (landscape pages).

Usage:  python make_supplementary.py
"""
import os
import io
import pandas as pd
from PIL import Image
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, "assets")
TITLE = ("Margin-Aware Granular-Ball Fuzzy Rough Sets for Robust Feature Selection Under Label Noise")
NOISE = [0, 5, 10, 15, 20, 25, 30]

FIGS = [("FigS1_dependency_path", "Dependency along the greedy path.", 3.5),
        ("FigS2_granulation", "Granular balls on a toy set with 15 percent label noise.", 6.5),
        ("FigS3_ablation", "Development-fold ablation.", 4.2),
        ("FigS4_win_tie_loss", "Wins, ties and losses of MA-GBFRS.", 6.5),
        ("FigS5_accuracy_vs_time", "Accuracy against run time.", 3.5),
        ("FigS6_T_sensitivity", "Accuracy against the purity threshold T.", 3.5)]

TABLES = [("Table_S1.csv", "Accuracy (%) per dataset, averaged over the seven noise levels"),
          ("Table_S2.csv", "Selected features and run time per fold (leakage-free protocol)")]
for prot, lab in (("optimistic", "optimistic"), ("leakage-free", "leakage-free")):
    for nz in NOISE:
        TABLES.append((os.path.join("data", f"Supp_{prot}_{nz:02d}.csv"),
                       f"Accuracy (%) at {nz} percent label noise, {lab} protocol, mean ± SD over 10 folds"))


def set_cell_margins(table, twips=40):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}"); el.set(qn("w:w"), str(twips)); el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def para(doc, text, size=10, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, after=4, italic_T=False):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.space_before = Pt(0)
    if italic_T and text.endswith(" T."):            # italic T in the Fig. S6 caption
        r = p.add_run(text[:-2]); r.font.size = Pt(size); r.bold = bold
        r = p.add_run("T"); r.font.size = Pt(size); r.italic = True
        r = p.add_run("."); r.font.size = Pt(size)
    else:
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold
    return p


def tiff_png(path):
    """600-dpi greyscale PNG of a 1200-dpi TIFF, to keep the Word file small."""
    im = Image.open(path)
    im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "PNG", dpi=(600, 600)); buf.seek(0)
    return buf


def add_table(doc, df, size):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_cell_margins(t)
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]; cell.text = ""
        r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(size)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row.values):
            s = "" if pd.isna(v) else str(v)
            cells[j].text = ""
            r = cells[j].paragraphs[0].add_run(s); r.font.size = Pt(size)
            cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
    # repeat header row on a page break
    trPr = t.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)
    return t


def main():
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    sec = doc.sections[0]
    for s in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, s, Inches(0.8))

    para(doc, "Supplementary Material", 14, True, after=6)
    para(doc, TITLE, 12, False, after=14)

    para(doc, "Supplementary Figures", 11, True, WD_ALIGN_PARAGRAPH.LEFT, after=8)
    for i, (f, cap, w) in enumerate(FIGS, 1):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(tiff_png(os.path.join(A, f + ".tiff")), width=Inches(w))
        para(doc, f"Fig. S{i}. {cap}", 9, after=16, italic_T=True)

    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for s in ("left_margin", "right_margin"):
        setattr(sec, s, Inches(0.6))
    para(doc, "Supplementary Tables", 11, True, WD_ALIGN_PARAGRAPH.LEFT, after=8)
    for i, (f, cap) in enumerate(TABLES, 1):
        df = pd.read_csv(os.path.join(A, f), dtype=str, keep_default_na=False)
        if i == 1:                                   # Table S1: format numbers to two decimals
            for c in df.columns[2:]:
                df[c] = df[c].map(lambda v: f"{float(v):.2f}" if v not in ("", "-") else v)
        p = para(doc, f"TABLE S{i}", 8, after=0); p.paragraph_format.keep_with_next = True
        p = para(doc, cap.upper(), 8, after=3); p.paragraph_format.keep_with_next = True
        add_table(doc, df, 7 if i > 2 else 8)
        # one page for S1 with S2, then two per-noise tables per page
        if i < len(TABLES):
            if i == 2 or (i > 2 and i % 2 == 0):
                doc.add_page_break()
            else:
                para(doc, "", 6, after=10)
    out = os.path.join(A, "Supplementary_Material.docx")
    doc.save(out)
    return out


if __name__ == "__main__":
    print("written", main())

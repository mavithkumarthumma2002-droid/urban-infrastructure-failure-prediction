"""Helpers for building the A3 poster with python-pptx.

The brief wants A3 and 12pt text. Doing it in code means the tables are
filled straight from the result files, so the numbers on the poster can't
end up different from the analysis.

All positions and sizes are in centimetres.
"""
import math
from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Cm, Pt

PAGE_W, PAGE_H = 29.7, 42.0   # A3 portrait
MARGIN = 1.2
GUTTER = 0.7    # space between the two columns
GAP = 0.4       # space between section cards
PAD = 0.35      # padding inside a card
COL_W = (PAGE_W - 2 * MARGIN - GUTTER) / 2
LEFT_X = MARGIN
RIGHT_X = MARGIN + COL_W + GUTTER
INNER_W = COL_W - 2 * PAD

MIN_FONT = 12
FONT = "Calibri"
DARK = RGBColor(0x37, 0x47, 0x4F)
ACCENT = RGBColor(0xE8, 0x70, 0x2A)
ACCENT_SOFT = RGBColor(0xFB, 0xE3, 0xD3)
CARD = RGBColor(0xF2, 0xF4, 0xF5)
HEAD_FILL = RGBColor(0xCF, 0xD8, 0xDC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0x60, 0x6B, 0x71)

PT_TO_CM = 0.03528


def estimate_lines(text, width_cm, size):
    """Rough number of lines a piece of Calibri text needs in a box.

    0.0142 cm per point is about the average width of a Calibri character.
    Measured by eye on a few test boxes, it doesn't need to be exact.
    """
    if width_cm <= 0:
        raise ValueError("width must be positive")
    chars_per_line = width_cm / (0.0142 * size)
    return max(1, math.ceil(len(text) / chars_per_line))


def bold(text):
    return (text, {"bold": True})


class Poster:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Cm(PAGE_W)
        self.prs.slide_height = Cm(PAGE_H)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])   # blank layout
        self.shapes = self.slide.shapes
        self.last_card = None

    def text(self, x, y, w, paragraphs, size=12, color=DARK, align=PP_ALIGN.LEFT,
             hanging=0.0, space_after=0.12):
        """Add a text box and return its estimated height.

        Each paragraph is either a plain string or a list of (text, style) runs,
        where style can set size, bold and color.
        """
        if size < MIN_FONT:
            raise ValueError(f"font size {size} is below the {MIN_FONT}pt minimum")

        paragraphs = [[(p, {})] if isinstance(p, str) else p for p in paragraphs]
        height = 0.0
        for runs in paragraphs:
            text = "".join(t for t, _ in runs)
            biggest = max(s.get("size", size) for _, s in runs)
            height += estimate_lines(text, w - hanging, biggest) * biggest * PT_TO_CM * 1.15 + space_after

        box = self.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(height))
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

        for i, runs in enumerate(paragraphs):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Cm(space_after)
            if hanging:
                # hanging indent for numbered lists (python-pptx has no direct setting)
                pPr = p._p.get_or_add_pPr()
                pPr.set("marL", str(Cm(hanging)))
                pPr.set("indent", str(-Cm(hanging)))
            for text, style in runs:
                r = p.add_run()
                r.text = text
                r.font.name = FONT
                r.font.size = Pt(style.get("size", size))
                r.font.bold = style.get("bold", False)
                r.font.color.rgb = style.get("color", color)
        return height

    def box(self, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04):
        s = self.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
        s.fill.solid()
        s.fill.fore_color.rgb = fill
        s.line.fill.background()
        s.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            s.adjustments[0] = radius
        return s

    def send_to_back(self, shape):
        tree = self.shapes._spTree
        tree.remove(shape._element)
        tree.insert(2, shape._element)

    def table(self, x, y, col_widths, rows, row_h=0.6, highlight=(), header_cols=1):
        """rows[0] is the header row. highlight is a set of (row, col) cells shown in orange.
        header_cols = how many columns on the left are labels (0 for a normal table)."""
        if not rows or any(len(r) != len(col_widths) for r in rows):
            raise ValueError("every row needs one value per column")

        # words wrap as a whole, so leave some slack on the width
        lines = [max(estimate_lines(c, (col_widths[j] - 0.3) * 0.9, 12) for j, c in enumerate(r)) for r in rows]
        heights = [row_h + (n - 1) * 0.52 for n in lines]

        frame = self.shapes.add_table(len(rows), len(col_widths), Cm(x), Cm(y),
                                      Cm(sum(col_widths)), Cm(sum(heights)))
        table = frame.table
        table.first_row = False
        table.horz_banding = False
        for j, w in enumerate(col_widths):
            table.columns[j].width = Cm(w)

        for i, row in enumerate(rows):
            table.rows[i].height = Cm(heights[i])
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                is_head = i == 0 or j < header_cols
                is_best = (i, j) in highlight
                cell.fill.solid()
                if is_best:
                    cell.fill.fore_color.rgb = ACCENT_SOFT
                elif is_head:
                    cell.fill.fore_color.rgb = HEAD_FILL
                else:
                    cell.fill.fore_color.rgb = WHITE
                cell.margin_left = cell.margin_right = Cm(0.15)
                cell.margin_top = cell.margin_bottom = Cm(0.04)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE

                p = cell.text_frame.paragraphs[0]
                r = p.add_run()
                r.text = str(value)
                r.font.name = FONT
                r.font.size = Pt(12)
                r.font.bold = is_head or is_best
                r.font.color.rgb = DARK
                if header_cols and j >= header_cols:
                    p.alignment = PP_ALIGN.CENTER
        return sum(heights)

    def picture(self, path, x, y, w):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Chart {path.name} is missing - run `python main.py charts`")
        pic = self.shapes.add_picture(str(path), Cm(x), Cm(y), width=Cm(w))
        return pic.height.cm

    def section(self, x, y, number, title, build):
        """Grey card with a numbered circle and a heading.

        build(x, y, w) draws the content and returns its height, the card is
        then sized to fit around it. Returns the y position for the next card.
        """
        circle = self.box(x + PAD, y + PAD, 0.85, 0.85, ACCENT, shape=MSO_SHAPE.OVAL)
        tf = circle.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(number)
        r.font.name = FONT
        r.font.size = Pt(15)
        r.font.bold = True
        r.font.color.rgb = WHITE

        self.text(x + PAD + 1.1, y + PAD + 0.03, INNER_W - 1.1, [[(title, {"bold": True, "size": 18})]],
                  space_after=0)
        top = y + PAD + 1.15
        used = build(x + PAD, top, INNER_W)
        height = (top - y) + used + PAD

        card = self.box(x, y, COL_W, height, CARD, radius=0.025)
        self.send_to_back(card)
        self.last_card = card
        print(f"  section {number}: {y:5.1f} -> {y + height:5.1f} cm")
        return y + height + GAP

    def save(self, path, title=""):
        # the default template still has its own description and 2013 dates in it
        # (pptx stores these times as UTC)
        now = datetime.utcnow()
        props = self.prs.core_properties
        props.title = title
        props.author = ""
        props.last_modified_by = ""
        props.comments = ""
        props.created = now
        props.modified = now
        self.prs.save(str(path))

"""Checks on the finished poster: A3, one page, nothing smaller than 12pt,
nothing running off the page. Needs the earlier pipeline steps to have been run."""
import pytest
from pptx.util import Cm, Pt

from src.poster import build, read_inputs
from src.poster_layout import MARGIN, PAGE_H, Poster


@pytest.fixture(scope="module")
def poster():
    try:
        data = read_inputs()
    except FileNotFoundError as err:
        pytest.skip(str(err))
    p = Poster()
    build(p, data)
    return p


def all_runs(poster):
    for shape in poster.slide.shapes:
        if shape.has_text_frame:
            for para in shape.text_frame.paragraphs:
                yield from para.runs
        if shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    for para in cell.text_frame.paragraphs:
                        yield from para.runs


def test_single_a3_page(poster):
    assert len(poster.prs.slides) == 1
    assert poster.prs.slide_width == Cm(29.7)
    assert poster.prs.slide_height == Cm(42)


def test_no_text_below_12pt(poster):
    sizes = [r.font.size for r in all_runs(poster) if r.text.strip()]
    assert sizes
    assert min(sizes) >= Pt(12)


def test_everything_fits_on_the_page(poster):
    limit = Cm(PAGE_H - MARGIN + 0.05)
    for shape in poster.slide.shapes:
        assert shape.top + shape.height <= limit


def test_student_number_is_at_the_top(poster):
    top_text = [s.text_frame.text for s in poster.slide.shapes
                if s.has_text_frame and s.top < Cm(1.5)]
    assert any("Student number" in t for t in top_text)


def test_all_brief_sections_present(poster):
    text = " ".join(r.text for r in all_runs(poster))
    for heading in ["Method", "Variables", "Data cleaning", "Models, hyperparameters",
                    "Final model", "Extra insight", "References"]:
        assert heading in text

import pytest
from pptx.util import Cm

from src.poster_layout import COL_W, INNER_W, PAGE_H, PAGE_W, Poster, estimate_lines


def test_page_is_a3():
    poster = Poster()
    assert poster.prs.slide_width == Cm(PAGE_W)
    assert poster.prs.slide_height == Cm(PAGE_H)
    assert (PAGE_W, PAGE_H) == (29.7, 42.0)


def test_two_columns_fit_on_the_page():
    assert 2 * COL_W < PAGE_W
    assert INNER_W < COL_W


def test_longer_text_needs_more_lines():
    short = estimate_lines("a" * 20, 10, 12)
    long = estimate_lines("a" * 400, 10, 12)
    assert short == 1
    assert long > short


def test_bad_width_raises():
    with pytest.raises(ValueError):
        estimate_lines("text", 0, 12)


def test_small_font_is_refused():
    with pytest.raises(ValueError, match="12pt"):
        Poster().text(1, 1, 10, ["too small"], size=10)


def test_table_rows_must_match_columns():
    with pytest.raises(ValueError):
        Poster().table(1, 1, [3, 3], [["a", "b"], ["only one"]])


def test_missing_picture_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Poster().picture(tmp_path / "nope.png", 1, 1, 5)


def test_section_returns_position_below_card():
    poster = Poster()
    next_y = poster.section(1.2, 5, 2, "Test", lambda x, y, w: 3.0)
    assert next_y > 5 + 3.0
    assert poster.last_card is not None

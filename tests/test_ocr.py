import pytest

from pennywatch.ocr import parse_mint, parse_year, read_date_and_mint, tesseract_available
from pennywatch.synth import render_class, rotate_image


def test_parse_year_accepts_a_lincoln_cent_and_rejects_garbage():
    assert parse_year("the date is 1958.") == 1958
    assert parse_year("11955") == 1955
    assert parse_year("hello") is None
    assert parse_year("9999") is None
    assert parse_year("1867") is None


def test_parse_mint_wants_a_single_letter():
    assert parse_mint("D") == "D"
    assert parse_mint(" s ") == "S"
    assert parse_mint("P") == "P"
    assert parse_mint("DS") is None
    assert parse_mint("") is None
    assert parse_mint("8") is None


@pytest.mark.skipif(not tesseract_available(), reason="tesseract is not installed")
def test_reads_a_synthetic_date_and_mint_mark():
    result = read_date_and_mint(render_class("obverse", year=1955, mint="D"))
    assert result.available is True
    assert result.year == 1955
    assert result.mint == "D"
    assert result.confidence >= 0.5


@pytest.mark.skipif(not tesseract_available(), reason="tesseract is not installed")
def test_blank_mint_box_means_no_mint_mark():
    result = read_date_and_mint(render_class("obverse", year=2015, mint=None))
    assert result.year == 2015
    assert result.mint == ""
    assert result.confidence >= 0.5


@pytest.mark.skipif(not tesseract_available(), reason="tesseract is not installed")
def test_reads_a_rotated_obverse():
    image = rotate_image(render_class("obverse", year=1931, mint="S"), 20)
    result = read_date_and_mint(image)
    assert result.year == 1931
    assert result.mint == "S"
    assert result.confidence >= 0.45

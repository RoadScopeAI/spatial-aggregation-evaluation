import struct

import pytest

from render_submission_visuals import page_number, png_dimensions


def test_png_dimensions_reads_ihdr(tmp_path):
    path = tmp_path / "page-1.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1224, 1584))
    assert png_dimensions(path) == (1224, 1584)


def test_page_number_enforces_pdftoppm_names(tmp_path):
    assert page_number(tmp_path / "page-12.png") == 12
    with pytest.raises(ValueError):
        page_number(tmp_path / "page.png")
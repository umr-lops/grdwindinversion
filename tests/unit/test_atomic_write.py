import os

import pytest

from grdwindinversion.utils import atomic_write


def test_atomic_write_success(tmp_path):
    out = tmp_path / "sub" / "out.nc"
    with atomic_write(out) as tmp:
        assert os.path.dirname(tmp) == str(out.parent)
        assert tmp.endswith(".nc")
        with open(tmp, "w") as f:
            f.write("new")
        assert not out.exists()
    assert out.read_text() == "new"
    assert os.listdir(out.parent) == ["out.nc"]


def test_atomic_write_error_keeps_previous_file(tmp_path):
    out = tmp_path / "out.nc"
    out.write_text("old")
    with pytest.raises(RuntimeError):
        with atomic_write(out) as tmp:
            with open(tmp, "w") as f:
                f.write("partial")
            raise RuntimeError("killed during write")
    assert out.read_text() == "old"
    assert os.listdir(tmp_path) == ["out.nc"]


def test_atomic_write_error_no_previous_file(tmp_path):
    out = tmp_path / "out.nc"
    with pytest.raises(RuntimeError):
        with atomic_write(out) as tmp:
            with open(tmp, "w") as f:
                f.write("partial")
            raise RuntimeError("killed during write")
    assert os.listdir(tmp_path) == []

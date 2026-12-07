"""Placement of the value labels of the bars in the figure of the demonstration."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("make_figures", os.path.join(ROOT, "scripts", "make_figures.py"))
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)


def test_label_stands_above_the_error_bar_when_it_is_clear_of_the_target_line():
    y, va, inside = mf.bar_label(0.33, 0.02, height=0.12)
    assert va == "bottom" and not inside and 0.35 < y < 0.45


def test_label_moves_into_the_bar_when_it_would_cover_the_target_line():
    y, va, inside = mf.bar_label(0.75, 0.10, height=0.12)
    assert inside and va == "top" and y < 0.65


def test_label_stands_above_a_bar_that_ends_above_the_target_line():
    y, va, inside = mf.bar_label(1.31, 0.17, height=0.12)
    assert va == "bottom" and not inside and y > 1.48

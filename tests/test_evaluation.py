"""Blocks of test images of the evaluation on the emulator (scripts/run_emulator.py)."""
import importlib.util
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_evaluation_blocks_are_class_balanced_and_disjoint():
    spec2 = importlib.util.spec_from_file_location("run_emulator", os.path.join(ROOT, "scripts", "run_emulator.py"))
    run_emulator = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(run_emulator)
    y = np.array([0, 1] * 50)
    blocks = [run_emulator.eval_indices(y, 2, 10, b) for b in range(5)]
    for idx in blocks:
        assert len(idx) == 20 and (y[idx] == 0).sum() == 10 and (y[idx] == 1).sum() == 10
    assert len(np.unique(np.concatenate(blocks))) == 100           # five blocks cover all images once
    # block 0 is the first images of every class
    assert np.array_equal(blocks[0], np.sort(np.concatenate([np.flatnonzero(y == c)[:10] for c in (0, 1)])))

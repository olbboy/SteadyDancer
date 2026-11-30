import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "preprocess"))

HAS_MPS = torch.backends.mps.is_available()

requires_mps = pytest.mark.skipif(not HAS_MPS, reason="needs an Apple GPU (MPS)")


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    yield

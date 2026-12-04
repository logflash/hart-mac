"""Run PyTorch replay on the CPU in full precision, even on a Mac with MPS."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

import hart.utils.tools as device_tools


@contextmanager
def cpu_replay():

    # HART uses get_device() to place the VAE, random generator, and sampling tensors.
    with patch.object(device_tools, "__device", "cpu"):

        # Keep FP32 operations in full precision even if the caller enabled CPU autocast.
        with torch.autocast("cpu", enabled=False):
            yield

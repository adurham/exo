"""Run pytest with MLX's default device forced to CPU, so a test run on a Studio that serves a live lane never queues work on the GPU the lane is using.
usage: <venv>/bin/python pytest_cpu.py <pytest args>   (cwd = the checkout; PYTHONPATH = the checkout)"""
import sys

import mlx.core as mx

mx.set_default_device(mx.cpu)
import pytest  # noqa: E402

sys.exit(pytest.main(sys.argv[1:]))

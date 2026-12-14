"""Sanity check for a cloud session: GPUs visible to PyTorch and Warp, G1 tracking task importable."""
import torch

print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "PyTorch does not see a GPU. Enable a GPU accelerator and rerun."
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i}", torch.cuda.get_device_name(i))

import warp as wp

wp.init()
print("Warp CUDA devices:", [str(d) for d in wp.get_cuda_devices()])

import mujoco_playground.tasks.whole_body.tracking as tracking

print("G1 whole-body tracking task importable:", tracking.__name__)

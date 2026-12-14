# Experiment 01 — GPU Memory Management

## Objective

Understand CPU-to-GPU tensor transfer and PyTorch's
CUDA caching allocator.

## Environment

- GPU: NVIDIA RTX 2050
- PyTorch: 2.8.0+cu128
- CUDA Runtime: 12.8
- Python: 3.11.9
- CUDA-visible memory: 3772.75 MiB

## Experiment

Created an 8192 x 8192 FP32 tensor on the CPU
and transferred it to the GPU.

Expected memory consumption:

8192 * 8192 * 4 bytes = 256 MiB

## Results

| Stage | Allocated (MiB) | Reserved (MiB) | Free (MiB) |
|---|---:|---:|---:|
| Initial | 0 | 0 | 3682.38 |
| CPU allocation | 0 | 0 | 3682.38 |
| GPU transfer | 256 | 256 | 3426.38 |
| Tensor deletion | 0 | 256 | 3426.38 |
| Empty cache | 0 | 0 | 3682.38 |

## Observations

- CPU tensor creation did not consume GPU memory.
- GPU transfer consumed exactly 256 MiB.
- Deleting the tensor released its active allocation.
- PyTorch retained 256 MiB for future allocations.
- empty_cache() returned unused cached memory to CUDA.

## Reproduce

Run `python scripts/gpu_check.py`.



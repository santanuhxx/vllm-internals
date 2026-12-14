import torch

MIB = 1024 ** 2


def show_memory(stage):
    free, total = torch.cuda.mem_get_info()

    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()

    print(f"\n--- {stage} ---")
    print(f"Allocated : {allocated / MIB:.2f} MiB")
    print(f"Reserved  : {reserved / MIB:.2f} MiB")
    print(f"Free      : {free / MIB:.2f} MiB")
    print(f"Total     : {total / MIB:.2f} MiB")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    print("GPU:", torch.cuda.get_device_name(0))

    show_memory("Initial State")

    cpu_tensor = torch.ones(
        (8192, 8192),
        dtype=torch.float32,
        device="cpu"
    )

    show_memory("After CPU Allocation")

    gpu_tensor = cpu_tensor.to("cuda")

    torch.cuda.synchronize()

    show_memory("After GPU Transfer")

    del gpu_tensor

    show_memory("After Tensor Deletion")

    torch.cuda.empty_cache()

    show_memory("After Empty Cache")


if __name__ == "__main__":
    main()
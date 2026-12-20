"""Checks of the ninfer module shared by the per-target real-artifact tests."""

import ctypes
import os
import struct
import subprocess

DTYPES = ("bfloat16", "float32", "int32", "float16", "int8", "uint8")


def as_f32(values):
    return [struct.pack("<f", v) for v in values]


def gpu_process_mib():
    rows = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    for row in rows:
        pid, used = (field.strip() for field in row.split(","))
        if int(pid) == os.getpid():
            return int(used)
    return 0


def first_matrix(table, dtype, rank=2):
    """The first device plane of ``dtype`` with ``rank`` dimensions and at least 64 rows: a
    matrix, or with a higher rank a tiled one."""
    return next(
        plane
        for obj in table
        if obj.placement == "device"
        for plane in obj.planes
        if plane.dtype == dtype and len(plane.shape) == rank and plane.shape[0] >= 64
        and (rank > 2 or plane.shape[1] >= 64)
    )


def check_one_context(engine, plane):
    """The module links no shared CUDA runtime, and the Engine's weights, torch's tensors and the
    current context are all the device's primary context."""
    import ninfer
    import torch

    needed = subprocess.run(["readelf", "-d", ninfer.__file__], capture_output=True, text=True)
    assert "libcudart" not in needed.stdout
    cuda = ctypes.CDLL("libcuda.so.1")
    current, primary = ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuCtxGetCurrent(ctypes.byref(current)) == 0
    assert cuda.cuDevicePrimaryCtxRetain(ctypes.byref(primary), 0) == 0
    cuda.cuDevicePrimaryCtxRelease(0)

    def context_of(pointer):
        context = ctypes.c_void_p()
        attribute = 1  # CU_POINTER_ATTRIBUTE_CONTEXT
        status = cuda.cuPointerGetAttribute(
            ctypes.byref(context), attribute, ctypes.c_uint64(pointer)
        )
        assert status == 0
        return context.value

    tensor = torch.ones(4, device="cuda")
    assert current.value == primary.value
    assert context_of(torch.from_dlpack(plane).data_ptr()) == primary.value
    assert context_of(tensor.data_ptr()) == primary.value


def check_views(engine):
    """Every plane's DLPack view has its described dtype, shape, address, row pitch and device,
    and a mapped-host object reads the same rows through its device mapping. Returns one plane
    per (placement, dtype, rank)."""
    import torch

    table = engine.weight_table()
    sampled = {}
    for obj in table:
        for plane in obj.planes:
            view = torch.from_dlpack(plane)
            assert view.dtype == getattr(torch, plane.dtype) and plane.dtype in DTYPES
            assert list(view.shape) == plane.shape
            assert view.data_ptr() == obj.base + plane.offset_bytes
            assert view.device.type == ("cuda" if obj.placement == "device" else "cpu")
            if view.dim() > 1:
                assert view.stride(0) * view.element_size() == plane.row_pitch_bytes
            sampled.setdefault((obj.placement, plane.dtype, view.dim()), plane)

    mapped = next(obj for obj in table if obj.placement == "mapped_host")
    host = torch.from_dlpack(mapped.planes[0])
    remapped = engine.weight_table(mapped_host_device="cuda")[table.index(mapped)]
    device = torch.from_dlpack(remapped.planes[0])
    assert device.device.type == "cuda"
    rows = torch.arange(0, host.shape[0], host.shape[0] // 1024)
    assert torch.equal(device[rows.cuda()].cpu(), host[rows])
    return sampled

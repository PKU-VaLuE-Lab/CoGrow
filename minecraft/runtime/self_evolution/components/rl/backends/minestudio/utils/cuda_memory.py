"""CUDA cache reservation helpers shared by RL runtime code."""

from __future__ import annotations

from typing import Any, Dict, List

import torch


_GIB = 1024**3


def prewarm_cuda_cache(device: str, target_gb: float) -> Dict[str, Any]:
    """Grow one process's reusable CUDA cache to an absolute target size."""

    summary: Dict[str, Any] = {
        "device": str(device),
        "target_gb": float(target_gb),
        "cache_prewarmed": False,
    }
    if not str(device).startswith("cuda") or float(target_gb) <= 0.0 or not torch.cuda.is_available():
        return summary

    cuda_device = torch.device(device)
    target_bytes = int(float(target_gb) * _GIB)
    reserved_before = int(torch.cuda.memory_reserved(cuda_device))
    allocated_before = int(torch.cuda.memory_allocated(cuda_device))
    # Stop at the actual reservation target: cached fragments need not become
    # live allocations, and may not be reusable by these large chunks.
    chunks: List[torch.Tensor] = []
    chunk_bytes = 512 * 1024**2
    allocated = 0
    reserved = reserved_before
    while reserved < target_bytes:
        request = min(chunk_bytes, target_bytes - reserved)
        chunk = torch.empty((int(request),), dtype=torch.uint8, device=cuda_device)
        # ``expandable_segments`` may reserve virtual address space without
        # committing all pages to physical VRAM. Touch each chunk so this is a
        # real driver-visible reservation.
        chunk.zero_()
        chunks.append(chunk)
        allocated += int(request)
        reserved = int(torch.cuda.memory_reserved(cuda_device))

    # Finish the page-touch kernels before releasing the tensors to the cache.
    torch.cuda.synchronize(cuda_device)
    # Dropping the temporary tensors leaves their blocks in this process's
    # caching allocator so real trainer tensors can reuse them.
    chunks.clear()
    reserved_after = int(torch.cuda.memory_reserved(cuda_device))
    summary.update(
        {
            "cache_prewarmed": bool(reserved_after > reserved_before or reserved_before >= target_bytes),
            "reserved_before_gb": round(reserved_before / _GIB, 3),
            "allocated_before_gb": round(allocated_before / _GIB, 3),
            "reserved_after_gb": round(reserved_after / _GIB, 3),
            "allocated_for_prewarm_gb": round(allocated / _GIB, 3),
        }
    )
    return summary


def prewarm_cuda_cache_leaving_headroom(device: str, headroom_gb: float) -> Dict[str, Any]:
    """Claim available memory while retaining driver-level headroom."""

    summary: Dict[str, Any] = {
        "device": str(device),
        "headroom_gb": float(headroom_gb),
        "cache_prewarmed": False,
    }
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return summary

    cuda_device = torch.device(device)
    reserved_before = int(torch.cuda.memory_reserved(cuda_device))
    free_before, total_bytes = torch.cuda.mem_get_info(cuda_device)
    target_bytes = reserved_before + max(0, int(free_before) - int(float(headroom_gb) * _GIB))
    summary = prewarm_cuda_cache(str(device), target_bytes / _GIB)
    summary.update(
        {
            "headroom_gb": float(headroom_gb),
            "free_before_gb": round(int(free_before) / _GIB, 3),
            "total_gb": round(int(total_bytes) / _GIB, 3),
        }
    )
    return summary


def prewarm_cuda_cache_to_target_leaving_headroom(
    device: str,
    target_gb: float,
    headroom_gb: float,
) -> Dict[str, Any]:
    """Grow cache toward ``target_gb`` without consuming driver headroom."""

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {
            "device": str(device),
            "target_gb": float(target_gb),
            "headroom_gb": float(headroom_gb),
            "cache_prewarmed": False,
        }

    cuda_device = torch.device(device)
    reserved_before = int(torch.cuda.memory_reserved(cuda_device))
    free_before, total_bytes = torch.cuda.mem_get_info(cuda_device)
    safe_target_bytes = reserved_before + max(
        0,
        int(free_before) - int(float(headroom_gb) * _GIB),
    )
    requested_target_bytes = int(float(target_gb) * _GIB)
    effective_target_bytes = min(requested_target_bytes, safe_target_bytes)
    summary = prewarm_cuda_cache(str(device), effective_target_bytes / _GIB)
    summary.update(
        {
            "requested_target_gb": float(target_gb),
            "headroom_gb": float(headroom_gb),
            "target_capped_by_headroom": bool(effective_target_bytes < requested_target_bytes),
            "free_before_gb": round(int(free_before) / _GIB, 3),
            "total_gb": round(int(total_bytes) / _GIB, 3),
        }
    )
    return summary

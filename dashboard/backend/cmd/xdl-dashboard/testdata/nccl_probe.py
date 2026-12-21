"""Small, real two-rank CUDA/NCCL training workload for restart acceptance."""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def emit(kind: str, payload: dict[str, Any]) -> None:
    print(
        "XDL_EVENT\t"
        + json.dumps({"type": kind, "payload": payload, "reliable": True}),
        flush=True,
    )


def main() -> None:
    directory = Path(os.environ["XDL_DASHBOARD_MANIFEST"]).parent
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 2
        model = DistributedDataParallel(
            torch.nn.Linear(16, 4).to(device), device_ids=[local_rank]
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        data = torch.randn((16, 16), device=device) + rank
        progress = directory / f"nccl-rank-{rank}.json"
        temporary = progress.with_suffix(".tmp")
        if rank == 0:
            emit("run_state", {"state": "running"})
        for step in range(1, 20_001):
            optimizer.zero_grad(set_to_none=True)
            loss = model(data).square().mean()
            loss.backward()
            optimizer.step()
            if step % 5 == 0:
                value = float(loss.detach().item())
                temporary.write_text(
                    json.dumps(
                        {
                            "pid": os.getpid(),
                            "step": step,
                            "rank": rank,
                            "local_rank": local_rank,
                            "cuda_device": torch.cuda.current_device(),
                            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                            "backend": dist.get_backend(),
                        }
                    ),
                    encoding="utf-8",
                )
                temporary.replace(progress)
                if rank == 0:
                    emit("metrics", {"global_step": step, "epoch": 0, "loss": value})
            time.sleep(0.02)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

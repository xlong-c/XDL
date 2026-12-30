"""Discover XPU devices and read memory information from the worker runtime."""

import json
import os


def main() -> None:
    # Read physical ordinals; the runner applies the selected mask per job.
    os.environ.pop("ZE_AFFINITY_MASK", None)
    import torch

    devices = []
    xpu = getattr(torch, "xpu", None)
    if xpu is not None:
        for index in range(xpu.device_count()):
            device = {"index": index, "name": xpu.get_device_name(index)}
            try:
                free, total = xpu.mem_get_info(index)
            except (AttributeError, NotImplementedError, RuntimeError):
                pass  # Inventory is usable even if the driver cannot report memory.
            else:
                if 0 <= free <= total and total > 0:
                    device["memory_total_mib"] = total / (1024**2)
                    device["memory_used_mib"] = (total - free) / (1024**2)
            devices.append(device)
    print(json.dumps(devices))


if __name__ == "__main__":
    main()

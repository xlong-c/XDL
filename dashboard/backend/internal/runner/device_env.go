package runner

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

// deviceEnvironment 返回 run 子进程需要的设备可见性环境变量.
//
// run.Devices 是提交时由服务端设备清单确认的索引. 现有 Dashboard 只实现了
// NVIDIA 清单与调度, 因此未声明 accelerator 时保持原有语义: 有索引就注入
// CUDA_VISIBLE_DEVICES. 其他加速器必须由 ConfigJSON["accelerator"] 显式声明,
// 不能把同一组索引同时猜测为 CUDA 与 XPU 设备.
func deviceEnvironment(run store.Run) ([]string, error) {
	accelerator := ""
	if raw, declared := run.ConfigJSON["accelerator"]; declared {
		text, ok := raw.(string)
		if !ok {
			return nil, fmt.Errorf("accelerator must be a string, got %T", raw)
		}
		accelerator = strings.TrimSpace(text)
	}
	if accelerator == "" {
		if len(run.Devices) == 0 {
			return nil, nil
		}
		accelerator = "cuda"
	}
	for _, device := range run.Devices {
		if device < 0 {
			return nil, fmt.Errorf("accelerator device id must be non-negative: %d", device)
		}
	}
	switch accelerator {
	case "cuda":
		if len(run.Devices) == 0 {
			return nil, nil
		}
		return []string{"CUDA_VISIBLE_DEVICES=" + joinDeviceIndices(run.Devices)}, nil
	case "xpu":
		if len(run.Devices) == 0 {
			return nil, nil
		}
		// PyTorch XPU 从 ZE_AFFINITY_MASK 解析可见设备, 并把首个可见设备编号为 0.
		return []string{"ZE_AFFINITY_MASK=" + joinDeviceIndices(run.Devices)}, nil
	case "cpu":
		if len(run.Devices) > 0 {
			return nil, fmt.Errorf("cpu accelerator cannot reserve devices %v", run.Devices)
		}
		return nil, nil
	case "auto":
		if len(run.Devices) > 0 {
			return nil, fmt.Errorf("auto accelerator cannot reserve explicit devices %v", run.Devices)
		}
		return nil, nil
	default:
		return nil, fmt.Errorf("unsupported accelerator %q", accelerator)
	}
}

func joinDeviceIndices(devices []int) string {
	values := make([]string, len(devices))
	for i, device := range devices {
		values[i] = strconv.Itoa(device)
	}
	return strings.Join(values, ",")
}

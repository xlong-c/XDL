package system

import (
	"context"
	"os"
	"reflect"
	"strings"
	"testing"
)

func TestTorchXPUProviderRealB390(t *testing.T) {
	python := os.Getenv("XDL_DASHBOARD_E2E_PYTHON")
	if python == "" {
		t.Skip("set XDL_DASHBOARD_E2E_PYTHON for real XPU acceptance")
	}
	devices, err := newTorchXPUProvider(python).Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(devices) == 0 {
		t.Fatal("real PyTorch XPU provider returned no devices")
	}
	if !strings.Contains(devices[0]["name"].(string), "B390") {
		t.Fatalf("unexpected real device: %#v", devices[0])
	}
	if devices[0]["accelerator"] != "xpu" || devices[0]["memory_total_mib"] == nil || devices[0]["memory_used_mib"] == nil {
		t.Fatalf("real device lacks XPU/memory fields: %#v", devices[0])
	}
}

func TestTorchXPUProviderReportsMeasuredMemoryAndCachesProbe(t *testing.T) {
	provider := newTorchXPUProvider("worker-python")
	calls := 0
	provider.run = func(_ context.Context, binary string, args ...string) ([]byte, error) {
		calls++
		if binary != "worker-python" || !reflect.DeepEqual(args, []string{"-I", "-c", torchXPUProbe}) {
			t.Fatal("expected isolated probe using the configured worker interpreter")
		}
		return []byte(`[{"index":0,"name":"Arc B390","memory_total_mib":16000,"memory_used_mib":1024},{"index":1,"name":"Other XPU"}]`), nil
	}
	want := []map[string]any{
		{"index": 0, "name": "Arc B390", "accelerator": "xpu", "memory_total_mib": 16000.0, "memory_used_mib": 1024.0},
		{"index": 1, "name": "Other XPU", "accelerator": "xpu"},
	}
	for range 2 {
		if got, err := provider.Collect(context.Background()); err != nil || !reflect.DeepEqual(got, want) {
			t.Fatalf("Collect() = %#v, %v; want %#v", got, err, want)
		}
	}
	if calls != 1 {
		t.Fatalf("probe started %d times, want one", calls)
	}
}

func TestMultiGPUProviderAcceptsEmptyInventory(t *testing.T) {
	provider := newTorchXPUProvider("worker-python")
	provider.run = func(context.Context, string, ...string) ([]byte, error) { return []byte(`[]`), nil }
	multi := multiGPUProvider{providers: []optionalGPUProvider{provider}}
	if got, err := multi.Collect(context.Background()); err != nil || got == nil || len(got) != 0 {
		t.Fatalf("Collect() = %#v, %v; want empty inventory", got, err)
	}
}

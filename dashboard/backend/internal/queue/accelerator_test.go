package queue

import (
	"context"
	"strings"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type fixedGPUInventory []map[string]any

func (inventory fixedGPUInventory) Collect(context.Context) ([]map[string]any, error) {
	return inventory, nil
}

func TestNormalizeAccelerator(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		devices   []int
		want      string
		wantError bool
	}{
		{name: "legacy cpu", want: "cpu"},
		{name: "legacy cuda", devices: []int{0}, want: "cuda"},
		{name: "explicit xpu", input: "xpu", devices: []int{0}, want: "xpu"},
		{name: "explicit auto", input: "auto", want: "auto"},
		{name: "cpu with device", input: "cpu", devices: []int{0}, wantError: true},
		{name: "xpu without device", input: "xpu", wantError: true},
		{name: "auto with device", input: "auto", devices: []int{0}, wantError: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := normalizeAccelerator(test.input, test.devices)
			if test.wantError {
				if err == nil {
					t.Fatal("expected validation error")
				}
				return
			}
			if err != nil || got != test.want {
				t.Fatalf("normalizeAccelerator() = %q, %v; want %q", got, err, test.want)
			}
		})
	}
}

func TestValidateDeviceIDsFiltersAcceleratorKind(t *testing.T) {
	manager := &Manager{gpu: fixedGPUInventory{
		{"index": 0, "accelerator": "cuda"},
		{"index": 0, "accelerator": "xpu"},
	}}
	for _, accelerator := range []string{"cuda", "xpu"} {
		if err := manager.validateDeviceIDs(context.Background(), accelerator, []int{0}); err != nil {
			t.Fatalf("validate %s device: %v", accelerator, err)
		}
	}
	err := manager.validateDeviceIDs(context.Background(), "xpu", []int{1})
	if err == nil || !strings.Contains(err.Error(), "xpu device 1") {
		t.Fatalf("unexpected missing-device error: %v", err)
	}
}

func TestAutomaticAcceleratorReservesQueueExclusively(t *testing.T) {
	manager := &Manager{
		cfg:         config.Config{MaxParallelRuns: 4},
		active:      make(map[string]store.Run),
		deviceOwner: make(map[int]string),
	}
	auto := store.Run{ID: "auto", ConfigJSON: map[string]any{"accelerator": "auto"}}
	cpu := store.Run{ID: "cpu", ConfigJSON: map[string]any{"accelerator": "cpu"}}
	if !manager.canStartLocked(auto) {
		t.Fatal("auto run should start when queue is idle")
	}
	manager.reserveLocked(auto)
	if manager.canStartLocked(cpu) {
		t.Fatal("CPU run must wait while auto may claim an accelerator")
	}
	manager.onRunnerExit(auto.ID)
	if !manager.canStartLocked(cpu) {
		t.Fatal("CPU run should start after auto run exits")
	}
}

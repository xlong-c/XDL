package system

import (
	"context"
	"reflect"
	"testing"
)

func TestXPUProviderUsesDiscoveryAndTelemetryCommands(t *testing.T) {
	var calls [][]string
	provider := &XPUProvider{
		binary: "xpu-smi",
		run: func(_ context.Context, binary string, args ...string) ([]byte, error) {
			if binary != "xpu-smi" {
				t.Fatalf("unexpected binary: %s", binary)
			}
			calls = append(calls, append([]string{}, args...))
			if len(calls) == 1 {
				return []byte(`{"device_list":[{"device_id":2,"device_name":"Intel Arc","memory_physical_size":8192}]}`), nil
			}
			return []byte("Timestamp,DeviceId,TileId,Average % utilization of all GPU Engines,GPU Power (W),GPU Core Temperature (Celsius Degree),GPU Memory Utilization (%),GPU Memory Used (MiB)\n" +
				"12:00:00,2,0,31.5,44,52,20,1024\n"), nil
		},
	}

	devices, err := provider.Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(devices) != 1 {
		t.Fatalf("got %d devices", len(devices))
	}
	want := map[string]any{
		"index": 2, "accelerator": "xpu", "name": "Intel Arc",
		"memory_total_mib": float64(8192), "utilization": 31.5,
		"power_w": 44.0, "temperature_c": 52.0,
		"memory_utilization": 20.0, "memory_used_mib": 1024.0,
	}
	if !reflect.DeepEqual(devices[0], want) {
		t.Fatalf("device = %#v, want %#v", devices[0], want)
	}
	if len(calls) != 2 || !reflect.DeepEqual(calls[0], []string{"discovery", "-j"}) {
		t.Fatalf("commands = %#v", calls)
	}
	if !reflect.DeepEqual(calls[1], []string{"dump", "-d", "2", "-m", "0,1,3,5,18", "-i", "1", "-n", "1"}) {
		t.Fatalf("telemetry command = %#v", calls[1])
	}
}

func TestParseXPUDumpLeavesUnavailableMetricsAbsent(t *testing.T) {
	devices, err := parseXPUDump(
		[]byte("Timestamp,DeviceId,Average % utilization of all GPU Engines\n12:00:00,0,15\n"),
		map[int]xpuDevice{0: {Index: 0}},
	)
	if err != nil {
		t.Fatal(err)
	}
	if devices[0]["utilization"] != 15.0 {
		t.Fatalf("utilization = %#v", devices[0]["utilization"])
	}
	if _, exists := devices[0]["temperature_c"]; exists {
		t.Fatal("missing temperature was reported as a fabricated value")
	}
}

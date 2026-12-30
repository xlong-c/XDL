package runner

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestDeviceEnvironment(t *testing.T) {
	tests := []struct {
		name    string
		devices []int
		config  map[string]any
		want    []string
		wantErr bool
	}{
		{name: "cpu without devices", want: nil},
		{name: "legacy cuda default", devices: []int{0, 2}, want: []string{"CUDA_VISIBLE_DEVICES=0,2"}},
		{name: "explicit cuda", devices: []int{1}, config: map[string]any{"accelerator": "cuda"}, want: []string{"CUDA_VISIBLE_DEVICES=1"}},
		{name: "xpu single", devices: []int{0}, config: map[string]any{"accelerator": "xpu"}, want: []string{"ZE_AFFINITY_MASK=0"}},
		{name: "xpu multi", devices: []int{0, 2}, config: map[string]any{"accelerator": "xpu"}, want: []string{"ZE_AFFINITY_MASK=0,2"}},
		{name: "xpu without devices", config: map[string]any{"accelerator": "xpu"}, want: nil},
		{name: "cpu explicit", config: map[string]any{"accelerator": "cpu"}, want: nil},
		{name: "auto explicit", config: map[string]any{"accelerator": "auto"}, want: nil},
		{name: "cpu with devices rejected", devices: []int{0}, config: map[string]any{"accelerator": "cpu"}, wantErr: true},
		{name: "unknown accelerator rejected", devices: []int{0}, config: map[string]any{"accelerator": "rocm"}, wantErr: true},
		{name: "non string accelerator rejected", devices: []int{0}, config: map[string]any{"accelerator": 1}, wantErr: true},
		{name: "negative device rejected", devices: []int{-1}, config: map[string]any{"accelerator": "xpu"}, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := tt.config
			if cfg == nil {
				cfg = map[string]any{}
			}
			// 通过 JSON 往返模拟从数据库读出的 ConfigJSON.
			raw, err := json.Marshal(cfg)
			if err != nil {
				t.Fatal(err)
			}
			var decoded map[string]any
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatal(err)
			}
			got, err := deviceEnvironment(store.Run{Devices: tt.devices, ConfigJSON: decoded})
			if tt.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %v", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

package api

import (
	"encoding/json"
	"net/http"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type gpuHistoryResponse struct {
	Window      string             `json:"window"`
	SampleCount int                `json:"sample_count"`
	GPUs        []gpuHistorySeries `json:"gpus"`
}

func seedSystemSample(t *testing.T, server *Server, at time.Time, gpus []map[string]any) {
	t.Helper()
	payload := map[string]any{"timestamp": at.Format(time.RFC3339Nano), "cpu_percent": 30.0}
	if gpus != nil {
		payload["gpus"] = gpus
	}
	if err := server.database.RecordSystemSample(t.Context(), at, payload); err != nil {
		t.Fatal(err)
	}
}

func gpuHistory(t *testing.T, server *Server, query string) gpuHistoryResponse {
	t.Helper()
	response := do(t, server, http.MethodGet, "/api/system/gpu-history?"+query, nil)
	var parsed gpuHistoryResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &parsed) != nil {
		t.Fatalf("gpu history: %d %s", response.Code, response.Body.String())
	}
	return parsed
}

func TestGPUHistoryRejectsUnknownWindow(t *testing.T) {
	server, _, _ := newTestServer(t, nil)
	response := do(t, server, http.MethodGet, "/api/system/gpu-history?window=2h", nil)
	if response.Code != http.StatusBadRequest {
		t.Fatalf("expected 400, got %d %s", response.Code, response.Body.String())
	}
}

func TestGPUHistoryEmpty(t *testing.T) {
	server, _, _ := newTestServer(t, nil)
	parsed := gpuHistory(t, server, "")
	if parsed.Window != "5m" || parsed.SampleCount != 0 || len(parsed.GPUs) != 0 {
		t.Fatalf("empty history: %+v", parsed)
	}
}

func TestGPUHistoryStatsAndDownsample(t *testing.T) {
	server, _, _ := newTestServer(t, nil)
	now := time.Now().UTC()
	// 600 个样本, 0.4s 间隔 (240s 跨度, 稳在 5m 窗口内); 超过 240 点触发降采样.
	for i := 0; i < 600; i++ {
		at := now.Add(-time.Duration(599-i) * 400 * time.Millisecond)
		util := 90.0
		if i%2 == 1 {
			util = 100.0
		}
		gpus := []map[string]any{
			{"index": 0.0, "utilization": util, "memory_used_mib": 21000.0, "temperature_c": 60.0 + float64(i%5), "power_w": 380.0},
		}
		if i%2 == 0 {
			gpus = append(gpus, map[string]any{"index": 1.0, "utilization": 50.0, "memory_used_mib": 1000.0, "temperature_c": 55.0, "power_w": 200.0})
		}
		seedSystemSample(t, server, at, gpus)
	}
	parsed := gpuHistory(t, server, "window=5m")
	if parsed.SampleCount != 600 || len(parsed.GPUs) != 2 {
		t.Fatalf("history shape: count=%d gpus=%d", parsed.SampleCount, len(parsed.GPUs))
	}
	first, second := parsed.GPUs[0], parsed.GPUs[1]
	if first.Index != 0 || second.Index != 1 {
		t.Fatalf("index order: %+v", parsed.GPUs)
	}
	util := first.Stats["utilization"]
	if util.Min != 90 || util.Max != 100 || util.Avg != 95 {
		t.Fatalf("util stats: %+v", util)
	}
	temp := first.Stats["temperature_c"]
	if temp.Min != 60 || temp.Max != 64 {
		t.Fatalf("temp stats: %+v", temp)
	}
	if len(first.Points) == 0 || len(first.Points) > gpuHistoryMaxPoints {
		t.Fatalf("downsample size: %d", len(first.Points))
	}
	if second.Stats["utilization"].Avg != 50 {
		t.Fatalf("second gpu stats: %+v", second.Stats)
	}
	// 60s 窗口只应包含最近约 150 个样本 (边界随请求时刻轻微漂移).
	short := gpuHistory(t, server, "window=60s")
	if short.SampleCount < 145 || short.SampleCount > 150 {
		t.Fatalf("60s window count: %d", short.SampleCount)
	}
}

func TestHostHistoryStatsAndDownsample(t *testing.T) {
	server, _, _ := newTestServer(t, nil)
	now := time.Now().UTC()
	for i := 0; i < 600; i++ {
		at := now.Add(-time.Duration(599-i) * 400 * time.Millisecond)
		cpu := 30.0
		if i%2 == 1 {
			cpu = 50.0
		}
		payload := map[string]any{
			"timestamp":   at.Format(time.RFC3339Nano),
			"cpu_percent": cpu,
			"memory":      map[string]any{"percent": 48.0},
			"disk_io":     map[string]any{"read_bytes_per_sec": 1000.0, "write_bytes_per_sec": 2000.0},
		}
		if i%3 == 0 {
			payload["network"] = map[string]any{"bytes_sent_per_sec": 500.0, "bytes_recv_per_sec": 900.0}
		}
		if err := server.database.RecordSystemSample(t.Context(), at, payload); err != nil {
			t.Fatal(err)
		}
	}
	response := do(t, server, http.MethodGet, "/api/system/host-history?window=5m", nil)
	var parsed struct {
		SampleCount int                   `json:"sample_count"`
		Fields      map[string]hostSeries `json:"fields"`
	}
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &parsed) != nil {
		t.Fatalf("host history: %d %s", response.Code, response.Body.String())
	}
	if parsed.SampleCount != 600 {
		t.Fatalf("sample count: %d", parsed.SampleCount)
	}
	cpu := parsed.Fields["cpu_percent"]
	if cpu.Stats.Min != 30 || cpu.Stats.Max != 50 || cpu.Stats.Avg != 40 {
		t.Fatalf("cpu stats: %+v", cpu.Stats)
	}
	if len(cpu.Points) == 0 || len(cpu.Points) > gpuHistoryMaxPoints {
		t.Fatalf("downsample size: %d", len(cpu.Points))
	}
	if _, ok := parsed.Fields["disk_percent"]; ok {
		t.Fatalf("absent field should be skipped")
	}
	if net := parsed.Fields["net_sent"]; net.Stats.Avg != 500 {
		t.Fatalf("sparse field stats: %+v", net.Stats)
	}
	if bad := do(t, server, http.MethodGet, "/api/system/host-history?window=2h", nil); bad.Code != http.StatusBadRequest {
		t.Fatalf("invalid window: %d", bad.Code)
	}
}

func TestGPUHistorySkipsSamplesWithoutGPUs(t *testing.T) {
	server, _, _ := newTestServer(t, nil)
	now := time.Now().UTC()
	seedSystemSample(t, server, now.Add(-10*time.Second), nil)
	seedSystemSample(t, server, now.Add(-5*time.Second), []map[string]any{
		{"index": 2.0, "utilization": 10.0, "memory_used_mib": 500.0, "temperature_c": 40.0, "power_w": 30.0},
	})
	parsed := gpuHistory(t, server, "window=60s")
	if parsed.SampleCount != 2 || len(parsed.GPUs) != 1 || parsed.GPUs[0].Index != 2 {
		t.Fatalf("mixed samples: %+v", parsed)
	}
}

func TestGPUHistorySeparatesAcceleratorKindsForSameIndex(t *testing.T) {
	now := time.Now().UTC()
	samples := []store.SystemSample{{
		CreatedAt: now,
		Payload: map[string]any{"gpus": []any{
			map[string]any{"index": float64(0), "accelerator": "cuda", "utilization": float64(20)},
			map[string]any{"index": float64(0), "accelerator": "xpu", "utilization": float64(70)},
		}},
	}}
	got := aggregateGPUHistory(samples, now.Add(-time.Minute), now)
	if len(got) != 2 {
		t.Fatalf("got %d history series, want 2", len(got))
	}
	if got[0].Accelerator != "cuda" || got[1].Accelerator != "xpu" {
		t.Fatalf("accelerator order = %q, %q", got[0].Accelerator, got[1].Accelerator)
	}
	if got[0].Stats["utilization"].Avg != 20 || got[1].Stats["utilization"].Avg != 70 {
		t.Fatalf("history series were merged: %#v", got)
	}
}

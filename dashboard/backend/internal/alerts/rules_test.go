package alerts

import (
	"reflect"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestCandidateRules(t *testing.T) {
	disabled := false
	metric := store.Event{RunID: "run", Type: "validation_epoch_end", Payload: map[string]any{
		"non_finite_metrics": map[string]any{"val/loss": "NaN", "train_loss": "-Inf", "lossless": "+Inf", "Loss": []any{"NaN"}},
	}}
	if _, ok := Candidate(config.Alerts{NonFiniteLoss: &disabled}, metric); ok {
		t.Fatal("explicitly disabled loss rule fired")
	}
	got, ok := Candidate(config.Alerts{}, metric)
	if !ok || !got.Reliable || !reflect.DeepEqual(got.Payload["non_finite_metrics"], map[string]string{"val/loss": "NaN", "train_loss": "-Inf"}) {
		t.Fatalf("bad loss alert: %+v", got)
	}
	log := store.Event{RunID: "run", Type: "log", Payload: map[string]any{"message": "CUDA out of memory. Private path: /example"}}
	if _, ok := Candidate(config.Alerts{}, log); ok {
		t.Fatal("OOM is opt-in")
	}
	got, ok = Candidate(config.Alerts{OOM: true}, log)
	if !ok || !reflect.DeepEqual(got.Payload, map[string]any{"rule": "oom", "message": "Out of memory detected"}) {
		t.Fatalf("bad OOM alert: %+v", got)
	}
}

func TestMonitorDeviceScopeAndStallReset(t *testing.T) {
	m := NewMonitor(config.Alerts{GPUTemperatureC: 80, StallSeconds: 2})
	at := time.Now()
	runs := []store.AlertRun{{ID: "gpu", Step: 3, Devices: []int{2}}, {ID: "cpu", Step: 1}}
	devices := map[string]any{"gpus": []map[string]any{{"index": 1, "temperature_c": 99.0}, {"index": 2, "temperature_c": 80.0}}}
	got := m.evaluate(at, devices, runs)
	if len(got) != 1 || got[0].RunID != "gpu" || got[0].Payload["gpu_index"] != 2 {
		t.Fatalf("GPU scoping: %+v", got)
	}
	runs[0].Step++
	got = m.evaluate(at.Add(2*time.Second), nil, runs)
	if len(got) != 1 || got[0].RunID != "cpu" || got[0].Payload["rule"] != "stall" {
		t.Fatalf("step should reset GPU run's stall timer: %+v", got)
	}
	m.evaluate(at.Add(3*time.Second), nil, nil)
	if got := m.evaluate(at.Add(5*time.Second), nil, runs); len(got) != 0 {
		t.Fatalf("idle runs must not retain stall timers: %+v", got)
	}
}

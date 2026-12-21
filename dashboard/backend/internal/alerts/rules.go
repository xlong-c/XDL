package alerts

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func Candidate(cfg config.Alerts, source store.Event) (store.Event, bool) {
	if source.RunID == "" {
		return store.Event{}, false
	}
	if store.MetricKind(source.Type) != "" && cfg.DetectNonFiniteLoss() {
		if marks, ok := source.Payload["non_finite_metrics"].(map[string]any); ok {
			losses := make(map[string]string)
			for name, raw := range marks {
				if !isLoss(name) {
					continue
				}
				kind, _ := raw.(string)
				switch kind {
				case "NaN", "+Inf", "-Inf":
					losses[name] = kind
				}
			}
			if len(losses) > 0 {
				return alert(source.RunID, source.CreatedAt, "non_finite_loss", "Non-finite loss detected", map[string]any{
					"non_finite_metrics": losses, "global_step": source.Payload["global_step"],
				}), true
			}
		}
	}
	if cfg.OOM && (source.Type == "log" || source.Type == "worker_error" || source.Type == "run_error") {
		message, _ := source.Payload["message"].(string)
		errorType, _ := source.Payload["error_type"].(string)
		line := strings.ToLower(message)
		if strings.Contains(line, "out of memory") || strings.Contains(line, "outofmemoryerror") ||
			strings.Contains(line, "oom-kill") || strings.Contains(line, "oom killer") ||
			strings.Contains(line, "cublas_status_alloc_failed") || errorType == "OutOfMemoryError" {
			// Never duplicate raw logs, environment values, or process identity in alerts.
			return alert(source.RunID, source.CreatedAt, "oom", "Out of memory detected", nil), true
		}
	}
	return store.Event{}, false
}

func isLoss(name string) bool {
	for _, token := range strings.FieldsFunc(strings.ToLower(name), func(r rune) bool {
		return r == '_' || r == '/' || r == '.' || r == '-' || r == ':' || r == ' '
	}) {
		if token == "loss" {
			return true
		}
	}
	return false
}

func alert(runID string, at time.Time, rule, message string, payload map[string]any) store.Event {
	if payload == nil {
		payload = make(map[string]any, 2)
	}
	payload["rule"], payload["message"] = rule, message
	return store.Event{RunID: runID, Type: "alert", CreatedAt: at, Payload: payload, Reliable: true}
}

func Publish(hub *events.Hub, committed []store.Event) {
	for _, event := range committed {
		hub.Publish(events.Event{ID: event.ID, RunID: event.RunID, Type: event.Type, CreatedAt: event.CreatedAt, Payload: event.Payload, Reliable: true})
	}
}

type progress struct {
	step int
	at   time.Time
}

// Monitor evaluates only the scheduler's running runs against existing telemetry.
// A fresh observation starts the stall timer, including after a service restart.
type Monitor struct {
	cfg      config.Alerts
	previous map[string]progress
}

func NewMonitor(cfg config.Alerts) *Monitor {
	return &Monitor{cfg: cfg, previous: make(map[string]progress)}
}

func (m *Monitor) Observe(ctx context.Context, database *store.Store, hub *events.Hub, at time.Time, payload map[string]any) error {
	if m.cfg.GPUTemperatureC == 0 && m.cfg.StallSeconds == 0 {
		return nil
	}
	runs, err := database.RunningAlertRuns(ctx)
	if err != nil {
		return err
	}
	findings := m.evaluate(at, payload, runs)
	committed, err := database.RecordRunningAlerts(ctx, findings)
	if err != nil {
		return err
	}
	Publish(hub, committed)
	return nil
}

func (m *Monitor) evaluate(at time.Time, payload map[string]any, runs []store.AlertRun) []store.Event {
	var findings []store.Event
	next := make(map[string]progress, len(runs))
	hot := make(map[int]float64)
	if m.cfg.GPUTemperatureC > 0 {
		gpus, _ := payload["gpus"].([]map[string]any)
		for _, gpu := range gpus {
			index, validIndex := gpu["index"].(int)
			temp, validTemperature := gpu["temperature_c"].(float64)
			if validIndex && validTemperature && temp >= m.cfg.GPUTemperatureC && !math.IsInf(temp, 0) {
				hot[index] = temp
			}
		}
	}
	for _, run := range runs {
		for _, index := range run.Devices {
			if temp, exists := hot[index]; exists {
				findings = append(findings, alert(run.ID, at, "gpu_temperature", fmt.Sprintf("GPU %d temperature is %.0f °C", index, temp), map[string]any{
					"gpu_index": index, "temperature_c": temp, "threshold_c": m.cfg.GPUTemperatureC,
				}))
			}
		}
		if m.cfg.StallSeconds <= 0 {
			continue
		}
		mark, exists := m.previous[run.ID]
		if !exists || mark.step != run.Step {
			mark = progress{step: run.Step, at: at}
		}
		next[run.ID] = mark
		if at.Sub(mark.at) >= time.Duration(m.cfg.StallSeconds)*time.Second {
			findings = append(findings, alert(run.ID, at, "stall", fmt.Sprintf("No training step advanced in %d seconds", m.cfg.StallSeconds), map[string]any{
				"global_step": run.Step, "threshold_seconds": m.cfg.StallSeconds,
			}))
		}
	}
	m.previous = next
	return findings
}

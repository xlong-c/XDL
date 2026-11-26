package api

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func fixtureRun(t *testing.T, db *store.Store, id string) store.Run {
	t.Helper()
	now := time.Now().UTC()
	run := store.Run{ID: id, TemplateID: "fixture", Status: store.StatusRunning, SubmittedAt: now,
		UpdatedAt: now, ConfigJSON: map[string]any{"name": id}, OutputDir: t.TempDir(), Launcher: "none", Devices: []int{}}
	if err := db.InsertRun(t.Context(), run); err != nil {
		t.Fatal(err)
	}
	return run
}

func putEvent(t *testing.T, db *store.Store, runID, kind string, payload map[string]any) int64 {
	t.Helper()
	id, err := db.RecordEvent(context.Background(), store.Event{RunID: runID, Type: kind, CreatedAt: time.Now().UTC(), Payload: payload, Reliable: kind != "metrics"})
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func putMetrics(t *testing.T, db *store.Store, runID, kind string, step, epoch int, metrics map[string]float64) int64 {
	t.Helper()
	return putEvent(t, db, runID, kind, map[string]any{"global_step": step, "epoch": epoch, "metrics": metrics})
}

func metricSnapshot(t *testing.T, server *Server, runID, query string) store.MetricSnapshot {
	t.Helper()
	response := do(t, server, http.MethodGet, "/api/runs/"+runID+"/metrics?"+query, nil)
	var snapshot store.MetricSnapshot
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &snapshot) != nil {
		t.Fatalf("snapshot: %d %s", response.Code, response.Body.String())
	}
	return snapshot
}

func TestMetricSampleKinds(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "typed")
	other := fixtureRun(t, db, "other")
	putEvent(t, db, run.ID, "run_state", map[string]any{"state": "running", "validation_configured": true})
	first := putMetrics(t, db, run.ID, "metrics", 32, 1, map[string]float64{"train_loss": 1.20})
	second := putMetrics(t, db, run.ID, "train_epoch_end", 32, 1, map[string]float64{"train_loss": 1.45})
	third := putMetrics(t, db, run.ID, "validation_epoch_end", 32, 1, map[string]float64{"val_loss": 1.60, "val_accuracy": .55})
	putMetrics(t, db, other.ID, "metrics", 40, 1, map[string]float64{"train_loss": -1})
	snapshot := metricSnapshot(t, server, run.ID, "view=recent")
	if len(snapshot.Metrics) != 3 || snapshot.EventID != third || snapshot.ValidationConfigured == nil || !*snapshot.ValidationConfigured {
		t.Fatalf("typed snapshot: %+v", snapshot)
	}
	for i, expected := range []struct {
		kind, name string
		value      float64
		id         int64
	}{{store.TrainStep, "train_loss", 1.20, first}, {store.TrainEpoch, "train_loss", 1.45, second}, {store.ValidationEpoch, "val_loss", 1.60, third}} {
		got := snapshot.Metrics[i]
		if got.Kind != expected.kind || got.Metrics[expected.name] != expected.value || got.SourceEventID == nil || *got.SourceEventID != expected.id || got.GlobalStep != 32 || got.Epoch != 1 {
			t.Fatalf("unexpected sample: %+v", got)
		}
	}
	if values := snapshot.Validation["val_accuracy"]; values.Latest.Value == nil || *values.Latest.Value != .55 {
		t.Fatalf("accuracy: %+v", values)
	}
	legacy := do(t, server, http.MethodGet, "/api/runs/typed/metrics", nil)
	var merged struct{ Metrics []map[string]json.RawMessage }
	if legacy.Code != 200 || json.Unmarshal(legacy.Body.Bytes(), &merged) != nil || len(merged.Metrics) != 1 || merged.Metrics[0]["sample_kind"] != nil {
		t.Fatalf("compatibility response: %s", legacy.Body.String())
	}
	putMetrics(t, db, run.ID, "validation_epoch_end", 33, 2, nil)
	empty := metricSnapshot(t, server, run.ID, "view=recent")
	if empty.LastValidation == nil || empty.LastValidation.Epoch != 2 || len(empty.LastValidation.Metrics) != 0 || empty.Validation["val_loss"].Latest.Epoch != 1 {
		t.Fatalf("empty validation: %+v", empty)
	}
}

func seedLongHistory(t *testing.T, db *store.Store, runID string) {
	t.Helper()
	putEvent(t, db, runID, "run_state", map[string]any{"state": "running", "validation_configured": true})
	for step := 1; step <= 20001; step++ {
		loss := float64(step%31)/100 + 1
		if step == 10000 {
			loss = 90
		}
		putMetrics(t, db, runID, "metrics", step, (step-1)/5000+1, map[string]float64{"train_loss": loss})
		switch step {
		case 5000:
			putMetrics(t, db, runID, "validation_epoch_end", step, 1, map[string]float64{"val_loss": .4, "val_accuracy": .87})
		case 10000:
			putMetrics(t, db, runID, "validation_epoch_end", step, 2, map[string]float64{"val_loss": .4, "val_accuracy": .87})
		case 20000:
			putMetrics(t, db, runID, "validation_epoch_end", step, 4, map[string]float64{"val_loss": .8, "val_accuracy": .73})
		}
	}
}

func assertLongHistory(t *testing.T, server *Server, id string) {
	t.Helper()
	recent := metricSnapshot(t, server, id, "view=recent")
	overview := metricSnapshot(t, server, id, "view=overview&series=train_step:train_loss")
	narrow := metricSnapshot(t, server, id, "view=overview&from_step=19999&to_step=20001&series=train_step:train_loss")
	if *recent.FromStep != 18002 || *recent.ToStep != 20001 || len(recent.Metrics) != 2001 {
		t.Fatalf("recent window: %d–%d, %d samples", *recent.FromStep, *recent.ToStep, len(recent.Metrics))
	}
	if len(overview.Trends) != 1 {
		t.Fatalf("unexpected trends: %+v", overview.Trends)
	}
	points := overview.Trends[0].Points
	if len(points) > 800 || len(points) < 2 || points[0].GlobalStep != 1 || points[len(points)-1].GlobalStep != 20001 {
		t.Fatalf("overview: %d points", len(points))
	}
	spike := false
	for _, point := range points {
		spike = spike || point.GlobalStep == 10000 && point.Value != nil && *point.Value == 90
	}
	if !spike {
		t.Fatal("the whole-run trend lost the step 10000 spike")
	}
	for _, snapshot := range []store.MetricSnapshot{recent, overview, narrow} {
		loss, accuracy := snapshot.Validation["val_loss"], snapshot.Validation["val_accuracy"]
		if loss.Best.GlobalStep != 5000 || *loss.Best.Value != .4 || loss.Latest.GlobalStep != 20000 || *loss.Latest.Value != .8 || accuracy.Best.GlobalStep != 5000 || *accuracy.Best.Value != .87 {
			t.Fatalf("validation summary changed with the window: %+v", snapshot.Validation)
		}
	}
	if points := narrow.Trends[0].Points; len(points) != 3 || points[0].GlobalStep != 19999 || points[2].GlobalStep != 20001 {
		t.Fatalf("inclusive range: %+v", points)
	}
	t.Logf("C1 recent [18002, 20001], full [1, 20001], %d train_loss points, step 10000 spike = 90", len(points))
}

func TestRunMetricsHistoryViews(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "long-history")
	seedLongHistory(t, db, run.ID)
	assertLongHistory(t, server, run.ID)
	for _, query := range []string{"view=bad", "view=overview&from_step=-1", "view=overview&from_step=80&to_step=3", "view=overview&series=bad"} {
		if response := do(t, server, http.MethodGet, fmt.Sprintf("/api/runs/%s/metrics?%s", run.ID, query), nil); response.Code != 400 {
			t.Fatalf("expected 400 for %q: %s", query, response.Body.String())
		}
	}
}

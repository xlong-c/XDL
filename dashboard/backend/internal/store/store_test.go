package store

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"
	"time"
)

func TestStorePersistsRunsAndEvents(t *testing.T) {
	path := filepath.Join(t.TempDir(), "dashboard.sqlite")
	ctx := context.Background()
	database, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	run := Run{
		ID: "run-1", TemplateID: "synthetic-classification", Status: StatusQueued,
		SubmittedAt: now, UpdatedAt: now, ConfigJSON: map[string]any{"epochs": 2},
		ConfigPath: "config.yaml", ManifestPath: "manifest.json", ControlPath: "control.json",
		OutputDir: "runs/run-1", Launcher: "none", Devices: []int{},
	}
	if err := database.InsertRun(ctx, run); err != nil {
		t.Fatal(err)
	}
	eventID, err := database.RecordEvent(ctx, Event{
		RunID: "run-1", Type: "run_state", CreatedAt: now,
		Payload: map[string]any{"state": "queued"}, Reliable: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if eventID == 0 {
		t.Fatal("event id must be assigned")
	}
	if err := database.Close(); err != nil {
		t.Fatal(err)
	}

	database, err = Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	loaded, err := database.GetRun(ctx, "run-1")
	if err != nil {
		t.Fatal(err)
	}
	if loaded.TemplateID != run.TemplateID || loaded.Status != StatusQueued {
		t.Fatalf("unexpected run: %+v", loaded)
	}
	events, err := database.ListEvents(ctx, "run-1", 0, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(events) != 1 || events[0].Payload["state"] != "queued" {
		t.Fatalf("unexpected events: %+v", events)
	}
}

func TestStorePersistsWorkflows(t *testing.T) {
	path := filepath.Join(t.TempDir(), "dashboard.sqlite")
	ctx := context.Background()
	database, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	item := Workflow{
		ID: "wf-1", Version: 1, Name: "demo graph", ExecutionProfile: "schema-v1",
		SnapshotJSON: `{"version":1}`, SnapshotHash: "abc123",
		CreatedAt: now, UpdatedAt: now,
	}
	if err := database.InsertWorkflow(ctx, item); err != nil {
		t.Fatal(err)
	}
	if err := database.Close(); err != nil {
		t.Fatal(err)
	}

	database, err = Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	loaded, err := database.GetWorkflow(ctx, "wf-1")
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Name != item.Name || loaded.SnapshotHash != item.SnapshotHash {
		t.Fatalf("unexpected workflow: %+v", loaded)
	}
	if loaded.SnapshotJSON != item.SnapshotJSON {
		t.Fatalf("snapshot json not preserved: %q", loaded.SnapshotJSON)
	}
	listed, err := database.ListWorkflows(ctx, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(listed) != 1 || listed[0].ID != "wf-1" {
		t.Fatalf("unexpected workflow list: %+v", listed)
	}
	if listed[0].SnapshotJSON != "" {
		t.Fatal("workflow list must not return snapshot bodies")
	}
}

func TestStoreRejectsWorkflowWithoutSnapshot(t *testing.T) {
	database, err := Open(filepath.Join(t.TempDir(), "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	if err := database.InsertWorkflow(context.Background(), Workflow{ID: "wf-empty"}); err == nil {
		t.Fatal("workflow without snapshot must be rejected")
	}
}

func TestMigrateLegacyMetricSamples(t *testing.T) {
	directory := t.TempDir()
	path := filepath.Join(directory, "legacy.sqlite")
	checkpoint := filepath.Join(directory, "checkpoints", "epoch_1")
	legacy, err := sql.Open(driverName, path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := legacy.Exec(`CREATE TABLE runs (
		id TEXT PRIMARY KEY, parent_run_id TEXT, template_id TEXT NOT NULL,
		status TEXT NOT NULL, submitted_at TEXT NOT NULL, updated_at TEXT NOT NULL,
		started_at TEXT, finished_at TEXT, config_json TEXT NOT NULL,
		config_path TEXT NOT NULL, manifest_path TEXT NOT NULL, control_path TEXT NOT NULL,
		output_dir TEXT NOT NULL, checkpoint_path TEXT, launcher TEXT NOT NULL,
		devices_json TEXT NOT NULL, process_id INTEGER,
		last_step INTEGER NOT NULL DEFAULT 0, last_epoch INTEGER NOT NULL DEFAULT 0,
		error_message TEXT)`); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	if _, err := legacy.Exec(`INSERT INTO runs (
		id, template_id, status, submitted_at, updated_at, config_json, config_path,
		manifest_path, control_path, output_dir, checkpoint_path, launcher, devices_json
	) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"legacy-run", "synthetic-classification", StatusQueued, now, now, "{}",
		"config.yaml", "manifest.json", "control.json", directory, checkpoint, "none", "[]"); err != nil {
		t.Fatal(err)
	}
	if _, err := legacy.Exec(`CREATE TABLE metric_samples (
		id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, created_at TEXT NOT NULL,
		global_step INTEGER NOT NULL, epoch INTEGER NOT NULL, metrics_json TEXT NOT NULL);
		INSERT INTO metric_samples VALUES (42, 'legacy-run', ?, 32, 1, '{"train_loss":1.45,"val_loss":1.60,"val_accuracy":0.55}')`, now); err != nil {
		t.Fatal(err)
	}
	if _, err := legacy.Exec(`CREATE TABLE artifacts (
		id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, kind TEXT NOT NULL,
		relative_path TEXT NOT NULL, created_at TEXT NOT NULL, metadata_json TEXT NOT NULL,
		UNIQUE(run_id, relative_path));
		INSERT INTO artifacts VALUES (7, 'legacy-run', 'checkpoint', 'checkpoints/epoch_1', ?, '{}')`, now); err != nil {
		t.Fatal(err)
	}
	if err := legacy.Close(); err != nil {
		t.Fatal(err)
	}

	database, err := Open(path)
	if err != nil {
		t.Fatalf("legacy database must migrate: %v", err)
	}
	run, err := database.GetRun(context.Background(), "legacy-run")
	if err != nil {
		t.Fatal(err)
	}
	if run.WorkflowID != "" || run.WorkflowSnapshotHash != "" || run.CompilerVersion != "" || run.CheckpointPath != checkpoint {
		t.Fatalf("unexpected legacy run metadata: %+v", run)
	}
	if err := database.Close(); err != nil {
		t.Fatal(err)
	}
	database, err = Open(path)
	if err != nil {
		t.Fatalf("reopen migrated database: %v", err)
	}
	defer database.Close()
	ctx := context.Background()
	before, err := database.MetricSnapshot(ctx, run.ID, MetricQuery{})
	if err != nil || len(before.Metrics) != 1 {
		t.Fatalf("legacy snapshot: %+v, %v", before, err)
	}
	artifacts, err := database.ListArtifacts(ctx, run.ID)
	if err != nil || len(artifacts) != 1 || artifacts[0].Kind != "checkpoint" || artifacts[0].RelativePath != "checkpoints/epoch_1" {
		t.Fatalf("legacy artifact index: %+v, %v", artifacts, err)
	}
	merged, err := database.ListMetrics(ctx, run.ID, 200)
	if err != nil || len(merged) != 1 || merged[0].Metrics["val_accuracy"] != .55 {
		t.Fatalf("legacy compatibility view: %+v, %v", merged, err)
	}
	row := before.Metrics[0]
	if row.ID != 42 || row.CreatedAt.Format(time.RFC3339Nano) != now || row.Kind != LegacySample || row.SourceEventID != nil || row.Metrics["val_loss"] != 1.60 || before.ValidationConfigured != nil {
		t.Fatalf("legacy metadata changed: %+v", row)
	}
	for _, kind := range []string{"metrics", "train_epoch_end", "validation_epoch_end"} {
		if _, err := database.RecordEvent(ctx, Event{RunID: run.ID, Type: kind, CreatedAt: row.CreatedAt,
			Payload: map[string]any{"global_step": 32, "epoch": 1, "metrics": map[string]float64{"train_loss": 1.20}}}); err != nil {
			t.Fatal(err)
		}
	}
	after, err := database.MetricSnapshot(ctx, run.ID, MetricQuery{})
	if err != nil || len(after.Metrics) != 4 {
		t.Fatalf("same-coordinate samples after migration: %+v, %v", after, err)
	}
}

func TestStoreRecordsWorkflowRunAssociation(t *testing.T) {
	database, err := Open(filepath.Join(t.TempDir(), "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	ctx := context.Background()
	now := time.Now().UTC()
	run := Run{
		ID: "run-wf", TemplateID: "", Status: StatusQueued,
		SubmittedAt: now, UpdatedAt: now, ConfigJSON: map[string]any{"workflow_id": "wf-1"},
		ConfigPath: "config.yaml", ManifestPath: "manifest.json", ControlPath: "control.json",
		OutputDir: "runs/run-wf", Launcher: "none", Devices: []int{},
		WorkflowID: "wf-1", WorkflowSnapshotHash: "hash-1",
	}
	if err := database.InsertRun(ctx, run); err != nil {
		t.Fatal(err)
	}
	loaded, err := database.GetRun(ctx, "run-wf")
	if err != nil {
		t.Fatal(err)
	}
	if loaded.WorkflowID != "wf-1" || loaded.WorkflowSnapshotHash != "hash-1" {
		t.Fatalf("workflow association lost: %+v", loaded)
	}
	if err := database.SetCompilerVersion(ctx, "run-wf", "workflow-compiler/1"); err != nil {
		t.Fatal(err)
	}
	loaded, err = database.GetRun(ctx, "run-wf")
	if err != nil {
		t.Fatal(err)
	}
	if loaded.CompilerVersion != "workflow-compiler/1" {
		t.Fatalf("compiler version not stored: %+v", loaded)
	}
}

func TestSystemSamplesListAndPrune(t *testing.T) {
	database, err := Open(filepath.Join(t.TempDir(), "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = database.Close() })
	ctx := context.Background()
	now := time.Now().UTC()
	for _, at := range []time.Time{now.Add(-8 * 24 * time.Hour), now.Add(-time.Hour), now} {
		if err := database.RecordSystemSample(ctx, at, map[string]any{"cpu_percent": 10.0}); err != nil {
			t.Fatal(err)
		}
	}
	samples, err := database.ListSystemSamples(ctx, now.Add(-2*time.Hour), 100)
	if err != nil || len(samples) != 2 {
		t.Fatalf("list samples: %d %v", len(samples), err)
	}
	if !samples[0].CreatedAt.Before(samples[1].CreatedAt) {
		t.Fatalf("samples not ascending: %+v", samples)
	}
	removed, err := database.PruneSystemSamples(ctx, now.Add(-2*time.Hour))
	if err != nil || removed != 1 {
		t.Fatalf("prune: %d %v", removed, err)
	}
	samples, err = database.ListSystemSamples(ctx, now.Add(-9*24*time.Hour), 100)
	if err != nil || len(samples) != 2 {
		t.Fatalf("after prune: %d %v", len(samples), err)
	}
}

func BenchmarkRecordEventSingle(b *testing.B) {
	database, err := Open(filepath.Join(b.TempDir(), "bench.sqlite"))
	if err != nil {
		b.Fatal(err)
	}
	defer database.Close()
	ctx := context.Background()
	now := time.Now().UTC()
	run := Run{ID: "bench", TemplateID: "fixture", Status: StatusRunning, SubmittedAt: now, UpdatedAt: now, ConfigJSON: map[string]any{}, OutputDir: b.TempDir(), Launcher: "none", Devices: []int{}}
	if err := database.InsertRun(ctx, run); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := database.RecordEvent(ctx, Event{RunID: "bench", Type: "metrics", CreatedAt: now, Payload: map[string]any{"global_step": i, "epoch": 1, "metrics": map[string]float64{"train_loss": 0.5}}}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkRecordEventsBatch(b *testing.B) {
	database, err := Open(filepath.Join(b.TempDir(), "bench.sqlite"))
	if err != nil {
		b.Fatal(err)
	}
	defer database.Close()
	ctx := context.Background()
	now := time.Now().UTC()
	run := Run{ID: "bench", TemplateID: "fixture", Status: StatusRunning, SubmittedAt: now, UpdatedAt: now, ConfigJSON: map[string]any{}, OutputDir: b.TempDir(), Launcher: "none", Devices: []int{}}
	if err := database.InsertRun(ctx, run); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i += 64 {
		batch := make([]Event, 0, 64)
		for k := 0; k < 64 && i+k < b.N; k++ {
			batch = append(batch, Event{RunID: "bench", Type: "metrics", CreatedAt: now, Payload: map[string]any{"global_step": i + k, "epoch": 1, "metrics": map[string]float64{"train_loss": 0.5}}})
		}
		if _, err := database.RecordEventsBatch(ctx, batch, map[string]ProgressUpdate{"bench": {Step: i + 63, Epoch: 1}}); err != nil {
			b.Fatal(err)
		}
	}
}

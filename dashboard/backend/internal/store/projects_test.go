package store

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"
	"time"
)

// P01: 旧库迁移两次仍只有一个默认项目, 原 run/workflow 的关键字段逐项一致.
func TestMigrateLegacyRunsIntoDefaultProjectOnce(t *testing.T) {
	directory := t.TempDir()
	path := filepath.Join(directory, "legacy.sqlite")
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
		error_message TEXT, workflow_id TEXT, workflow_snapshot_hash TEXT)`); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	for _, run := range []struct {
		id, status, hash string
	}{
		{"run-complete", StatusSucceeded, "hash-complete"},
		{"run-queued", StatusQueued, "hash-queued"},
	} {
		if _, err := legacy.Exec(`INSERT INTO runs (
			id, template_id, status, submitted_at, updated_at, config_json, config_path,
			manifest_path, control_path, output_dir, checkpoint_path, launcher, devices_json,
			workflow_id, workflow_snapshot_hash
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			run.id, "", run.status, now, now, "{}", "config.yaml", "manifest.json",
			"control.json", filepath.Join(directory, run.id), "checkpoints/epoch_1", "none", "[]",
			"wf-legacy", run.hash); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := legacy.Exec(`CREATE TABLE workflows (
		id TEXT PRIMARY KEY, version INTEGER NOT NULL, name TEXT NOT NULL,
		execution_profile TEXT NOT NULL, snapshot_json TEXT NOT NULL,
		snapshot_hash TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
		INSERT INTO workflows VALUES ('wf-legacy', 1, 'legacy', 'schema-v1', '{"version":1}', 'hash-workflow', ?, ?)`, now, now); err != nil {
		t.Fatal(err)
	}
	if err := legacy.Close(); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	for attempt := 0; attempt < 2; attempt++ {
		database, err := Open(path)
		if err != nil {
			t.Fatalf("open attempt %d: %v", attempt, err)
		}
		project, err := database.EnsureDefaultProject(ctx, Project{
			ID: DefaultProjectID, Name: "Default", ProjectRoot: directory, OutputRoot: filepath.Join(directory, "out"),
		})
		if err != nil {
			t.Fatalf("ensure default project attempt %d: %v", attempt, err)
		}
		if project.ID != DefaultProjectID {
			t.Fatalf("unexpected default project: %+v", project)
		}
		projects, err := database.ListProjects(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if len(projects) != 1 {
			t.Fatalf("default project must be created exactly once, got %+v", projects)
		}
		if attempt == 1 {
			run, err := database.GetRun(ctx, "run-complete")
			if err != nil {
				t.Fatal(err)
			}
			if run.Status != StatusSucceeded || run.WorkflowID != "wf-legacy" ||
				run.WorkflowSnapshotHash != "hash-complete" || run.ProjectID != DefaultProjectID ||
				run.OutputDir != filepath.Join(directory, "run-complete") {
				t.Fatalf("legacy run changed during migration: %+v", run)
			}
			workflow, err := database.GetWorkflow(ctx, "wf-legacy")
			if err != nil {
				t.Fatal(err)
			}
			if workflow.SnapshotHash != "hash-workflow" || workflow.ProjectID != DefaultProjectID {
				t.Fatalf("legacy workflow changed during migration: %+v", workflow)
			}
			runs, err := database.ListRunsByProject(ctx, DefaultProjectID, "", 10)
			if err != nil {
				t.Fatal(err)
			}
			if len(runs) != 2 {
				t.Fatalf("legacy runs must belong to default project: %+v", runs)
			}
		}
		if err := database.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestExperimentRevisionConflictLeavesStoredRevision(t *testing.T) {
	database, err := Open(filepath.Join(t.TempDir(), "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	ctx := context.Background()
	now := time.Now().UTC()
	experiment := Experiment{
		ID: "exp-1", ProjectID: "proj-1", Name: "Baseline", Purpose: "purpose",
		Notes: "notes", Revision: 1, CreatedAt: now, UpdatedAt: now,
	}
	if err := database.InsertExperiment(ctx, experiment); err != nil {
		t.Fatal(err)
	}
	saved, err := database.UpdateExperiment(ctx, Experiment{
		ID: "exp-1", ProjectID: "proj-1", Name: "Baseline", Purpose: "first edit",
		Notes: "notes", Revision: 2, UpdatedAt: now.Add(time.Second),
	}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if saved.Revision != 2 || saved.Purpose != "first edit" {
		t.Fatalf("unexpected saved experiment: %+v", saved)
	}
	current, err := database.UpdateExperiment(ctx, Experiment{
		ID: "exp-1", ProjectID: "proj-1", Name: "Baseline", Purpose: "stale edit",
		Notes: "stale", Revision: 2, UpdatedAt: now.Add(2 * time.Second),
	}, 1)
	if err != ErrRevisionConflict {
		t.Fatalf("expected revision conflict, got %v", err)
	}
	if current.Revision != 2 || current.Purpose != "first edit" {
		t.Fatalf("conflict must not overwrite revision 2: %+v", current)
	}
}

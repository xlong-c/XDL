package queue

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

func insertScopedWorkflow(t *testing.T, database *store.Store, fixture, projectID, experimentID string) store.Workflow {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "templates", "workflows", fixture))
	if err != nil {
		t.Fatal(err)
	}
	catalog, err := workflow.LoadCatalog(filepath.Join("..", "..", "..", "..", "xdl", "workflow", "node_catalog.json"))
	if err != nil {
		t.Fatal(err)
	}
	snapshot, issues := workflow.Prepare(raw, catalog)
	if workflow.HasErrors(issues) {
		t.Fatalf("fixture rejected: %s", workflow.ErrorMessages(issues))
	}
	for index := range snapshot.Nodes {
		if snapshot.Nodes[index].ID == "trainer" {
			snapshot.Nodes[index].Fields["max_epochs"] = map[string]any{"source": "literal", "value": 4}
		}
	}
	snapshot.ID = "wf-scoped"
	canonical, err := snapshot.CanonicalJSON()
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	item := store.Workflow{
		ID: snapshot.ID, ProjectID: projectID, ExperimentID: experimentID,
		Version: snapshot.Version, Name: snapshot.Name,
		ExecutionProfile: snapshot.ExecutionProfile,
		SnapshotJSON:     string(canonical), SnapshotHash: workflow.HashBytes(canonical),
		CreatedAt: now, UpdatedAt: now,
	}
	if err := database.InsertWorkflow(context.Background(), item); err != nil {
		t.Fatal(err)
	}
	return item
}

// R02 / M2.3: 运行目录落在项目产物根的 experiment 子目录, 元数据从 v2 trainer 字段读取.
func TestSubmitWorkflowUsesProjectOutputAndV2Epochs(t *testing.T) {
	manager, database, _ := newTestManager(t)
	now := time.Now().UTC()
	project := store.Project{
		ID: "proj-A", Name: "A", ProjectRoot: t.TempDir(), OutputRoot: filepath.Join(t.TempDir(), "out"),
		CreatedAt: now, UpdatedAt: now,
	}
	if err := database.InsertProject(context.Background(), project); err != nil {
		t.Fatal(err)
	}
	experiment := store.Experiment{
		ID: "exp-A", ProjectID: project.ID, Name: "Baseline", Revision: 1,
		CreatedAt: now, UpdatedAt: now,
	}
	if err := database.InsertExperiment(context.Background(), experiment); err != nil {
		t.Fatal(err)
	}
	item := insertScopedWorkflow(t, database, "atomic-nodes-cpu-demo.json", project.ID, experiment.ID)

	run, err := manager.SubmitWorkflow(context.Background(), item.ID, WorkflowSubmitRequest{})
	if err != nil {
		t.Fatal(err)
	}
	wantDir := filepath.Join(project.OutputRoot, experiment.ID, run.ID)
	if run.OutputDir != wantDir {
		t.Fatalf("output dir = %q, want %q", run.OutputDir, wantDir)
	}
	if run.ProjectID != project.ID || run.ExperimentID != experiment.ID {
		t.Fatalf("run scope: %+v", run)
	}
	config, err := os.ReadFile(filepath.Join(run.OutputDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var manifest map[string]any
	if err := json.Unmarshal(config, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest["project_root"] != project.ProjectRoot || manifest["output_root"] != project.OutputRoot {
		t.Fatalf("manifest scope: %+v", manifest)
	}
	if run.ConfigJSON["max_epochs"] != 4 {
		t.Fatalf("v2 trainer max_epochs not read: %+v", run.ConfigJSON)
	}
	if run.ConfigJSON["project_id"] != project.ID || run.ConfigJSON["experiment_id"] != experiment.ID {
		t.Fatalf("run config scope: %+v", run.ConfigJSON)
	}

	if _, err := manager.SubmitWorkflow(context.Background(), item.ID, WorkflowSubmitRequest{ExpectedProject: "proj-B"}); err == nil {
		t.Fatal("cross-project submission must be rejected")
	}
}

func TestSubmitScriptCarriesProjectRootAndScriptArgs(t *testing.T) {
	manager, database, _ := newTestManager(t)
	now := time.Now().UTC()
	project := store.Project{
		ID: "proj-script", Name: "Script", ProjectRoot: t.TempDir(), OutputRoot: filepath.Join(t.TempDir(), "out"),
		CreatedAt: now, UpdatedAt: now,
	}
	if err := database.InsertProject(context.Background(), project); err != nil {
		t.Fatal(err)
	}
	experiment := store.Experiment{
		ID: "exp-script", ProjectID: project.ID, Name: "Baseline", Revision: 1,
		CreatedAt: now, UpdatedAt: now,
	}
	if err := database.InsertExperiment(context.Background(), experiment); err != nil {
		t.Fatal(err)
	}
	args := []string{"--epochs", "5", "--tag", "demo"}
	run, err := manager.SubmitScript(context.Background(), ScriptRequest{
		ProjectID: project.ID, ExperimentID: experiment.ID,
		Path: "scripts/train.py", Source: "print('hi')\n", Digest: "digest",
		Epochs: 3, ScriptArgs: args,
	})
	if err != nil {
		t.Fatal(err)
	}
	rawArgs, ok := run.ConfigJSON["script_args"].([]string)
	if !ok || len(rawArgs) != len(args) {
		t.Fatalf("config script_args = %#v", run.ConfigJSON["script_args"])
	}
	for index, arg := range args {
		if rawArgs[index] != arg {
			t.Fatalf("script_args[%d] = %q, want %q", index, rawArgs[index], arg)
		}
	}
	if run.ConfigJSON["project_root"] != project.ProjectRoot {
		t.Fatalf("config project_root = %#v", run.ConfigJSON["project_root"])
	}
	manifestBytes, err := os.ReadFile(filepath.Join(run.OutputDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var manifest struct {
		ProjectRoot string         `json:"project_root"`
		Script      map[string]any `json:"script"`
	}
	if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.ProjectRoot != project.ProjectRoot {
		t.Fatalf("manifest project_root = %q", manifest.ProjectRoot)
	}
	manifestArgs, ok := manifest.Script["script_args"].([]any)
	if !ok || len(manifestArgs) != len(args) {
		t.Fatalf("manifest script_args = %#v", manifest.Script["script_args"])
	}
	if _, err := manager.SubmitScript(context.Background(), ScriptRequest{
		ProjectID: project.ID, ExperimentID: experiment.ID,
		Path: "scripts/train.py", Source: "print('hi')\n", Digest: "digest",
		ScriptArgs: []string{"bad\x00arg"},
	}); err == nil {
		t.Fatal("expected NUL script argument to be rejected")
	}
}

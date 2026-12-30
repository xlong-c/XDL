package api

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestProjectRescanIsIdempotentAndReadOnly(t *testing.T) {
	server, database, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	projectRoot := filepath.Join(root, "code", "A")
	outputRoot := filepath.Join(root, "out", "A")
	project := createProject(t, server, "A", projectRoot, outputRoot)
	projectID := project["id"].(string)
	experiment := createExperiment(t, server, projectID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	experimentID := experiment["id"].(string)

	runDir := filepath.Join(outputRoot, experimentID, "run-recovered")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	checkpoint := filepath.Join(runDir, "checkpoints", "epoch_1", "checkpoint.pt")
	writeFile(t, checkpoint, "weights")
	summary := map[string]any{
		"version": 1, "run_id": "run-recovered", "status": "succeeded",
		"global_step": 4, "epoch": 1, "checkpoint_path": checkpoint,
		"workflow_snapshot_hash": experiment["workflow_snapshot_hash"],
		"project_id":             projectID, "experiment_id": experimentID,
		"finished_at": "2026-12-13T06:00:00Z",
	}
	raw, _ := json.Marshal(summary)
	writeFile(t, filepath.Join(runDir, "summary.json"), string(raw))

	first := do(t, server, http.MethodPost, "/api/projects/"+projectID+"/rescan", []byte(`{}`))
	if first.Code != http.StatusOK {
		t.Fatalf("rescan: %d %s", first.Code, first.Body.String())
	}
	body := decodeBody(t, first)
	if body["indexed"] != float64(1) || body["skipped"] != float64(0) {
		t.Fatalf("first rescan: %+v", body)
	}
	stored, err := database.GetRun(t.Context(), "run-recovered")
	if err != nil || stored.Status != "succeeded" || stored.LastStep != 4 || stored.ProjectID != projectID || stored.ExperimentID != experimentID {
		t.Fatalf("stored recovered run: %+v, %v", stored, err)
	}
	if stored.CheckpointPath != checkpoint {
		t.Fatalf("checkpoint path = %q", stored.CheckpointPath)
	}
	second := do(t, server, http.MethodPost, "/api/projects/"+projectID+"/rescan", []byte(`{}`))
	if second.Code != http.StatusOK {
		t.Fatalf("second rescan: %d %s", second.Code, second.Body.String())
	}
	rescanned := decodeBody(t, second)
	if rescanned["indexed"] != float64(0) || rescanned["skipped"] != float64(1) {
		t.Fatalf("rescan must be idempotent: %+v", rescanned)
	}
	if runs, err := database.ListRunsByProject(t.Context(), projectID, experimentID, 10); err != nil || len(runs) != 1 {
		t.Fatalf("rescan created duplicate runs: %+v", runs)
	}
}

func TestProjectRescanPrefersXDLSummaryAndKeepsLegacySummary(t *testing.T) {
	server, database, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	projectRoot := filepath.Join(root, "code", "A")
	outputRoot := filepath.Join(root, "out", "A")
	project := createProject(t, server, "A", projectRoot, outputRoot)
	projectID := project["id"].(string)
	experiment := createExperiment(t, server, projectID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	experimentID := experiment["id"].(string)
	summary := func(runID string, step int) string {
		raw, _ := json.Marshal(map[string]any{
			"version": 1, "run_id": runID, "status": "succeeded",
			"global_step": step, "epoch": 1, "checkpoint_path": "",
			"workflow_snapshot_hash": experiment["workflow_snapshot_hash"],
			"project_id":             projectID, "experiment_id": experimentID,
			"finished_at": "2026-12-13T06:00:00Z",
		})
		return string(raw)
	}
	newDir := filepath.Join(outputRoot, experimentID, "run-new")
	if err := os.MkdirAll(newDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(newDir, "summary.json"), summary("run-new", 1))
	writeFile(t, filepath.Join(newDir, "xdl_summary.json"), summary("run-new", 9))
	legacyDir := filepath.Join(outputRoot, experimentID, "run-legacy")
	if err := os.MkdirAll(legacyDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(legacyDir, "summary.json"), summary("run-legacy", 2))

	response := do(t, server, http.MethodPost, "/api/projects/"+projectID+"/rescan", []byte(`{}`))
	if response.Code != http.StatusOK {
		t.Fatalf("rescan: %d %s", response.Code, response.Body.String())
	}
	body := decodeBody(t, response)
	if body["indexed"] != float64(2) || body["skipped"] != float64(0) {
		t.Fatalf("rescan: %+v", body)
	}
	newRun, err := database.GetRun(t.Context(), "run-new")
	if err != nil || newRun.LastStep != 9 {
		t.Fatalf("preferred summary: %+v %v", newRun, err)
	}
	legacyRun, err := database.GetRun(t.Context(), "run-legacy")
	if err != nil || legacyRun.LastStep != 2 {
		t.Fatalf("legacy summary: %+v %v", legacyRun, err)
	}
}

func TestRunSearchScopesByProjectUnlessExplicit(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	a := createProject(t, server, "A", filepath.Join(root, "code", "A"), filepath.Join(root, "out", "A"))
	b := createProject(t, server, "B", filepath.Join(root, "code", "B"), filepath.Join(root, "out", "B"))
	aID, bID := a["id"].(string), b["id"].(string)
	aExp := createExperiment(t, server, aID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	bExp := createExperiment(t, server, bID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	queuedA := do(t, server, http.MethodPost, "/api/experiments/"+aExp["id"].(string)+"/runs?project_id="+aID, []byte(`{}`))
	queuedB := do(t, server, http.MethodPost, "/api/experiments/"+bExp["id"].(string)+"/runs?project_id="+bID, []byte(`{}`))
	if queuedA.Code != http.StatusAccepted || queuedB.Code != http.StatusAccepted {
		t.Fatalf("queue: A=%s B=%s", queuedA.Body.String(), queuedB.Body.String())
	}
	aRun := decodeBody(t, queuedA)["id"].(string)

	defaultScope := do(t, server, http.MethodGet, "/api/projects/"+aID+"/runs", nil)
	if defaultScope.Code != http.StatusOK {
		t.Fatalf("project runs: %d %s", defaultScope.Code, defaultScope.Body.String())
	}
	if strings.Contains(defaultScope.Body.String(), bID) || !strings.Contains(defaultScope.Body.String(), aRun) {
		t.Fatalf("default search must stay inside A: %s", defaultScope.Body.String())
	}
	if runs := decodeBody(t, defaultScope)["runs"].([]any); len(runs) != 1 {
		t.Fatalf("default search must return only A: %+v", runs)
	}
	cross := do(t, server, http.MethodGet, "/api/runs/search?project_ids="+aID+","+bID, nil)
	if cross.Code != http.StatusOK {
		t.Fatalf("cross search: %d %s", cross.Code, cross.Body.String())
	}
	if !strings.Contains(cross.Body.String(), aID) || !strings.Contains(cross.Body.String(), bID) {
		t.Fatalf("explicit cross search must include both projects: %s", cross.Body.String())
	}
	if runs := decodeBody(t, cross)["runs"].([]any); len(runs) != 2 {
		t.Fatalf("explicit cross search must return both runs: %+v", runs)
	}
}

func TestRerunUsesFrozenSnapshot(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	project := createProject(t, server, "A", filepath.Join(root, "code", "A"), filepath.Join(root, "out", "A"))
	projectID := project["id"].(string)
	experiment := createExperiment(t, server, projectID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	experimentID := experiment["id"].(string)
	queued := do(t, server, http.MethodPost, "/api/experiments/"+experimentID+"/runs?project_id="+projectID, []byte(`{}`))
	if queued.Code != http.StatusAccepted {
		t.Fatalf("queue: %d %s", queued.Code, queued.Body.String())
	}
	original := decodeBody(t, queued)
	rerun := do(t, server, http.MethodPost, "/api/runs/"+original["id"].(string)+"/actions/rerun?project_id="+projectID, []byte(`{}`))
	if rerun.Code != http.StatusAccepted {
		t.Fatalf("rerun: %d %s", rerun.Code, rerun.Body.String())
	}
	copied := decodeBody(t, rerun)
	if copied["id"] == original["id"] || copied["workflow_id"] != original["workflow_id"] ||
		copied["workflow_snapshot_hash"] != original["workflow_snapshot_hash"] || copied["parent_run_id"] != original["id"] ||
		copied["config"].(map[string]any)["rerun_from_run_id"] != original["id"] || copied["config"].(map[string]any)["resume_from"] != nil {
		t.Fatalf("rerun did not reuse the frozen snapshot: original=%+v rerun=%+v", original, copied)
	}
}

func TestFailedRunDetailReadsPersistedFailureDigest(t *testing.T) {
	server, database, _ := newTestServer(t, nil)
	run := fixtureRun(t, database, "failed-digest")
	id := run.ID
	path := "/api/runs/" + id + "?project_id=" + run.ProjectID
	if err := database.UpdateRunStatus(t.Context(), id, store.StatusFailed, "legacy error"); err != nil {
		t.Fatal(err)
	}
	if legacy := decodeBody(t, do(t, server, http.MethodGet, path, nil)); legacy["failure_digest"] != nil || legacy["error_message"] != "legacy error" {
		t.Fatalf("legacy failed run: %+v", legacy)
	}
	if _, err := database.RecordEvent(t.Context(), store.Event{
		RunID: id, Type: "run_state", Reliable: true,
		Payload: map[string]any{"state": "failed", "failure_digest": map[string]any{
			"exception_type": "RuntimeError", "stderr_tail": "Traceback\nRuntimeError: synthetic",
			"last_batch": map[string]int{"global_step": 9, "epoch": 1},
		}},
	}); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodGet, path, nil)
	if response.Code != http.StatusOK {
		t.Fatalf("detail: %d %s", response.Code, response.Body.String())
	}
	digest, ok := decodeBody(t, response)["failure_digest"].(map[string]any)
	if !ok || digest["exception_type"] != "RuntimeError" || digest["last_batch"].(map[string]any)["global_step"] != float64(9) {
		t.Fatalf("missing or invalid digest: %s", response.Body.String())
	}
	list := do(t, server, http.MethodGet, "/api/runs?project_id="+run.ProjectID, nil)
	if list.Code != http.StatusOK || strings.Contains(list.Body.String(), "failure_digest") {
		t.Fatalf("list must not include traceback: %d %s", list.Code, list.Body.String())
	}
}

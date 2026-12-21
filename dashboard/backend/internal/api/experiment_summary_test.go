package api

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestExperimentSummary(t *testing.T) {
	server, db, cfg := newTestServer(t, nil)
	root := filepath.Dir(cfg.ProjectRoot)
	project := createProject(t, server, "summary project", filepath.Join(root, "summary-code"), filepath.Join(root, "summary-output"))
	pid := project["id"].(string)
	experiment := createExperiment(t, server, pid, "summary experiment", "", nil)
	eid := experiment["id"].(string)
	endpoint := "/api/experiments/" + eid + "/summary?project_id=" + pid
	fetch := func() []summaryRun {
		t.Helper()
		response := do(t, server, http.MethodGet, endpoint, nil)
		var summary struct {
			Runs []summaryRun `json:"runs"`
		}
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &summary) != nil {
			t.Fatalf("summary: %d %s", response.Code, response.Body.String())
		}
		if summary.Runs == nil {
			t.Fatal("expected non-null runs")
		}
		return summary.Runs
	}
	if runs := fetch(); len(runs) != 0 {
		t.Fatalf("nonempty summary: %+v", runs)
	}
	if response := do(t, server, http.MethodGet, "/api/experiments/"+eid+"/summary?project_id=default", nil); response.Code != http.StatusNotFound {
		t.Fatalf("cross-scope status %d", response.Code)
	}
	now := time.Now().UTC().Truncate(time.Second)
	for i, raw := range []string{`{"experiment_revision":1,"resolved_parameters":{"lr":0.1,"remove":null,"unchanged":{"x":1,"y":2}}}`, `{"experiment_revision":2,"resolved_parameters":{"lr":0.01,"add":null,"unchanged":{"y":2,"x":1}}}`, "", `{"resolved_parameters":{}}`} {
		id := []string{"r1", "r2", "r3", "r4"}[i]
		dir := filepath.Join(project["output_root"].(string), id)
		if err := os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, "manifest.json")
		if raw != "" {
			if err := os.WriteFile(path, []byte(raw), 0600); err != nil {
				t.Fatal(err)
			}
		}
		run := store.Run{ID: id, ProjectID: pid, ExperimentID: eid, Status: store.StatusRunning, SubmittedAt: now.Add(time.Duration(i) * time.Second), UpdatedAt: now, OutputDir: dir, ManifestPath: path, Launcher: "none", Devices: []int{}}
		if err := db.InsertRun(t.Context(), run); err != nil {
			t.Fatal(err)
		}
	}
	putMetrics(t, db, "r2", "metrics", 1, 1, map[string]float64{"train_loss": 2, "val_accuracy": 0.5})
	putMetrics(t, db, "r2", "metrics", 2, 1, map[string]float64{"train_loss": 1, "val_accuracy": 0.8})
	putMetrics(t, db, "r2", "metrics", 3, 1, map[string]float64{"train_loss": 1.5, "val_accuracy": 0.6})
	runs := fetch()
	if len(runs) != 4 || runs[1].RunID != "r2" || runs[1].PreviousRunID != "r1" || runs[1].Revision == nil || *runs[1].Revision != 2 {
		t.Fatalf("run history: %+v", runs)
	}
	if got := runs[1].Metrics["train_loss"]; got.Best != 1 || got.Latest != 1.5 || got.Direction != "min" {
		t.Fatalf("loss: %+v", got)
	}
	if got := runs[1].Metrics["val_accuracy"]; got.Best != 0.8 || got.Latest != 0.6 || got.Direction != "max" {
		t.Fatalf("accuracy: %+v", got)
	}
	changes := runs[1].ParameterDiff
	if len(changes) != 3 || changes[0].Key != "add" || string(changes[0].Current) != "null" || changes[1].Key != "lr" || string(changes[1].Previous) != "0.1" || string(changes[1].Current) != "0.01" || changes[2].Key != "remove" || changes[2].Current != nil {
		t.Fatalf("parameter changes: %+v", changes)
	}
	if runs[2].ParametersAvailable || runs[2].ParameterDiff != nil || !runs[3].ParametersAvailable || runs[3].ParameterDiff != nil {
		t.Fatalf("missing manifests reported as changes: %+v", runs)
	}
}

func TestDiffParametersEmptyAndMissing(t *testing.T) {
	if diffParameters(nil, map[string]json.RawMessage{}) != nil {
		t.Fatal("missing manifest diff")
	}
	if diff := diffParameters(map[string]json.RawMessage{}, map[string]json.RawMessage{}); diff == nil || len(diff) != 0 {
		t.Fatalf("empty parameter diff: %+v", diff)
	}
}

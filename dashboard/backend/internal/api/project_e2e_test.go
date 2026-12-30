package api

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/runner"
	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/system"
	"github.com/xlong-c/xdl-dashboard/internal/templates"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

// TestProjectE2E 是计划第 6 节的真实 CPU 项目生命周期验收.
func TestProjectE2E(t *testing.T) {
	python := os.Getenv("XDL_DASHBOARD_E2E_PYTHON")
	if python == "" {
		t.Skip("set XDL_DASHBOARD_E2E_PYTHON to an interpreter with XDL and PyTorch")
	}
	python, err := workflow.ResolvePythonExecutable(python)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("OMP_NUM_THREADS", "1")
	t.Setenv("MKL_NUM_THREADS", "1")
	root, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	cfg := config.Default()
	cfg.ProjectRoot = root
	cfg.DataRoot = t.TempDir()
	cfg.OutputRoot = t.TempDir()
	cfg.PythonExecutable = python
	cfg.MetricsInterval = time.Second
	cfg.TemplateCatalog = filepath.Join(root, "dashboard/templates/catalog.json")
	cfg.WorkflowCatalog = filepath.Join(root, "xdl/workflow/node_catalog.json")
	catalog, err := templates.Open(filepath.Join(root, "dashboard/templates/catalog.json"), root, cfg.DataRoot)
	if err != nil {
		t.Fatal(err)
	}
	nodes, err := workflow.LoadCatalog(filepath.Join(root, "xdl/workflow/node_catalog.json"))
	if err != nil {
		t.Fatal(err)
	}
	database, err := store.Open(filepath.Join(t.TempDir(), "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = database.Close() })
	hub := events.NewHub(64)
	jobRunner := runner.New(cfg, database, hub)
	manager := queue.New(cfg, database, catalog, nodes, jobRunner, hub, system.NewNVIDIAProvider(""))
	checker := workflow.NewCompilerChecker(workflow.CompilerConfig{
		PythonExecutable: python, ProjectRoot: root, DataRoot: cfg.DataRoot,
		CatalogPath: filepath.Join(root, "xdl/workflow/node_catalog.json"), Timeout: 90 * time.Second,
	})
	server, err := NewServer(cfg, database, manager, catalog, nodes, checker, hub)
	if err != nil {
		t.Fatal(err)
	}

	workspace := t.TempDir()
	code := filepath.Join(workspace, "code", "A")
	if err := os.MkdirAll(code, 0o755); err != nil {
		t.Fatal(err)
	}
	created := do(t, server, http.MethodPost, "/api/projects", jsonBody(t, map[string]any{
		"name": "A", "project_root": code, "output_root": filepath.Join(workspace, "out", "A"),
	}))
	if created.Code != http.StatusCreated {
		t.Fatalf("create project: %d %s", created.Code, created.Body.String())
	}
	projectID := decodeBody(t, created)["id"].(string)
	experiment := do(t, server, http.MethodPost, "/api/projects/"+projectID+"/experiments", jsonBody(t, map[string]any{
		"name": "Baseline", "workflow": json.RawMessage(fixtureSnapshot(t, "synthetic-cpu-demo.json")),
	}))
	if experiment.Code != http.StatusCreated {
		t.Fatalf("create experiment: %d %s", experiment.Code, experiment.Body.String())
	}
	experimentID := decodeBody(t, experiment)["id"].(string)
	queued := do(t, server, http.MethodPost, "/api/experiments/"+experimentID+"/runs?project_id="+projectID, []byte(`{}`))
	if queued.Code != http.StatusAccepted {
		t.Fatalf("queue: %d %s", queued.Code, queued.Body.String())
	}
	runID := decodeBody(t, queued)["id"].(string)

	deadline := time.Now().Add(90 * time.Second)
	for {
		response := do(t, server, http.MethodGet, "/api/runs/"+runID+"?project_id="+projectID, nil)
		if response.Code != http.StatusOK {
			t.Fatalf("read run: %d %s", response.Code, response.Body.String())
		}
		run := decodeBody(t, response)
		if status := run["status"]; status == store.StatusSucceeded {
			if run["last_step"] != float64(4) || run["last_epoch"] != float64(1) {
				t.Fatalf("unexpected run result: %+v", run)
			}
			outputDir := run["output_dir"].(string)
			for _, name := range []string{"workflow.json", "config.yaml", "xdl_summary.json"} {
				if _, err := os.Stat(filepath.Join(outputDir, name)); err != nil {
					t.Fatalf("%s missing after training: %v", name, err)
				}
			}
			relative, relErr := filepath.Rel(filepath.Join(workspace, "out", "A"), outputDir)
			if relErr != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
				t.Fatalf("output dir escaped project root: %s", outputDir)
			}
			if response := do(t, server, http.MethodGet, "/api/runs/"+runID, nil); response.Code != http.StatusNotFound {
				t.Fatalf("default project must not see A run: %d", response.Code)
			}
			return
		}
		if status := run["status"]; status == store.StatusFailed || status == store.StatusInterrupted {
			t.Fatalf("training failed: %+v", run)
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for project run: %+v", run)
		}
		time.Sleep(250 * time.Millisecond)
	}
}

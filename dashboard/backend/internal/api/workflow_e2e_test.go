package api

import (
	"encoding/json"
	"fmt"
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

func TestWorkflowTrainingE2E(t *testing.T) {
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
	})
	server, err := NewServer(cfg, database, manager, catalog, nodes, checker, hub)
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		profile, fixture string
		steps, epochs    int
		gpu, callbacks   bool
	}{
		{workflow.ProfileSchemaV1, "synthetic-cpu-demo.json", 8, 1, false, false},
		{workflow.ProfileDagRuntime, "dag-runtime-demo.json", 6, 1, false, false},
		{workflow.ProfileDagRuntime, "step-graph-cpu-demo.json", 64, 4, false, false},
		{workflow.ProfileDagRuntime, "atomic-nodes-cpu-demo.json", 64, 4, false, false},
		{workflow.ProfileDagRuntime, "step-graph-cpu-demo.json", 64, 4, true, false},
		{workflow.ProfileSchemaV1, "synthetic-cpu-demo.json", 8, 1, false, true},
		{workflow.ProfileDagRuntime, "dag-runtime-demo.json", 6, 1, false, true},
		{workflow.ProfileSchemaV1, "synthetic-cpu-demo.json", 8, 1, true, true},
		{workflow.ProfileDagRuntime, "dag-runtime-demo.json", 6, 1, true, true},
	} {
		name := tc.fixture
		if tc.callbacks {
			name += "/callbacks"
		}
		if tc.gpu {
			name += "/cuda"
		}
		t.Run(name, func(t *testing.T) {
			if tc.gpu && os.Getenv("XDL_DASHBOARD_E2E_CUDA") != "1" {
				t.Skip("set XDL_DASHBOARD_E2E_CUDA=1 to exercise workflow training on GPU 0")
			}
			snapshot, err := workflow.DecodeSnapshot(fixtureSnapshot(t, tc.fixture))
			if err != nil {
				t.Fatal(err)
			}
			for index := range snapshot.Nodes {
				node := &snapshot.Nodes[index]
				switch node.ID {
				case "trainer":
					setWorkflowNodeField(node, "batch_size", 8)
					setWorkflowNodeField(node, "max_epochs", tc.epochs)
				case "ds":
					if snapshot.StepGraph != nil {
						setWorkflowNodeField(node, "num_samples", 168)
					}
				case "ds-b":
					setWorkflowNodeField(node, "num_samples", 16)
				case "ckpt":
					setWorkflowNodeField(node, "save_top_k", tc.epochs)
				}
			}
			hasCheckpoint := false
			for _, node := range snapshot.Nodes {
				if node.ID == "ckpt" {
					hasCheckpoint = true
					break
				}
			}
			if (snapshot.StepGraph != nil || tc.callbacks) && !hasCheckpoint {
				snapshot.Nodes = append(snapshot.Nodes, workflow.Node{ID: "ckpt", Kind: "checkpoint", Target: "builtin:ModelCheckpoint", Params: map[string]any{"save_top_k": tc.epochs}})
				snapshot.Edges = append(snapshot.Edges, workflow.Edge{ID: "e-checkpoint", From: workflow.PortRef{Node: "trainer", Port: "run"}, To: workflow.PortRef{Node: "ckpt", Port: "run"}})
			}
			if tc.callbacks {
				for _, callback := range []workflow.Node{
					{ID: "z-timer", Kind: "callback", Target: "registry:Timer", Params: map[string]any{"verbose": true}},
					{ID: "a-lr", Kind: "callback", Target: "registry:LearningRateMonitor", Params: map[string]any{"verbose": true}},
				} {
					snapshot.Nodes = append(snapshot.Nodes, callback)
					snapshot.Edges = append(snapshot.Edges, workflow.Edge{ID: "e-" + callback.ID, From: workflow.PortRef{Node: "trainer", Port: "run"}, To: workflow.PortRef{Node: callback.ID, Port: "run"}})
				}
			}
			raw, err := json.Marshal(snapshot)
			if err != nil {
				t.Fatal(err)
			}
			if snapshot.StepGraph != nil {
				body, err := json.Marshal(map[string]json.RawMessage{"snapshot": raw})
				if err != nil {
					t.Fatal(err)
				}
				validation := do(t, server, http.MethodPost, "/api/workflows/validate", body)
				if validation.Code != http.StatusOK || decodeBody(t, validation)["valid"] != true {
					t.Fatalf("preflight without Sink: %d %s", validation.Code, validation.Body.String())
				}
			}
			response := do(t, server, http.MethodPost, "/api/workflows", raw)
			if response.Code != http.StatusCreated {
				t.Fatalf("create workflow: %d %s", response.Code, response.Body.String())
			}
			saved := decodeBody(t, response)
			if saved["execution_profile"] != tc.profile {
				t.Fatalf("unexpected saved profile: %v", saved["execution_profile"])
			}
			if snapshot.StepGraph != nil {
				response = do(t, server, http.MethodGet, "/api/workflows/"+saved["id"].(string), nil)
				var restored struct {
					Snapshot json.RawMessage `json:"snapshot"`
				}
				if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &restored) != nil {
					t.Fatalf("reload workflow: %d %s", response.Code, response.Body.String())
				}
				decoded, err := workflow.DecodeSnapshot(restored.Snapshot)
				if err != nil || decoded.StepGraph == nil || len(decoded.StepGraph.Nodes) != len(snapshot.StepGraph.Nodes) || len(decoded.StepGraph.Edges) != len(snapshot.StepGraph.Edges) {
					t.Fatalf("step graph lost on reload: %v", err)
				}
				if digest := workflow.HashBytes(restored.Snapshot); digest != saved["snapshot_hash"] {
					t.Fatalf("restored snapshot hash: %s, want %v", digest, saved["snapshot_hash"])
				}
			}
			submit := []byte(`{}`)
			if tc.gpu {
				submit = []byte(`{"devices":[0]}`)
			}
			response = do(t, server, http.MethodPost, "/api/workflows/"+saved["id"].(string)+"/runs", submit)
			if response.Code != http.StatusAccepted {
				t.Fatalf("queue workflow: %d %s", response.Code, response.Body.String())
			}
			runPath := "/api/runs/" + decodeBody(t, response)["id"].(string)
			assertWorkflowFinished(t, server, runPath, saved, tc.epochs, tc.steps, 0)
			if snapshot.NodeGraphVersion == 2 {
				metrics := metricSnapshot(t, server, filepath.Base(runPath), "view=recent")
				found := false
				for _, sample := range metrics.Metrics {
					if _, ok := sample.Metrics["train/accuracy"]; ok {
						found = true
						break
					}
				}
				if !found {
					t.Fatalf("atomic MetricCall did not produce train/accuracy: %+v", metrics.Metrics)
				}
			}
			if tc.callbacks {
				assertWorkflowCallbackEvidence(t, server, runPath)
			}
			if snapshot.StepGraph == nil {
				assertWorkflowCheckpoint(t, server, runPath)
				return
			}

			artifacts := do(t, server, http.MethodGet, runPath+"/artifacts", nil)
			var indexed struct{ Artifacts []artifactResponse }
			if artifacts.Code != http.StatusOK || json.Unmarshal(artifacts.Body.Bytes(), &indexed) != nil {
				t.Fatalf("read artifacts: %d %s", artifacts.Code, artifacts.Body.String())
			}
			var first string
			var final []string
			for _, item := range indexed.Artifacts {
				if item.Kind != "checkpoint" {
					continue
				}
				if item.ResumeAllowed == nil {
					t.Fatalf("missing resume eligibility: %+v", item)
				}
				name := filepath.Base(item.Path)
				if name == "epoch_1" && item.SizeBytes != nil && *item.SizeBytes > 0 && *item.ResumeAllowed {
					first = item.Path
				}
				if name == fmt.Sprintf("epoch_%d", tc.epochs) || strings.Contains(name, "_last_checkpoint") {
					if *item.ResumeAllowed {
						t.Fatalf("final checkpoint advertised as resumable: %+v", item)
					}
					final = append(final, item.Path)
				}
			}
			if first == "" {
				t.Fatalf("missing first epoch checkpoint: %+v", indexed.Artifacts)
			}
			action := runPath + "/actions/resume-from-checkpoint"
			if rejected := do(t, server, http.MethodPost, action, []byte(`{}`)); rejected.Code != http.StatusBadRequest {
				t.Fatalf("implicit resume of completed run: %d %s", rejected.Code, rejected.Body.String())
			}
			if len(final) != 2 {
				t.Fatalf("expected both forms of final checkpoint: %+v", indexed.Artifacts)
			}
			for _, path := range final {
				body, err := json.Marshal(map[string]string{"resume_checkpoint": path})
				if err != nil {
					t.Fatal(err)
				}
				for _, endpoint := range []string{action, "/api/workflows/" + saved["id"].(string) + "/runs"} {
					if endpoint != action {
						body, err = json.Marshal(map[string]string{"resume_checkpoint": path, "parent_run_id": filepath.Base(runPath)})
						if err != nil {
							t.Fatal(err)
						}
					}
					rejected := do(t, server, http.MethodPost, endpoint, body)
					if rejected.Code != http.StatusBadRequest || !strings.Contains(rejected.Body.String(), "reached the training step target") {
						t.Fatalf("explicit resume of %s: %d %s", path, rejected.Code, rejected.Body.String())
					}
				}
			}
			body, err := json.Marshal(map[string]string{"resume_checkpoint": first})
			if err != nil {
				t.Fatal(err)
			}
			resumed := do(t, server, http.MethodPost, action, body)
			if resumed.Code != http.StatusAccepted {
				t.Fatalf("resume from first epoch: %d %s", resumed.Code, resumed.Body.String())
			}
			child := decodeBody(t, resumed)
			if child["parent_run_id"] != filepath.Base(runPath) {
				t.Fatalf("missing parent run: %+v", child)
			}
			assertWorkflowFinished(t, server, "/api/runs/"+child["id"].(string), saved, tc.epochs, tc.steps, 16)
			if !tc.gpu {
				if parent, err := database.GetRun(t.Context(), filepath.Base(runPath)); err != nil {
					t.Fatal(err)
				} else {
					assertResumeAfterArtifactRefresh(t, server, database, parent, first, saved, tc.epochs, tc.steps)
				}
			}
		})
	}
}

func setWorkflowNodeField(node *workflow.Node, name string, value any) {
	if node.Type == "" {
		if node.Params == nil {
			node.Params = make(map[string]any)
		}
		node.Params[name] = value
		return
	}
	if node.Fields == nil {
		node.Fields = make(map[string]any)
	}
	node.Fields[name] = map[string]any{"source": "literal", "value": value}
}

// Each paused fixture uses the checkpoint emitted by the real CPU worker at step 16.
func assertResumeAfterArtifactRefresh(t *testing.T, server *Server, database *store.Store, source store.Run, first string, saved map[string]any, epochs, steps int) {
	t.Helper()
	for _, tc := range []struct {
		name, relative string
		images         int
		implicit       bool
	}{
		{"image_limit", "checkpoints/epoch_1", 1001, false},
		{"custom_directory", "saved-models/epoch_1", 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parent := store.Run{
				ID: source.ID + "-" + tc.name, Status: store.StatusCheckpointPaused,
				SubmittedAt: time.Now().UTC(), UpdatedAt: time.Now().UTC(),
				OutputDir: t.TempDir(), ConfigJSON: source.ConfigJSON,
				WorkflowID: source.WorkflowID, WorkflowSnapshotHash: source.WorkflowSnapshotHash,
				Launcher: source.Launcher, Devices: source.Devices,
				LastEpoch: 1, LastStep: 16, TotalTrainSteps: steps,
			}
			parent.CheckpointPath = filepath.Join(parent.OutputDir, filepath.FromSlash(tc.relative))
			if err := os.CopyFS(parent.CheckpointPath, os.DirFS(filepath.Join(source.OutputDir, filepath.FromSlash(first)))); err != nil {
				t.Fatal(err)
			}
			seedPreviewImages(t, parent.OutputDir, tc.images)
			if err := database.InsertRun(t.Context(), parent); err != nil {
				t.Fatal(err)
			}
			assertRecordedCheckpoint(t, server, parent.ID, parent.CheckpointPath, tc.relative)
			body := []byte(`{}`)
			if !tc.implicit {
				var err error
				body, err = json.Marshal(map[string]string{"resume_checkpoint": tc.relative})
				if err != nil {
					t.Fatal(err)
				}
			}
			resumed := do(t, server, http.MethodPost, "/api/runs/"+parent.ID+"/actions/resume-from-checkpoint", body)
			if resumed.Code != http.StatusAccepted {
				t.Fatalf("resume after refreshing artifacts: %d %s", resumed.Code, resumed.Body.String())
			}
			child := decodeBody(t, resumed)
			if child["parent_run_id"] != parent.ID || child["checkpoint_path"] != parent.CheckpointPath {
				t.Fatalf("child did not use the recorded parent checkpoint: %+v", child)
			}
			assertWorkflowFinished(t, server, "/api/runs/"+child["id"].(string), saved, epochs, steps, 16)
		})
	}
}

func assertWorkflowFinished(t *testing.T, server *Server, runPath string, saved map[string]any, epochs, steps, initialStep int) {
	t.Helper()
	var history []eventResponse
	deadline := time.Now().Add(60 * time.Second)
	for time.Now().Before(deadline) {
		response := do(t, server, http.MethodGet, runPath+"/events", nil)
		var payload struct{ Events []eventResponse }
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &payload) != nil {
			t.Fatalf("read run events: %d %s", response.Code, response.Body.String())
		}
		history = payload.Events
		for _, event := range history {
			// The runner emits a final status after reaping the process.
			if status := event.Payload["status"]; event.Type == "worker_exit" && status != nil {
				if status != store.StatusSucceeded {
					t.Fatalf("training failed: %+v", history)
				}
				run := decodeBody(t, do(t, server, http.MethodGet, runPath, nil))
				var states []string
				for _, entry := range history {
					if entry.Type == "run_state" {
						state := entry.Payload["state"].(string)
						states = append(states, state)
						if state == store.StatusRunning && (entry.Payload["global_step"] != float64(initialStep) || entry.Payload["total_train_steps"] != float64(steps)) {
							t.Fatalf("unexpected starting step: %+v", entry.Payload)
						}
					}
				}
				if len(states) != 4 || states[0] != store.StatusQueued || states[1] != store.StatusValidating ||
					states[2] != store.StatusRunning || states[3] != store.StatusSucceeded {
					t.Fatalf("unexpected worker state sequence: %v", states)
				}
				config := run["config"].(map[string]any)
				if run["status"] != store.StatusSucceeded || run["last_step"] != float64(steps) ||
					run["total_train_steps"] != float64(steps) || run["last_epoch"] != float64(epochs) ||
					(saved["execution_profile"] == workflow.ProfileSchemaV1 && config["max_epochs"] != float64(epochs)) ||
					run["compiler_version"] == nil || run["workflow_id"] != saved["id"] ||
					run["workflow_snapshot_hash"] != saved["snapshot_hash"] {
					t.Fatalf("unexpected run metadata (want %d epochs, %d steps): %+v", epochs, steps, run)
				}
				metrics := metricSnapshot(t, server, filepath.Base(runPath), "view=recent")
				if metrics.ValidationConfigured == nil || metrics.ToStep == nil || *metrics.ToStep != steps {
					t.Fatalf("typed metric history did not cover final step %d (validation configured: %v, end: %v)", steps, metrics.ValidationConfigured, metrics.ToStep)
				}
				seen := make(map[string]bool)
				for _, sample := range metrics.Metrics {
					if sample.GlobalStep <= initialStep || sample.SourceEventID == nil {
						t.Fatalf("metric outside this run's timeline: %+v", sample)
					}
					seen[sample.Kind] = true
				}
				if !seen[store.TrainStep] || !seen[store.TrainEpoch] || seen[store.ValidationEpoch] != *metrics.ValidationConfigured {
					t.Fatalf("typed worker metric samples: %v", seen)
				}
				return
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for training: %+v", history)
}

func assertWorkflowCallbackEvidence(t *testing.T, server *Server, runPath string) {
	t.Helper()
	response := do(t, server, http.MethodGet, runPath+"/events", nil)
	var payload struct{ Events []eventResponse }
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &payload) != nil {
		t.Fatalf("read callback evidence: %d %s", response.Code, response.Body.String())
	}
	var timer, learningRate int
	for _, event := range payload.Events {
		if event.Type != "log" {
			continue
		}
		message, _ := event.Payload["message"].(string)
		if strings.Contains(message, "Training completed in") {
			timer++
		}
		if strings.Contains(message, "LearningRateMonitor -") && strings.Contains(message, "lr=1.000000e-02") {
			learningRate++
		}
	}
	if timer != 1 || learningRate != 1 {
		t.Fatalf("want one completion summary and one LR observation, got timer=%d lr=%d: %+v", timer, learningRate, payload.Events)
	}
	t.Logf("worker logs contain %d Timer completion and %d LR observation at lr=1.000000e-02", timer, learningRate)
}

func assertWorkflowCheckpoint(t *testing.T, server *Server, runPath string) {
	t.Helper()
	response := do(t, server, http.MethodGet, runPath+"/artifacts", nil)
	var indexed struct{ Artifacts []artifactResponse }
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &indexed) != nil {
		t.Fatalf("read workflow artifacts: %d %s", response.Code, response.Body.String())
	}
	for _, item := range indexed.Artifacts {
		if item.Kind == "checkpoint" && item.SizeBytes != nil && *item.SizeBytes > 0 {
			t.Logf("checkpoint %s (%d bytes)", item.Path, *item.SizeBytes)
			return
		}
	}
	t.Fatalf("no checkpoint after workflow training: %+v", indexed.Artifacts)
}

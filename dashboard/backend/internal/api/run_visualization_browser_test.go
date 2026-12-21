package api

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/runner"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const visualizationConfig = `config_version: 1
runtime:
  device: cpu
  output_dir: %q
trainer:
  max_epochs: 4
  batch_size: 8
task:
  target: dashboard.worker.test_fixtures.preview:%s
  params:
    gate_dir: %q
train_dataset:
  target: registry:SyntheticClassificationDataset
  params: {num_samples: 8, input_shape: [1], num_classes: 2}
train_dataloader:
  dataset: ${train_dataset}
%s
callbacks:
  - target: xdl.callbacks:PreviewCallback
    params:
      output_dir: %q
      every_n_epochs: null
      every_n_train_steps: 1
logging:
  log_dir: %q
  enable_console: false
  enable_tensorboard: false
checkpoint:
  dirpath: %q
  save_last: false
  save_top_k: 0
`

func TestRunVisualizationBrowserFixture(t *testing.T) {
	if os.Getenv("XDL_DASHBOARD_VISUALIZATION_BROWSER") != "1" {
		t.Skip("set XDL_DASHBOARD_VISUALIZATION_BROWSER=1 to run the Chromium fixture")
	}
	server, db, cfg := newTestServer(t, nil)
	root, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	cfg.ProjectRoot = root
	cfg.FrontendDir = filepath.Join(root, "dashboard/frontend/dist")
	index, err := os.ReadFile(filepath.Join(cfg.FrontendDir, "index.html"))
	if err != nil {
		t.Fatalf("build the frontend first: %v", err)
	}
	if cfg.PythonExecutable = os.Getenv("XDL_DASHBOARD_E2E_PYTHON"); cfg.PythonExecutable == "" {
		cfg.PythonExecutable = "python"
	}
	cfg.MetricsInterval = 0
	hub := events.NewHub(64)
	workers := runner.New(cfg, db, hub)
	manager := queue.New(cfg, db, server.catalog, server.workflows, workers, hub, nil)
	server, err = NewServer(cfg, db, manager, server.catalog, server.workflows, nil, hub)
	if err != nil {
		t.Fatal(err)
	}
	history := fixtureRun(t, db, "browser-history-20001")
	typed := fixtureRun(t, db, "browser-typed")
	putEvent(t, db, typed.ID, "run_state", map[string]any{"state": "running", "validation_configured": true})
	writeFile(t, filepath.Join(typed.OutputDir, "old.png"), "broken image")
	seedLongHistory(t, db, history.ID)
	assertLongHistory(t, server, history.ID)
	for first := 1; first <= 100_000; first += 1_000 {
		batch := make([]store.Event, 0, 1_000)
		for line := first; line < first+1_000; line++ {
			message := fmt.Sprintf("INFO worker fixture line %06d", line)
			if line == 1 {
				message = "ERROR cursor-sentinel oldest"
			}
			batch = append(batch, store.Event{RunID: history.ID, Type: "log", Payload: map[string]any{"message": message}})
		}
		if _, err := db.RecordEventsBatch(t.Context(), batch, nil); err != nil {
			t.Fatal(err)
		}
	}
	startWorker := func(id, validation, task string) store.Run {
		t.Helper()
		run := fixtureRun(t, db, id)
		run.ConfigPath = filepath.Join(run.OutputDir, "config.yaml")
		run.ManifestPath = filepath.Join(run.OutputDir, "manifest.json")
		run.ControlPath = filepath.Join(run.OutputDir, "control.json")
		writeFile(t, run.ConfigPath, fmt.Sprintf(visualizationConfig, run.OutputDir, task, run.OutputDir, validation,
			filepath.Join(run.OutputDir, "images"), filepath.Join(run.OutputDir, "logs"), filepath.Join(run.OutputDir, "checkpoints")))
		manifest, err := json.Marshal(map[string]any{"config_path": run.ConfigPath, "control_path": run.ControlPath, "metrics_interval_s": 0})
		if err != nil {
			t.Fatal(err)
		}
		writeFile(t, run.ManifestPath, string(manifest))
		if err := workers.Start(t.Context(), run); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			_ = workers.Stop(context.Background(), run.ID, true)
			deadline := time.Now().Add(5 * time.Second)
			for len(workers.ActiveProcessIDs()) > 0 && time.Now().Before(deadline) {
				time.Sleep(20 * time.Millisecond)
			}
		})
		return run
	}
	const validation = `val_dataloader:
  dataset: ${train_dataset}
`
	live := startWorker("browser-validation", validation, "VisualizationTask")
	preview := startWorker("browser-preview", "", "VisualizationTask")
	failed := startWorker("browser-failed", "", "FailingVisualizationTask")
	mux := http.NewServeMux()
	var mutex sync.Mutex
	streamContext, disconnect := context.WithCancel(t.Context())
	defer func() { disconnect() }()
	mux.HandleFunc("GET /api/runs/{id}/stream", func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		mutex.Lock()
		stop := context.AfterFunc(streamContext, cancel)
		mutex.Unlock()
		defer stop()
		server.ServeHTTP(w, r.WithContext(ctx))
	})
	mux.HandleFunc("POST /fixture/disconnect", func(w http.ResponseWriter, r *http.Request) {
		mutex.Lock()
		disconnect()
		streamContext, disconnect = context.WithCancel(t.Context())
		mutex.Unlock()
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
	})
	mux.HandleFunc("POST /fixture/typed", func(w http.ResponseWriter, r *http.Request) {
		putMetrics(t, db, typed.ID, "metrics", 32, 1, map[string]float64{"train_loss": 1.20})
		putMetrics(t, db, typed.ID, "train_epoch_end", 32, 1, map[string]float64{"train_loss": 1.45})
		id := putMetrics(t, db, typed.ID, "validation_epoch_end", 32, 1, map[string]float64{"val_loss": 1.60, "val_accuracy": .55})
		writeJSON(w, http.StatusOK, map[string]int64{"id": id})
	})
	mux.HandleFunc("POST /fixture/empty-validation", func(w http.ResponseWriter, r *http.Request) {
		id := putMetrics(t, db, typed.ID, "validation_epoch_end", 32, 2, nil)
		writeJSON(w, http.StatusOK, map[string]int64{"id": id})
	})
	mux.HandleFunc("POST /fixture/repair-image", func(w http.ResponseWriter, r *http.Request) {
		image, err := base64.StdEncoding.DecodeString("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a7U8AAAAASUVORK5CYII=")
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeFile(t, filepath.Join(typed.OutputDir, "old.png"), string(image))
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
	})
	mux.HandleFunc("POST /fixture/duplicate-preview", func(w http.ResponseWriter, r *http.Request) {
		payload := map[string]any{"path": "images/preview-3.png", "sample_id": "fixed-sample", "global_step": 3, "epoch": 3}
		id := putEvent(t, db, preview.ID, "artifact_ready", payload)
		hub.Publish(events.Event{ID: id, RunID: preview.ID, Type: "artifact_ready", Payload: payload})
		writeJSON(w, http.StatusOK, map[string]int64{"id": id})
	})
	mux.HandleFunc("POST /fixture/log", func(w http.ResponseWriter, r *http.Request) {
		payload := map[string]any{"message": "ERROR cursor-sentinel live"}
		id := putEvent(t, db, history.ID, "log", payload)
		hub.Publish(events.Event{ID: id, RunID: history.ID, Type: "log", Payload: payload})
		writeJSON(w, http.StatusOK, map[string]int64{"id": id})
	})
	mux.Handle("/", server)
	step := 20001
	mux.HandleFunc("POST /fixture/advance", func(w http.ResponseWriter, r *http.Request) {
		count, _ := strconv.Atoi(r.URL.Query().Get("count"))
		if count != 1 && count != 1100 {
			http.Error(w, "invalid fixture increment", http.StatusBadRequest)
			return
		}
		mutex.Lock()
		defer mutex.Unlock()
		var id int64
		for range count {
			step++
			id = putMetrics(t, db, history.ID, "metrics", step, 5, map[string]float64{"train_loss": 1.31})
		}
		if count > 1 {
			id = putMetrics(t, db, history.ID, "validation_epoch_end", step, 5, map[string]float64{"val_loss": .33, "val_accuracy": .91})
		}
		writeJSON(w, http.StatusOK, map[string]any{"step": step, "id": id})
	})
	host := httptest.NewServer(mux)
	defer host.Close()
	t.Logf("fixture %s frontend index sha256 %x, runs: %s, %s, %s, %s", host.URL, sha256.Sum256(index), live.ID, preview.ID, history.ID, typed.ID)
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, cfg.PythonExecutable, "-m", "dashboard.worker.test_fixtures.browser")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "XDL_VIS_URL="+host.URL, "XDL_VIS_VAL="+live.OutputDir, "XDL_VIS_PREVIEW="+preview.OutputDir)
	output, err := cmd.CombinedOutput()
	t.Logf("%s", output)
	if err != nil {
		for _, run := range []store.Run{live, preview, failed} {
			records, _ := db.RecentRunLogs(t.Context(), run.ID, 25)
			t.Logf("%s worker logs: %+v", run.ID, records)
		}
		t.Fatal(err)
	}
}

//go:build linux

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const restartTemplateCatalog = `{
  "version": 1,
  "templates": [
    {
      "id": "demo",
      "definition": "templates/demo.yaml",
      "source_config": "config/demo.yaml",
      "allowed_overrides": ["trainer.max_epochs"],
      "requires_gpu": false
    }
  ]
}`

const restartTemplateDefinition = `version: 1
id: demo
label: Demo template
summary: demo
source_config: config/demo.yaml
fields:
  - path: trainer.max_epochs
    type: integer
    label: epochs
    default: 1
`

const restartWorkflowCatalog = `{
  "version": 1,
  "limits": {"max_nodes": 64, "max_edges": 256, "max_params_depth": 6,
             "max_params_bytes": 65536, "max_snapshot_bytes": 262144,
             "max_name_length": 120, "max_id_length": 64},
  "profiles": {"schema-v1": "schema", "dag-runtime": "runtime"}
}`

const restartFakeWorker = `#!/usr/bin/env python3
import json, os, sys, time

manifest = os.environ["XDL_DASHBOARD_MANIFEST"]
run_dir = os.path.dirname(manifest)
control_path = os.path.join(run_dir, "control.json")
with open(os.path.join(run_dir, "worker.pid"), "w") as handle:
    handle.write(str(os.getpid()))

def emit(payload):
    print("XDL_EVENT\t" + json.dumps(payload), flush=True)

emit({"type": "run_state", "payload": {"state": "running", "global_step": 0, "total_train_steps": 6000}, "reliable": True})
seen = 0
step = 0
while step < 6000:
    try:
        with open(control_path) as handle:
            command = json.load(handle)
    except FileNotFoundError:
        command = None
    if command and command.get("seq", 0) > seen:
        seen = command["seq"]
        if command["command"] in ("stop", "checkpoint_pause"):
            emit({"type": "worker_exit", "payload": {"global_step": step, "stop_mode": "checkpoint_pause" if command["command"] == "checkpoint_pause" else "stop", "control_state": "stopping"}, "reliable": True})
            sys.exit(0)
        if command["command"] == "pause":
            emit({"type": "run_state", "payload": {"state": "paused", "global_step": step}, "reliable": True})
            while True:
                time.sleep(0.02)
                try:
                    with open(control_path) as handle:
                        command = json.load(handle)
                except FileNotFoundError:
                    continue
                if command.get("seq", 0) > seen:
                    seen = command["seq"]
                    if command["command"] == "resume":
                        emit({"type": "run_state", "payload": {"state": "running", "global_step": step}, "reliable": True})
                        break
                    if command["command"] in ("stop", "checkpoint_pause"):
                        emit({"type": "worker_exit", "payload": {"global_step": step, "stop_mode": "stop", "control_state": "stopping"}, "reliable": True})
                        sys.exit(0)
    step += 1
    emit({"type": "metrics", "payload": {"global_step": step, "epoch": 0, "loss": 1.0}, "reliable": True})
    time.sleep(0.01)
emit({"type": "worker_exit", "payload": {"global_step": step}, "reliable": True})
`

type restartHarness struct {
	root, configPath, binary string
	port, dbPath             string
	process                  *exec.Cmd
}

func freePort(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	return strconv.Itoa(listener.Addr().(*net.TCPAddr).Port)
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func newRestartHarness(t *testing.T) *restartHarness {
	return newConfiguredRestartHarness(t, nil)
}

func newConfiguredRestartHarness(t *testing.T, setup func(root string, config map[string]any, run *store.Run)) *restartHarness {
	t.Helper()
	root := t.TempDir()
	harness := &restartHarness{root: root, port: freePort(t),
		configPath: filepath.Join(root, "config.json"),
		dbPath:     filepath.Join(root, "project", "db", "dashboard.sqlite"),
		binary:     filepath.Join(root, "bin", "xdl-dashboard")}
	writeFile(t, filepath.Join(root, "project/dashboard/templates/catalog.json"), restartTemplateCatalog)
	writeFile(t, filepath.Join(root, "project/dashboard/templates/demo.yaml"), restartTemplateDefinition)
	writeFile(t, filepath.Join(root, "project/config/demo.yaml"), "config_version: 1\n")
	writeFile(t, filepath.Join(root, "project/xdl/workflow/node_catalog.json"), restartWorkflowCatalog)
	writeFile(t, filepath.Join(root, "fake-python"), restartFakeWorker)
	if err := os.Chmod(filepath.Join(root, "fake-python"), 0o755); err != nil {
		t.Fatal(err)
	}
	config := map[string]any{
		"listen_addr":       "127.0.0.1:" + harness.port,
		"database_path":     "./db/dashboard.sqlite",
		"project_root":      "./project",
		"python_executable": filepath.Join(root, "fake-python"),
		"data_root":         "./project/data",
		"output_root":       "./runs",
		"frontend_dir":      "./dashboard/frontend/dist",
		"template_catalog":  "./dashboard/templates/catalog.json",
		"workflow_catalog":  "./xdl/workflow/node_catalog.json",
		"worker_module":     "dashboard.worker.train_worker",
		"metrics_interval":  "500ms",
		"system_interval":   "1s",
		"max_parallel_runs": 2,
	}
	database, err := store.Open(harness.dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	runDir := filepath.Join(root, "project", "runs", "restart-run")
	for _, dir := range []string{runDir, filepath.Join(runDir, "logs")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	now := time.Now().UTC()
	run := store.Run{
		ID: "restart-run", TemplateID: "demo", Status: store.StatusQueued,
		SubmittedAt: now, UpdatedAt: now,
		ManifestPath: filepath.Join(runDir, "manifest.json"),
		ControlPath:  filepath.Join(runDir, "control.json"),
		OutputDir:    runDir, Launcher: "none",
	}
	if setup != nil {
		setup(root, config, &run)
	}
	raw, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, harness.configPath, string(raw))
	build := exec.Command("go", "build", "-o", harness.binary, ".")
	build.Stdout, build.Stderr = os.Stdout, os.Stderr
	if err := build.Run(); err != nil {
		t.Fatalf("build dashboard: %v", err)
	}
	if err := database.InsertRun(context.Background(), run); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = exec.Command(harness.binary, "stop", "-config", harness.configPath).Run()
	})
	return harness
}

func (h *restartHarness) base() string { return "http://127.0.0.1:" + h.port }

func (h *restartHarness) command(t *testing.T, args ...string) string {
	t.Helper()
	command := exec.Command(h.binary, args...)
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("%v: %v\n%s", args, err, output)
	}
	return string(output)
}

// start 以子进程方式运行主服务, 与 scripts/dashboard.sh 的 nohup 等价.
func (h *restartHarness) start(t *testing.T) (int, error) {
	t.Helper()
	command := exec.Command(h.binary, "-config", h.configPath)
	command.Stdout, command.Stderr = os.Stdout, os.Stderr
	if err := command.Start(); err != nil {
		return 0, err
	}
	h.process = command
	deadline := time.Now().Add(30 * time.Second)
	health := h.base() + "/api/health"
	for time.Now().Before(deadline) {
		response, err := http.Get(health)
		if err == nil {
			response.Body.Close()
			return h.instancePID(), nil
		}
		time.Sleep(50 * time.Millisecond)
	}
	return 0, fmt.Errorf("dashboard did not answer %s", health)
}

func (h *restartHarness) stop(t *testing.T) {
	t.Helper()
	h.command(t, "stop", "-config", h.configPath)
	if h.process != nil {
		_ = h.process.Wait()
		h.process = nil
	}
}

func (h *restartHarness) instancePID() int {
	data, err := os.ReadFile(h.dbPath + ".instance")
	if err != nil {
		return 0
	}
	var identity struct{ PID int }
	if err := json.Unmarshal(data, &identity); err != nil {
		return 0
	}
	return identity.PID
}

func waitFor(t *testing.T, what string, timeout time.Duration, condition func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if condition() {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func processStart(pid int) string {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return ""
	}
	text := string(data)
	fields := []string{}
	for _, field := range []rune(text[lastIndexRune(text, ')')+2:]) {
		if field == ' ' {
			fields = append(fields, "")
			continue
		}
		if len(fields) == 0 {
			fields = append(fields, "")
		}
		fields[len(fields)-1] += string(field)
	}
	if len(fields) < 20 {
		return ""
	}
	return fields[19]
}

func lastIndexRune(text string, target rune) int {
	for index := len(text) - 1; index >= 0; index-- {
		if rune(text[index]) == target {
			return index
		}
	}
	return -1
}

// TestDashboardRestartReattachesRun 用真实二进制验证: 主服务退出后同一 worker 继续,
// 重启按原 run ID 接回并保留控制能力.
func TestDashboardRestartReattachesRun(t *testing.T) {
	harness := newRestartHarness(t)
	database, err := store.Open(harness.dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	ctx := context.Background()

	firstPID, err := harness.start(t)
	if err != nil || firstPID == 0 {
		t.Fatalf("first start: %d %v", firstPID, err)
	}
	waitFor(t, "worker progress", 30*time.Second, func() bool {
		run, err := database.GetRun(ctx, "restart-run")
		return err == nil && run.LastStep > 0
	})
	before, err := database.GetRun(ctx, "restart-run")
	if err != nil {
		t.Fatal(err)
	}
	lease, err := database.GetSupervisor(ctx, "restart-run")
	if err != nil || lease.Worker.PID == 0 {
		t.Fatalf("worker identity: %+v %v", lease, err)
	}
	workerStart := processStart(lease.Worker.PID)
	if workerStart == "" || workerStart != lease.Worker.Start {
		t.Fatalf("worker start token %q vs %q", workerStart, lease.Worker.Start)
	}

	harness.stop(t)
	if _, err := os.Stat(filepath.Join(harness.root, "db", "dashboard.sqlite.instance")); !os.IsNotExist(err) {
		t.Fatalf("instance file survived stop: %v", err)
	}
	if response, err := http.Get(harness.base() + "/api/health"); err == nil {
		response.Body.Close()
		t.Fatal("HTTP still served after stop")
	}
	waitFor(t, "offline progress", 30*time.Second, func() bool {
		run, err := database.GetRun(ctx, "restart-run")
		return err == nil && run.LastStep > before.LastStep
	})
	if current := processStart(lease.Worker.PID); current != workerStart {
		t.Fatalf("worker identity changed during downtime: %q -> %q", workerStart, current)
	}

	secondPID, err := harness.start(t)
	if err != nil || secondPID == 0 || secondPID == firstPID {
		t.Fatalf("expected a new dashboard process: %d -> %d %v", firstPID, secondPID, err)
	}
	waitFor(t, "run after restart", 30*time.Second, func() bool {
		run, err := database.GetRun(ctx, "restart-run")
		return err == nil && run.Status == store.StatusRunning
	})
	after, err := database.GetRun(ctx, "restart-run")
	if err != nil {
		t.Fatal(err)
	}
	if after.ID != before.ID || after.Status == store.StatusInterrupted {
		t.Fatalf("run after restart: %+v", after)
	}
	recovered, err := database.GetSupervisor(ctx, "restart-run")
	if err != nil || recovered.Worker != lease.Worker {
		t.Fatalf("worker identity after restart: %+v %v", recovered, err)
	}
	runs, err := database.ListRuns(ctx, 10)
	if err != nil || len(runs) != 1 {
		t.Fatalf("restart must not create runs: %v %v", runs, err)
	}

	control := func(action string) int {
		request, err := http.NewRequest(http.MethodPost, harness.base()+"/api/runs/restart-run/actions/"+action, nil)
		if err != nil {
			t.Fatal(err)
		}
		response, err := http.DefaultClient.Do(request)
		if err != nil {
			t.Fatal(err)
		}
		defer response.Body.Close()
		return response.StatusCode
	}
	if code := control("pause"); code != http.StatusAccepted {
		t.Fatalf("pause after restart: %d", code)
	}
	waitFor(t, "paused", 15*time.Second, func() bool {
		run, err := database.GetRun(ctx, "restart-run")
		return err == nil && run.Status == store.StatusPaused
	})
	if code := control("resume"); code != http.StatusAccepted {
		t.Fatalf("resume after restart: %d", code)
	}
	waitFor(t, "resumed", 15*time.Second, func() bool {
		run, err := database.GetRun(ctx, "restart-run")
		return err == nil && run.Status == store.StatusRunning
	})
	if code := control("kill"); code != http.StatusAccepted {
		t.Fatalf("force stop after restart: %d", code)
	}
	waitFor(t, "force stop release", 30*time.Second, func() bool {
		current, err := database.GetSupervisor(ctx, "restart-run")
		return err == nil && current.Released
	})
	if start := processStart(lease.Worker.PID); start == workerStart {
		t.Fatalf("worker %d still alive after force stop", lease.Worker.PID)
	}
	final, err := database.GetRun(ctx, "restart-run")
	if err != nil {
		t.Fatal(err)
	}
	if final.Status != store.StatusKilled {
		t.Fatalf("final status %q", final.Status)
	}
	harness.stop(t)
}

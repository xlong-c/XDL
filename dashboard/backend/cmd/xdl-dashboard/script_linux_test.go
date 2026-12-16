//go:build linux

package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// repoScript 定位仓库根的 scripts/dashboard.sh, 让测试跑真实启动脚本而不是复制逻辑.
func repoScript(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		candidate := filepath.Join(dir, "scripts", "dashboard.sh")
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("scripts/dashboard.sh not found above the package directory")
		}
		dir = parent
	}
}

type scriptHarness struct {
	script string
	env    []string
	port   string
	root   string
}

func newScriptHarness(t *testing.T) *scriptHarness {
	t.Helper()
	root := t.TempDir()
	harness := &scriptHarness{script: repoScript(t), root: root, port: freePort(t)}
	writeFile(t, filepath.Join(root, "templates/catalog.json"), restartTemplateCatalog)
	writeFile(t, filepath.Join(root, "templates/demo.yaml"), restartTemplateDefinition)
	writeFile(t, filepath.Join(root, "config/demo.yaml"), "config_version: 1\n")
	writeFile(t, filepath.Join(root, "xdl/workflow/node_catalog.json"), restartWorkflowCatalog)
	binary := filepath.Join(root, "bin", "xdl-dashboard")
	build := exec.Command("go", "build", "-o", binary, ".")
	build.Stdout, build.Stderr = os.Stdout, os.Stderr
	if err := build.Run(); err != nil {
		t.Fatalf("build dashboard: %v", err)
	}
	// 刻意不提供 frontend_dir: 缺前端产物时 start 也必须按 /api/health 判定就绪.
	config := map[string]any{
		"listen_addr":       "127.0.0.1:" + harness.port,
		"database_path":     filepath.Join(root, "db", "dashboard.sqlite"),
		"project_root":      root,
		"python_executable": "/bin/true",
		"data_root":         filepath.Join(root, "data"),
		"output_root":       filepath.Join(root, "runs"),
		"frontend_dir":      filepath.Join(root, "missing-frontend"),
		"template_catalog":  filepath.Join(root, "templates", "catalog.json"),
		"workflow_catalog":  filepath.Join(root, "xdl", "workflow", "node_catalog.json"),
		"worker_module":     "dashboard.worker.train_worker",
		"metrics_interval":  "1s",
		"system_interval":   "1s",
	}
	raw, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	configPath := filepath.Join(root, "config.json")
	writeFile(t, configPath, string(raw))
	harness.env = append(os.Environ(),
		"XDL_DASHBOARD_CONFIG="+configPath,
		"XDL_DASHBOARD_BINARY="+binary,
		"XDL_DASHBOARD_READY_TIMEOUT=20",
	)
	t.Cleanup(func() {
		command := exec.Command("bash", harness.script, "stop")
		command.Env = harness.env
		_ = command.Run()
	})
	return harness
}

func (h *scriptHarness) run(t *testing.T, action string) (int, string) {
	t.Helper()
	command := exec.Command("bash", h.script, action)
	command.Env = h.env
	output, err := command.CombinedOutput()
	code := 0
	if err != nil {
		exit, ok := err.(*exec.ExitError)
		if !ok {
			t.Fatalf("%s: %v\n%s", action, err, output)
		}
		code = exit.ExitCode()
	}
	return code, string(output)
}

func (h *scriptHarness) healthy(t *testing.T) bool {
	t.Helper()
	response, err := http.Get("http://127.0.0.1:" + h.port + "/api/health")
	if err != nil {
		return false
	}
	defer response.Body.Close()
	var body struct {
		Ready bool `json:"ready"`
	}
	if err := json.NewDecoder(response.Body).Decode(&body); err != nil {
		return false
	}
	return body.Ready
}

func (h *scriptHarness) instancePID() int {
	data, err := os.ReadFile(filepath.Join(h.root, "db", "dashboard.sqlite.instance"))
	if err != nil {
		return 0
	}
	var identity struct{ PID int }
	if err := json.Unmarshal(data, &identity); err != nil {
		return 0
	}
	return identity.PID
}

// TestDashboardScriptLifecycle 黑盒验证 scripts/dashboard.sh: 缺前端产物时 start
// 仍能按 /api/health 判定就绪, 重复 start 不启第二个实例, restart 换二进制, stop 幂等.
func TestDashboardScriptLifecycle(t *testing.T) {
	harness := newScriptHarness(t)

	if code, output := harness.run(t, "start"); code != 0 {
		t.Fatalf("start: %d\n%s", code, output)
	}
	if !harness.healthy(t) {
		t.Fatal("/api/health did not report ready after start")
	}
	firstPID := harness.instancePID()
	if firstPID == 0 {
		t.Fatal("start did not publish the instance identity")
	}
	if code, output := harness.run(t, "status"); code != 0 || !strings.Contains(output, "dashboard running") {
		t.Fatalf("status: %d %s", code, output)
	}

	code, output := harness.run(t, "start")
	if code != 0 || !strings.Contains(output, "already running") {
		t.Fatalf("second start: %d %s", code, output)
	}
	if pid := harness.instancePID(); pid != firstPID {
		t.Fatalf("second start replaced the instance: %d -> %d", firstPID, pid)
	}

	code, output = harness.run(t, "restart")
	if code != 0 || !strings.Contains(output, "binary replaced") {
		t.Fatalf("restart: %d %s", code, output)
	}
	if !harness.healthy(t) {
		t.Fatal("/api/health did not report ready after restart")
	}
	secondPID := harness.instancePID()
	if secondPID == 0 || secondPID == firstPID {
		t.Fatalf("restart did not start a new process: %d -> %d", firstPID, secondPID)
	}

	if code, output := harness.run(t, "stop"); code != 0 {
		t.Fatalf("stop: %d %s", code, output)
	}
	if _, err := http.Get("http://127.0.0.1:" + harness.port + "/api/health"); err == nil {
		t.Fatal("HTTP still served after stop")
	}
	deadline := time.Now().Add(5 * time.Second)
	for harness.instancePID() != 0 && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if pid := harness.instancePID(); pid != 0 {
		t.Fatalf("instance file survived stop: %d", pid)
	}
	if code, output := harness.run(t, "stop"); code != 0 || !strings.Contains(output, "already stopped") {
		t.Fatalf("second stop: %d %s", code, output)
	}
	if code, output := harness.run(t, "status"); code != 0 || !strings.Contains(output, "dashboard stopped") {
		t.Fatalf("status after stop: %d %s", code, output)
	}
	_ = fmt.Sprint()
}

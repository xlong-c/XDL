//go:build windows

package main

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

const windowsTemplateCatalog = `{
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

const windowsTemplateDefinition = `version: 1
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

const windowsWorkflowCatalog = `{
  "version": 1,
  "limits": {"max_nodes": 64, "max_edges": 256, "max_params_depth": 6,
             "max_params_bytes": 65536, "max_snapshot_bytes": 262144,
             "max_name_length": 120, "max_id_length": 64},
  "profiles": {"schema-v1": "schema", "dag-runtime": "runtime"}
}`

func windowsWriteFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func windowsFreePort(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	return strconv.Itoa(listener.Addr().(*net.TCPAddr).Port)
}

func windowsRepoScript(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		candidate := filepath.Join(dir, "scripts", "dashboard.ps1")
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("scripts/dashboard.ps1 not found above the package directory")
		}
		dir = parent
	}
}

type windowsScriptHarness struct {
	root, script, port, configPath, binary string
	env                                    []string
}

func newWindowsScriptHarness(t *testing.T) *windowsScriptHarness {
	t.Helper()
	root := t.TempDir()
	harness := &windowsScriptHarness{root: root, port: windowsFreePort(t), script: windowsRepoScript(t)}
	windowsWriteFile(t, filepath.Join(root, "templates", "catalog.json"), windowsTemplateCatalog)
	windowsWriteFile(t, filepath.Join(root, "templates", "demo.yaml"), windowsTemplateDefinition)
	windowsWriteFile(t, filepath.Join(root, "config", "demo.yaml"), "config_version: 1\n")
	windowsWriteFile(t, filepath.Join(root, "xdl", "workflow", "node_catalog.json"), windowsWorkflowCatalog)
	harness.binary = filepath.Join(root, "bin", "xdl-dashboard.exe")
	build := exec.Command("go", "build", "-o", harness.binary, ".")
	build.Stdout, build.Stderr = os.Stdout, os.Stderr
	if err := build.Run(); err != nil {
		t.Fatalf("build dashboard: %v", err)
	}
	harness.configPath = filepath.Join(root, "config.json")
	config := map[string]any{
		"listen_addr":       "127.0.0.1:" + harness.port,
		"database_path":     filepath.Join(root, "db", "dashboard.sqlite"),
		"project_root":      root,
		"python_executable": "python",
		"data_root":         filepath.Join(root, "data"),
		"output_root":       filepath.Join(root, "runs"),
		"frontend_dir":      filepath.Join(root, "missing-frontend"),
		"template_catalog":  filepath.Join(root, "templates", "catalog.json"),
		"workflow_catalog":  filepath.Join(root, "xdl", "workflow", "node_catalog.json"),
		"allowed_roots":     []string{root},
		"metrics_interval":  "1s",
		"system_interval":   "1s",
	}
	raw, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	windowsWriteFile(t, harness.configPath, string(raw))
	harness.env = append(os.Environ(),
		"XDL_DASHBOARD_CONFIG="+harness.configPath,
		"XDL_DASHBOARD_BINARY="+harness.binary,
		"XDL_DASHBOARD_READY_TIMEOUT=30",
	)
	t.Cleanup(func() {
		command := exec.Command("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", harness.script, "stop")
		command.Env = harness.env
		_ = command.Run()
	})
	return harness
}

func (h *windowsScriptHarness) run(t *testing.T, action string) (int, string) {
	t.Helper()
	command := exec.Command("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", h.script, action)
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

func (h *windowsScriptHarness) healthy() bool {
	client := &http.Client{Timeout: 2 * time.Second}
	response, err := client.Get("http://127.0.0.1:" + h.port + "/api/health")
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
	return response.StatusCode == http.StatusOK && body.Ready
}

func (h *windowsScriptHarness) instanceFile() string {
	return filepath.Join(h.root, "db", "dashboard.sqlite.instance")
}

func (h *windowsScriptHarness) instancePID() int {
	data, err := os.ReadFile(h.instanceFile())
	if err != nil {
		return 0
	}
	var identity struct{ PID int }
	if err := json.Unmarshal(data, &identity); err != nil {
		return 0
	}
	return identity.PID
}

// TestDashboardPowerShellLifecycle runs the real Windows script: start waits
// for /api/health ready even without frontend assets, repeated start keeps the
// process, restart rebuilds and replaces the binary, stop is idempotent.
func TestDashboardPowerShellLifecycle(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows PowerShell script")
	}
	harness := newWindowsScriptHarness(t)

	if code, output := harness.run(t, "status"); code != 0 || !strings.Contains(output, "dashboard stopped") {
		t.Fatalf("initial status: %d %s", code, output)
	}
	if code, output := harness.run(t, "start"); code != 0 {
		t.Fatalf("start: %d %s", code, output)
	}
	if !harness.healthy() {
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
	if !harness.healthy() {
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

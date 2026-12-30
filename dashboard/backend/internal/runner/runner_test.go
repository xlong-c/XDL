package runner

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

// TestUnreliableBatchedReliableImmediate 验证批处理语义: reliable 立即落盘,
// unreliable 在批窗口内落盘且 SSE 收到, 进度折进同事务.
func TestUnreliableBatchedReliableImmediate(t *testing.T) {
	database, err := store.Open(filepath.Join(t.TempDir(), "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = database.Close() })
	now := time.Now().UTC()
	run := store.Run{ID: "batch-run", TemplateID: "fixture", Status: store.StatusRunning,
		SubmittedAt: now, UpdatedAt: now, ConfigJSON: map[string]any{}, OutputDir: t.TempDir(), Launcher: "none", Devices: []int{}}
	if err := database.InsertRun(context.Background(), run); err != nil {
		t.Fatal(err)
	}
	hub := events.NewHub(256)
	sub := hub.Subscribe(0, 512)
	defer sub.Close()
	r := New(config.Default(), database, hub)

	var lines strings.Builder
	for step := 1; step <= 100; step++ {
		fmt.Fprintf(&lines, "XDL_EVENT\t{\"type\":\"metrics\",\"payload\":{\"global_step\":%d,\"epoch\":1,\"metrics\":{\"train_loss\":0.5}},\"reliable\":false,\"ts\":0}\n", step)
	}
	lines.WriteString("XDL_EVENT\t{\"type\":\"run_state\",\"payload\":{\"state\":\"running\"},\"reliable\":true,\"ts\":0}\n")
	r.readOutput("batch-run", strings.NewReader(lines.String()), "stdout")

	// unreliable 事件在批窗口 (<=50ms) 内落盘.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		samples, err := database.ListMetrics(context.Background(), "batch-run", 200)
		if err == nil && len(samples) == 100 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	samples, err := database.ListMetrics(context.Background(), "batch-run", 200)
	if err != nil || len(samples) != 100 {
		t.Fatalf("batched metrics not persisted: %d %v", len(samples), err)
	}
	loaded, err := database.GetRun(context.Background(), "batch-run")
	if err != nil || loaded.LastStep != 100 {
		t.Fatalf("progress not folded into batch: %+v %v", loaded.LastStep, err)
	}
	received := 0
	timeout := time.After(500 * time.Millisecond)
	for received < 101 {
		select {
		case <-sub.C:
			received++
		case <-timeout:
			t.Fatalf("sse events missing: %d/101", received)
		}
	}
}

func TestBuildCommandInjectsDeclaredPythonPaths(t *testing.T) {
	root := t.TempDir()
	projectRoot := filepath.Join(root, "project")
	descriptor := "version: 1\nproject_id: p\nname: P\npython_paths:\n  - src\n  - lib\nbootstrap_imports:\n  - mypkg.bootstrap\n"
	if err := os.MkdirAll(projectRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(projectRoot, "xdl.project.yaml"), []byte(descriptor), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PYTHONPATH", "")
	r := New(config.Default(), nil, nil)
	r.cfg.ProjectRoot = root
	r.cfg.PythonExecutable = os.Args[0]
	cmd, err := r.buildCommand(store.Run{
		ManifestPath: filepath.Join(root, "manifest.json"),
		Launcher:     "none",
		ConfigJSON:   map[string]any{"project_root": projectRoot},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Join([]string{
		filepath.Join(projectRoot, "src"),
		filepath.Join(projectRoot, "lib"),
		projectRoot,
		root,
	}, string(os.PathListSeparator))
	got := ""
	for _, entry := range cmd.Env {
		if strings.HasPrefix(entry, "PYTHONPATH=") {
			got = strings.TrimPrefix(entry, "PYTHONPATH=")
		}
	}
	if got != want {
		t.Fatalf("PYTHONPATH = %q, want %q", got, want)
	}
}

func TestBuildCommandRejectsInvalidDeclaredPythonPaths(t *testing.T) {
	root := t.TempDir()
	projectRoot := filepath.Join(root, "project")
	if err := os.MkdirAll(projectRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	descriptor := "python_paths:\n  - ../outside\n"
	if err := os.WriteFile(filepath.Join(projectRoot, "xdl.project.yaml"), []byte(descriptor), 0o644); err != nil {
		t.Fatal(err)
	}
	r := New(config.Default(), nil, nil)
	r.cfg.ProjectRoot = root
	r.cfg.PythonExecutable = os.Args[0]
	if _, err := r.buildCommand(store.Run{
		Launcher:   "none",
		ConfigJSON: map[string]any{"project_root": projectRoot},
	}); err == nil {
		t.Fatal("expected invalid python_paths to fail")
	}
}

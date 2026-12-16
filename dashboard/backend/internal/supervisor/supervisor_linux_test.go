//go:build linux

package supervisor

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/hostproc"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestMain(m *testing.M) {
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "supervise":
			if err := Serve(os.Args[2]); err != nil {
				fmt.Fprintf(os.Stderr, "supervise: %v\n", err)
				os.Exit(1)
			}
			return
		case "host-once":
			os.Exit(hostOnce(os.Args[2], os.Args[3]))
		}
	}
	os.Exit(m.Run())
}

// hostOnce 模拟一个主服务: 只负责交给 supervisor, 然后立刻退出.
func hostOnce(configPath, runID string) int {
	cfg, err := config.Load(configPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	db, err := store.Open(cfg.DatabasePath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer db.Close()
	manager, err := New(cfg, db)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	run, err := db.GetRun(context.Background(), runID)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if err := manager.Start(context.Background(), run); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

const escapeWorker = `#!/bin/sh
dir=$(dirname "$XDL_DASHBOARD_MANIFEST")
echo $$ > "$dir/worker.pid"
setsid sh -c 'exec 3>&-; echo $$ > "$(dirname "$XDL_DASHBOARD_MANIFEST")/grandchild.pid"; exec sleep 600' >/dev/null 2>&1 &
i=0
while [ $i -lt 6000 ]; do
    i=$((i+1))
    printf 'XDL_EVENT\t{"type":"run_state","payload":{"state":"running","global_step":%d},"reliable":true}\n' "$i"
    sleep 0.05
done
`

const fakeWorker = `#!/bin/sh
dir=$(dirname "$XDL_DASHBOARD_MANIFEST")
echo $$ > "$dir/worker.pid"
i=0
while [ $i -lt 120 ]; do
    i=$((i+1))
    printf 'XDL_EVENT\t{"type":"metrics","payload":{"global_step":%d,"epoch":0,"loss":1.0},"reliable":true,"ts":0}\n' "$i"
    echo "fake step $i"
    sleep 0.1
done
`

func newHarness(t *testing.T) (config.Config, *store.Store, store.Run) {
	return newHarnessWithWorker(t, fakeWorker)
}

func newHarnessWithWorker(t *testing.T, workerScript string) (config.Config, *store.Store, store.Run) {
	return newHarnessForRun(t, workerScript, nil)
}

// newHarnessForRun 允许用例在插入前改 launcher/devices, 用于覆盖分布式 launcher 拓扑.
func newHarnessForRun(t *testing.T, workerScript string, mutate func(*store.Run)) (config.Config, *store.Store, store.Run) {
	t.Helper()
	root := t.TempDir()
	cfg := config.Config{
		ListenAddr:       "127.0.0.1:0",
		DatabasePath:     filepath.Join(root, "dashboard.sqlite"),
		ProjectRoot:      root,
		PythonExecutable: filepath.Join(root, "fake-python"),
		OutputRoot:       filepath.Join(root, "runs"),
		WorkerModule:     "dashboard.worker.train_worker",
	}
	if err := os.WriteFile(cfg.PythonExecutable, []byte(workerScript), 0o755); err != nil {
		t.Fatal(err)
	}
	runDir := filepath.Join(cfg.OutputRoot, "run-1")
	if err := os.MkdirAll(filepath.Join(runDir, "logs"), 0o755); err != nil {
		t.Fatal(err)
	}
	run := store.Run{
		ID: "run-1", TemplateID: "fixture", Status: store.StatusQueued,
		SubmittedAt: time.Now().UTC(), UpdatedAt: time.Now().UTC(),
		ManifestPath: filepath.Join(runDir, "manifest.json"),
		ControlPath:  filepath.Join(runDir, "control.json"),
		OutputDir:    runDir, Launcher: "none",
	}
	if mutate != nil {
		mutate(&run)
	}
	db, err := store.Open(cfg.DatabasePath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	if err := db.InsertRun(context.Background(), run); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	configPath := filepath.Join(root, "config.json")
	if err := os.WriteFile(configPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return cfg, db, run
}

func lastStep(t *testing.T, db *store.Store, runID string) int {
	t.Helper()
	run, err := db.GetRun(context.Background(), runID)
	if err != nil {
		t.Fatal(err)
	}
	return run.LastStep
}

func waitFor(t *testing.T, what string, condition func() bool) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		if condition() {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func readPID(t *testing.T, path string) int {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	return pid
}

// TestWorkerSurvivesDashboardExit 是主路径: 主服务进程退出后, 同一 worker
// 仍在原库推进; 新服务按原 run ID 接回并保留设备占用.
func TestWorkerSurvivesDashboardExit(t *testing.T) {
	cfg, db, run := newHarness(t)
	host := exec.Command(os.Args[0], "host-once", filepath.Join(cfg.ProjectRoot, "config.json"), run.ID)
	host.Stdout, host.Stderr = os.Stdout, os.Stderr
	if err := host.Run(); err != nil {
		t.Fatalf("host: %v", err)
	}
	waitFor(t, "worker pid", func() bool {
		_, err := os.Stat(filepath.Join(run.OutputDir, "worker.pid"))
		return err == nil
	})
	before := lastStep(t, db, run.ID)
	waitFor(t, "step after host exit", func() bool { return lastStep(t, db, run.ID) > before })

	// 新服务: 恢复时不能把 offline 中的 run 标成 interrupted, 也不能重拉.
	server, err := New(cfg, db)
	if err != nil {
		t.Fatal(err)
	}
	items, err := db.SchedulingRuns(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 1 || items[0].ID != run.ID {
		t.Fatalf("scheduling runs: %+v", items)
	}
	if err := server.Reconcile(context.Background(), items[0]); err != nil {
		t.Fatal(err)
	}
	lease, err := db.GetSupervisor(context.Background(), run.ID)
	if err != nil || lease.Released {
		t.Fatalf("lease after recover: %+v %v", lease, err)
	}
	if lease.Worker.PID == 0 {
		t.Fatal("worker identity was never published")
	}
	if err := server.Verify(lease); err != nil {
		t.Fatalf("verify recovered run: %v", err)
	}
	recovered, err := db.GetRun(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if recovered.Status == store.StatusInterrupted {
		t.Fatal("offline run must not be marked interrupted")
	}
	waitFor(t, "step after recovery", func() bool { return lastStep(t, db, run.ID) > before })

	// 同一身份: 接管前后 PID 与启动 token 不变.
	first := lease.Worker
	waitFor(t, "worker identity stable", func() bool {
		current, err := db.GetSupervisor(context.Background(), run.ID)
		return err == nil && current.Worker == first
	})
	if err := server.Stop(context.Background(), lease); err != nil {
		t.Fatalf("force stop: %v", err)
	}
	waitFor(t, "terminal release", func() bool {
		current, err := db.GetSupervisor(context.Background(), run.ID)
		return err == nil && current.Released
	})
	finished, err := db.GetRun(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if finished.Status != store.StatusKilled {
		t.Fatalf("final status %q", finished.Status)
	}
}

// TestDescendantKeepsReservation 覆盖根进程退出但训练后代仍存活的情况:
// 此时不得判定训练树已退出, 不得释放设备占用, 也不得把 run 标成 interrupted.
func TestDescendantKeepsReservation(t *testing.T) {
	cfg, db, run := newHarnessWithWorker(t, escapeWorker)
	host := exec.Command(os.Args[0], "host-once", filepath.Join(cfg.ProjectRoot, "config.json"), run.ID)
	host.Stdout, host.Stderr = os.Stdout, os.Stderr
	if err := host.Run(); err != nil {
		t.Fatalf("host: %v", err)
	}
	waitFor(t, "worker pid", func() bool {
		_, err := os.Stat(filepath.Join(run.OutputDir, "worker.pid"))
		return err == nil
	})
	grandchild := readPID(t, filepath.Join(run.OutputDir, "grandchild.pid"))
	t.Cleanup(func() { _ = syscall.Kill(-grandchild, syscall.SIGKILL) })
	lease, err := db.GetSupervisor(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, "grandchild alive", func() bool { _, err := os.Stat(fmt.Sprintf("/proc/%d", grandchild)); return err == nil })

	// 模拟 supervisor 与 worker 根进程同时消失, 后代被 reparent 且不持有 run 锁.
	if err := syscall.Kill(lease.Supervisor.PID, syscall.SIGKILL); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Kill(lease.Worker.PID, syscall.SIGKILL); err != nil && err != syscall.ESRCH {
		t.Fatal(err)
	}
	waitFor(t, "roots gone", func() bool {
		return !hostproc.Matches(lease.Supervisor) && !hostproc.Matches(lease.Worker)
	})

	manager, err := New(cfg, db)
	if err != nil {
		t.Fatal(err)
	}
	items, err := db.SchedulingRuns(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 1 {
		t.Fatalf("scheduling runs: %+v", items)
	}
	if err := manager.Reconcile(context.Background(), items[0]); err != nil {
		t.Fatal(err)
	}
	retained, err := db.GetSupervisor(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if retained.Released {
		t.Fatal("reservation released while a descendant process is still alive")
	}
	surviving, err := db.GetRun(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if surviving.Status == store.StatusInterrupted {
		t.Fatalf("run marked %q while the training tree is alive", surviving.Status)
	}
	if !strings.Contains(surviving.ErrorMessage, "training tree is still alive") {
		t.Fatalf("diagnostic message %q", surviving.ErrorMessage)
	}
	// 调度器据此保留 CPU/GPU 占用: 未释放的占用才会让同槽位排队任务继续等待.
	scheduled, err := db.SchedulingRuns(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(scheduled) != 1 || scheduled[0].Supervisor.Released {
		t.Fatalf("scheduler would see a free slot: %+v", scheduled)
	}

	// 后代真正退出后才允许释放, 并给出 interrupted 终态.
	if err := syscall.Kill(-grandchild, syscall.SIGKILL); err != nil && err != syscall.ESRCH {
		t.Fatal(err)
	}
	waitFor(t, "grandchild gone", func() bool {
		_, err := os.Stat(fmt.Sprintf("/proc/%d", grandchild))
		return err != nil
	})
	lease, err = db.GetSupervisor(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if err := manager.Reconcile(context.Background(), store.ScheduledRun{Run: run, Supervisor: lease}); err != nil {
		t.Fatal(err)
	}
	final, err := db.GetSupervisor(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !final.Released {
		t.Fatal("reservation must be released once the whole tree exited")
	}
	recovered, err := db.GetRun(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if recovered.Status != store.StatusInterrupted {
		t.Fatalf("status %q", recovered.Status)
	}
}

// TestInterruptedHandoffIsReported 覆盖启动身份发布之前的交接窗口.
func TestInterruptedHandoffIsReported(t *testing.T) {
	cfg, db, run := newHarness(t)
	server, err := New(cfg, db)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.ClaimRun(context.Background(), run.ID, store.RunSupervisor{Version: 1, Generation: "gen", BootID: server.boot}); err != nil {
		t.Fatal(err)
	}
	items, err := db.SchedulingRuns(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if err := server.Reconcile(context.Background(), items[0]); err != nil {
		t.Fatal(err)
	}
	current, err := db.GetSupervisor(context.Background(), run.ID)
	if err != nil || !current.Released {
		t.Fatalf("handoff without supervisor must be released: %+v %v", current, err)
	}
	recovered, err := db.GetRun(context.Background(), run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if recovered.Status != store.StatusInterrupted {
		t.Fatalf("status %q", recovered.Status)
	}
}

// TestIdentityMismatchIsNotSignaled 确保不信任数据库里的裸 PID.
func TestIdentityMismatchIsNotSignaled(t *testing.T) {
	cfg, db, run := newHarness(t)
	server, err := New(cfg, db)
	if err != nil {
		t.Fatal(err)
	}
	forged := store.RunSupervisor{Version: 1, Generation: "gen", BootID: server.boot,
		Supervisor: store.ProcessIdentity{PID: os.Getpid(), Start: "0"}, Worker: store.ProcessIdentity{PID: os.Getpid(), Start: "0"}}
	if err := server.Stop(context.Background(), forged); err == nil {
		t.Fatal("expected identity mismatch error")
	}
	if err := server.Verify(forged); err == nil {
		t.Fatal("expected verify failure")
	}
	if _, err := db.GetSupervisor(context.Background(), run.ID); err != sql.ErrNoRows {
		t.Fatalf("unexpected lease: %v", err)
	}
}

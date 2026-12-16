//go:build linux

package supervisor

import (
	"bufio"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/xlong-c/xdl-dashboard/internal/hostproc"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

// fakeLauncher 模拟 torchrun/accelerate: launcher 自己不是训练进程, 它派生
// 每个 rank; rank 与 launcher 同进程组, 并继承 run manifest 环境变量.
const fakeLauncher = `#!/bin/sh
dir=$(dirname "$XDL_DASHBOARD_MANIFEST")
echo $$ > "$dir/worker.pid"
: > "$dir/ranks.pid"
for rank in 0 1; do
    sh -c 'while :; do sleep 0.2; done' &
    echo $! >> "$dir/ranks.pid"
done
printf 'XDL_EVENT\t{"type":"run_state","payload":{"state":"running","global_step":0,"total_train_steps":6000},"reliable":true}\n'
i=0
while [ $i -lt 6000 ]; do
    i=$((i+1))
    printf 'XDL_EVENT\t{"type":"metrics","payload":{"global_step":%d,"epoch":0,"loss":1.0},"reliable":true}\n' "$i"
    sleep 0.01
done
wait
`

func readPIDs(t *testing.T, path string) []int {
	t.Helper()
	file, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer file.Close()
	var pids []int
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		if pid, err := strconv.Atoi(strings.TrimSpace(scanner.Text())); err == nil {
			pids = append(pids, pid)
		}
	}
	return pids
}

func currentStart(pid int) string {
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return ""
	}
	text := string(data)
	fields := strings.Fields(text[strings.LastIndex(text, ")")+1:])
	if len(fields) < 20 {
		return ""
	}
	return fields[19]
}

func alive(pid int) bool {
	start := currentStart(pid)
	if start == "" {
		return false
	}
	return hostproc.Matches(store.ProcessIdentity{PID: pid, Start: start})
}

func killPID(t *testing.T, pid int) {
	t.Helper()
	if err := exec.Command("kill", "-9", strconv.Itoa(pid)).Run(); err != nil {
		t.Fatalf("kill %d: %v", pid, err)
	}
}

// TestLauncherRankTreeKeepsReservation 覆盖分布式 launcher 拓扑 (无需 GPU):
// rank 是 launcher 的子进程; 强杀 supervisor 和 launcher 后 rank 仍在推进,
// 此时不得释放设备占用; 只有整棵 rank 树都退出才允许释放.
func TestLauncherRankTreeKeepsReservation(t *testing.T) {
	cfg, db, run := newHarnessForRun(t, fakeLauncher, func(run *store.Run) {
		run.Launcher = "torchrun"
		run.Devices = []int{0, 1}
	})
	ctx := context.Background()
	manager, err := New(cfg, db)
	if err != nil {
		t.Fatal(err)
	}
	ranksPath := filepath.Join(run.OutputDir, "ranks.pid")
	t.Cleanup(func() {
		for _, pid := range readPIDs(t, ranksPath) {
			_ = exec.Command("kill", "-9", strconv.Itoa(pid)).Run()
		}
	})
	if err := manager.Start(ctx, run); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "launcher and ranks", func() bool {
		return len(readPIDs(t, ranksPath)) == 2 && lastStep(t, db, run.ID) > 0
	})
	lease, err := db.GetSupervisor(ctx, run.ID)
	if err != nil || lease.Worker.PID == 0 {
		t.Fatalf("lease: %+v %v", lease, err)
	}
	ranks := readPIDs(t, ranksPath)
	for _, pid := range ranks {
		if !alive(pid) {
			t.Fatalf("rank %d is not running", pid)
		}
	}

	// 只杀 supervisor 和 launcher, 保留同进程组的 rank, 模拟记录侧全灭但训练仍在跑.
	killPID(t, lease.Supervisor.PID)
	killPID(t, lease.Worker.PID)
	waitFor(t, "supervisor gone", func() bool { return !alive(lease.Supervisor.PID) })
	for _, pid := range ranks {
		if !alive(pid) {
			t.Fatalf("rank %d died with the launcher; the fixture no longer covers the case", pid)
		}
	}
	items, err := db.SchedulingRuns(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 1 {
		t.Fatalf("scheduling runs: %+v", items)
	}
	if err := manager.Reconcile(ctx, items[0]); err != nil {
		t.Fatal(err)
	}
	retained, err := db.GetSupervisor(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if retained.Released {
		t.Fatal("reservation was released while rank processes are still alive")
	}
	current, err := db.GetRun(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if current.Status == store.StatusInterrupted {
		t.Fatal("run was marked interrupted while its rank tree is still running")
	}
	if !strings.Contains(current.ErrorMessage, "reservation retained") {
		t.Fatalf("missing diagnostic, got %q", current.ErrorMessage)
	}

	// 训练树真正退出后才允许释放; 连同 rank 的孙进程一起按进程组终止.
	if err := unix.Kill(-retained.PGID, unix.SIGKILL); err != nil && err != unix.ESRCH {
		t.Fatalf("kill process group: %v", err)
	}
	waitFor(t, "training tree gone", func() bool {
		stillAlive, _, err := hostproc.TreeAlive(retained.PGID, retained.Supervisor.PID, run.ManifestPath)
		return err == nil && !stillAlive
	})
	if err := manager.Reconcile(ctx, items[0]); err != nil {
		t.Fatal(err)
	}
	released, err := db.GetSupervisor(ctx, run.ID)
	if err != nil || !released.Released {
		t.Fatalf("reservation must be released once the tree is gone: %+v %v", released, err)
	}
	final, err := db.GetRun(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if final.Status != store.StatusInterrupted {
		t.Fatalf("final status %q", final.Status)
	}
}

// TestLauncherForceStopReclaimsRanks 覆盖 launcher 模式下的强制终止:
// 一次信号覆盖整个进程组, rank 不得残留, 终态为 killed 且占用释放.
func TestLauncherForceStopReclaimsRanks(t *testing.T) {
	cfg, db, run := newHarnessForRun(t, fakeLauncher, func(run *store.Run) {
		run.Launcher = "torchrun"
		run.Devices = []int{0, 1}
	})
	ctx := context.Background()
	manager, err := New(cfg, db)
	if err != nil {
		t.Fatal(err)
	}
	ranksPath := filepath.Join(run.OutputDir, "ranks.pid")
	t.Cleanup(func() {
		for _, pid := range readPIDs(t, ranksPath) {
			_ = exec.Command("kill", "-9", strconv.Itoa(pid)).Run()
		}
	})
	if err := manager.Start(ctx, run); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "launcher and ranks", func() bool {
		return len(readPIDs(t, ranksPath)) == 2 && lastStep(t, db, run.ID) > 0
	})
	lease, err := db.GetSupervisor(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	ranks := readPIDs(t, ranksPath)
	if err := manager.Stop(ctx, lease); err != nil {
		t.Fatalf("force stop: %v", err)
	}
	waitFor(t, "terminal release", func() bool {
		current, err := db.GetSupervisor(ctx, run.ID)
		return err == nil && current.Released
	})
	for _, pid := range ranks {
		if alive(pid) {
			t.Fatalf("rank %d survived force stop", pid)
		}
	}
	// supervisor 提交终态后还需要一点时间自行退出.
	waitFor(t, "supervisor exit", func() bool { return !alive(lease.Supervisor.PID) })
	if stillAlive, evidence, err := hostproc.TreeAlive(lease.PGID, lease.Supervisor.PID, run.ManifestPath); err != nil {
		t.Fatalf("inspect tree: %v", err)
	} else if stillAlive {
		t.Fatalf("training tree still alive after force stop (%s)", evidence)
	}
	final, err := db.GetRun(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if final.Status != store.StatusKilled {
		t.Fatalf("final status %q", final.Status)
	}
}

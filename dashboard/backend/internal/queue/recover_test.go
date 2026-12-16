package queue

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type fakeSupervisor struct {
	reconciled []store.ScheduledRun
	verified   map[string]error
	stopped    []string
	started    []string
}

func (f *fakeSupervisor) Start(_ context.Context, run store.Run) error {
	f.started = append(f.started, run.ID)
	return nil
}

func (f *fakeSupervisor) Reconcile(_ context.Context, item store.ScheduledRun) error {
	f.reconciled = append(f.reconciled, item)
	return nil
}

func (f *fakeSupervisor) Verify(lease store.RunSupervisor) error {
	if f.verified != nil {
		return f.verified[lease.Generation]
	}
	return nil
}

func (f *fakeSupervisor) Stop(_ context.Context, lease store.RunSupervisor) error {
	if f.verified != nil {
		if err := f.verified[lease.Generation]; err != nil {
			return err
		}
	}
	f.stopped = append(f.stopped, lease.Generation)
	return nil
}

func (f *fakeSupervisor) ProcessID(lease store.RunSupervisor) int { return lease.Worker.PID }

func managedRun(t *testing.T, db *store.Store, id, status string, devices []int, generation string) store.Run {
	t.Helper()
	now := time.Now().UTC()
	dir := filepath.Join(t.TempDir(), id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	insertStatus := status
	if generation != "" {
		insertStatus = store.StatusQueued
	}
	run := store.Run{
		ID: id, TemplateID: "demo", Status: insertStatus, SubmittedAt: now, UpdatedAt: now,
		ManifestPath: filepath.Join(dir, "manifest.json"),
		ControlPath:  filepath.Join(dir, "control.json"),
		OutputDir:    dir, Launcher: "none", Devices: devices,
	}
	if err := db.InsertRun(context.Background(), run); err != nil {
		t.Fatal(err)
	}
	if generation != "" {
		if err := db.ClaimRun(context.Background(), id, store.RunSupervisor{
			Version: 1, Generation: generation, BootID: "boot",
		}); err != nil {
			t.Fatal(err)
		}
		if err := db.SetSupervisor(context.Background(), id, generation, store.ProcessIdentity{PID: 4242, Start: "17"}); err != nil {
			t.Fatal(err)
		}
		if err := db.SetManagedWorker(context.Background(), id, generation, store.ProcessIdentity{PID: 4343, Start: "19"}); err != nil {
			t.Fatal(err)
		}
		if err := db.UpdateRunStatus(context.Background(), id, status, ""); err != nil {
			t.Fatal(err)
		}
	}
	return run
}

// TestRecoverManagedRuns 覆盖停机后的对账: 活跃 run 不重拉, 设备占用保留,
// 暂停态不变, 历史超过 1,000 条仍能找到.
func TestRecoverManagedRuns(t *testing.T) {
	manager, db, _ := newTestManager(t)
	supervisor := &fakeSupervisor{}
	manager.SetSupervisor(supervisor)

	ctx := context.Background()
	for index := 0; index < 1005; index++ {
		run := store.Run{
			ID: fmt.Sprintf("history-%04d", index), TemplateID: "demo", Status: store.StatusSucceeded,
			SubmittedAt: time.Now().UTC().Add(-time.Duration(index) * time.Second),
			UpdatedAt:   time.Now().UTC(),
		}
		if err := db.InsertRun(ctx, run); err != nil {
			t.Fatal(err)
		}
	}
	paused := managedRun(t, db, "paused-run", store.StatusPaused, []int{0}, "gen-paused")
	managedRun(t, db, "cpu-run", store.StatusRunning, nil, "gen-cpu")
	queuedGPU := managedRun(t, db, "queued-gpu", store.StatusQueued, []int{0}, "")
	legacy := managedRun(t, db, "legacy-run", store.StatusRunning, nil, "")

	if err := manager.Recover(ctx); err != nil {
		t.Fatal(err)
	}
	if len(supervisor.started) != 0 {
		t.Fatalf("recovery must not relaunch runs: %v", supervisor.started)
	}
	if len(supervisor.reconciled) != 2 {
		t.Fatalf("reconciled: %+v", supervisor.reconciled)
	}
	manager.mu.Lock()
	owner := manager.deviceOwner[0]
	_, cpuActive := manager.active["cpu-run"]
	_, pausedActive := manager.active["paused-run"]
	pending := len(manager.pending)
	manager.mu.Unlock()
	if owner != "paused-run" || !cpuActive || !pausedActive {
		t.Fatalf("reservations: owner=%q cpu=%v paused=%v", owner, cpuActive, pausedActive)
	}
	if pending != 1 {
		t.Fatalf("queued run must wait for the busy device, pending=%d", pending)
	}
	if supervisor.started != nil {
		t.Fatalf("queued GPU run must not start while device 0 is held: %v", supervisor.started)
	}
	recovered, err := db.GetRun(ctx, paused.ID)
	if err != nil {
		t.Fatal(err)
	}
	if recovered.Status != store.StatusPaused {
		t.Fatalf("paused run changed to %q", recovered.Status)
	}
	old, err := db.GetRun(ctx, legacy.ID)
	if err != nil {
		t.Fatal(err)
	}
	if old.Status != store.StatusInterrupted {
		t.Fatalf("legacy run status %q", old.Status)
	}
	if queuedGPU.Status != store.StatusQueued {
		t.Fatalf("fixture status %q", queuedGPU.Status)
	}
}

// TestRecoverWithoutSupervisionMarksManagedRuns 覆盖非 Linux 非托管模式:
// 无法核验托管 run 时不得假装接回, 必须标状态并释放占用, 让队列继续可用.
func TestRecoverWithoutSupervisionMarksManagedRuns(t *testing.T) {
	manager, db, _ := newTestManager(t)
	ctx := context.Background()
	run := managedRun(t, db, "orphan-run", store.StatusRunning, nil, "gen-orphan")
	if err := manager.Recover(ctx); err != nil {
		t.Fatal(err)
	}
	current, err := db.GetSupervisor(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !current.Released {
		t.Fatal("unsupervised platform must release the reservation")
	}
	recovered, err := db.GetRun(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if recovered.Status != store.StatusInterrupted {
		t.Fatalf("status %q", recovered.Status)
	}
}

// TestControlSequenceContinuesAfterRestart 覆盖控制序号从持久文件继续.
func TestControlSequenceContinuesAfterRestart(t *testing.T) {
	manager, db, _ := newTestManager(t)
	supervisor := &fakeSupervisor{verified: map[string]error{}}
	manager.SetSupervisor(supervisor)
	ctx := context.Background()
	run := managedRun(t, db, "control-run", store.StatusRunning, nil, "gen-control")
	payload, err := json.Marshal(map[string]any{"seq": 7, "command": "resume"})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(run.ControlPath, payload, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := manager.Control(ctx, run.ID, "pause"); err != nil {
		t.Fatal(err)
	}
	var written struct {
		Sequence int64  `json:"seq"`
		Command  string `json:"command"`
	}
	data, err := os.ReadFile(run.ControlPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &written); err != nil {
		t.Fatal(err)
	}
	if written.Sequence != 8 || written.Command != "pause" {
		t.Fatalf("control after restart: %+v", written)
	}
	updated, err := db.GetRun(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if updated.Status != store.StatusPauseRequested {
		t.Fatalf("status %q", updated.Status)
	}
	// 身份错配时不发信号.
	supervisor.verified["gen-control"] = fmt.Errorf("identity mismatch")
	if err := manager.Control(ctx, run.ID, "kill"); err == nil {
		t.Fatal("expected verify failure before force stop")
	}
	if len(supervisor.stopped) != 0 {
		t.Fatalf("stopped %v", supervisor.stopped)
	}
}

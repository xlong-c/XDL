package queue

import (
	"context"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type recordingQueueSupervisor struct {
	fakeSupervisor
	starts chan string
}

func (f *recordingQueueSupervisor) Start(_ context.Context, run store.Run) error {
	f.starts <- run.ID
	return nil
}

func TestQueueSnapshotMatchesDispatchAcrossEightGPUsAndCPU(t *testing.T) {
	m, _, _ := newTestManager(t)
	m.cfg.MaxParallelRuns = 0
	supervisor := &recordingQueueSupervisor{starts: make(chan string, 8)}
	m.SetSupervisor(supervisor)
	queued := func(id string, devices ...int) store.Run {
		return store.Run{ID: id, Devices: devices, Status: store.StatusQueued}
	}
	// B overlaps A. C, D and E may pass B and finish filling the eight cards.
	a, b := queued("gpu-a", 0, 1), queued("gpu-b", 0, 1)
	c, d, e := queued("gpu-c", 2, 3), queued("gpu-d", 4, 5), queued("gpu-e", 6, 7)
	cpuA, cpuB := queued("cpu-a"), queued("cpu-b")
	m.pending = []store.Run{a, b, cpuA, c, cpuB, d, e}
	positions := m.QueueSnapshot(t.Context(), []store.Run{e, cpuB, d, c, cpuA, b, a})
	for i, run := range m.pending {
		if got := positions[run.ID]; got.Position != i+1 || got.EstimatedStart != "" {
			t.Fatalf("initial position for %s = %+v", run.ID, got)
		}
	}
	assertStarts := func(want ...string) {
		t.Helper()
		m.launches.Wait()
		var got []string
		for len(supervisor.starts) > 0 {
			got = append(got, <-supervisor.starts)
		}
		slices.Sort(got)
		if !slices.Equal(got, want) {
			t.Fatalf("dispatch starts %v, want %v", got, want)
		}
	}
	m.dispatch()
	assertStarts("cpu-a", "gpu-a", "gpu-c", "gpu-d", "gpu-e")
	if want := map[int]string{0: a.ID, 1: a.ID, 2: c.ID, 3: c.ID, 4: d.ID, 5: d.ID, 6: e.ID, 7: e.ID}; !reflect.DeepEqual(m.deviceOwner, want) {
		t.Fatalf("GPU owners = %v, want %v", m.deviceOwner, want)
	}
	positions = m.QueueSnapshot(t.Context(), []store.Run{cpuB, a, b})
	if len(positions) != 2 || positions[b.ID].Position != 1 || positions[cpuB.ID].Position != 2 {
		t.Fatalf("remaining positions = %+v", positions)
	}
	if visible := m.QueueSnapshot(t.Context(), []store.Run{cpuB}); len(visible) != 1 || visible[cpuB.ID].Position != 2 {
		t.Fatalf("scope must not renumber actual global position: %+v", visible)
	}
	m.onRunnerExit(cpuA.ID)
	assertStarts("cpu-b")
	m.onRunnerExit(a.ID)
	assertStarts("gpu-b")
}

func TestForecastStartsUsesProgressAndKnownReleases(t *testing.T) {
	now := time.Date(2026, 12, 18, 10, 0, 0, 0, time.UTC)
	finished := now.Add(-time.Hour)
	started := finished.Add(-10 * time.Minute)
	gpu := store.Run{ID: "now", WorkflowSnapshotHash: "demo", Launcher: "torchrun", Devices: []int{0, 1}, Status: store.StatusRunning, LastStep: 80, TotalTrainSteps: 100, UpdatedAt: now}
	history := gpu
	history.ID, history.Status, history.LastStep, history.StartedAt, history.FinishedAt = "history", store.StatusSucceeded, 100, &started, &finished
	first, second := gpu, gpu
	first.ID, second.ID = "first", "second"
	paused := store.Run{ID: "cpu-paused", Status: store.StatusPaused}
	cpu := store.Run{ID: "cpu-queued", Status: store.StatusQueued}
	got := forecastStarts(now, []store.Run{cpu, first, second}, []store.Run{gpu, paused}, []store.Run{history}, 2)
	if want := map[string]time.Time{"first": now.Add(2 * time.Minute), "second": now.Add(12 * time.Minute)}; !reflect.DeepEqual(got, want) {
		t.Fatalf("forecast = %v, want %v", got, want)
	}
	if got := forecastStarts(now, []store.Run{first}, []store.Run{gpu, paused}, []store.Run{history}, 1); len(got) != 0 {
		t.Fatalf("unknown CPU lease consumes the global cap: %v", got)
	}
	if got := forecastStarts(now.Add(3*time.Minute), []store.Run{first}, []store.Run{gpu}, []store.Run{history}, 0); len(got) != 0 {
		t.Fatalf("missed releases must not be pushed forward without fresh progress: %v", got)
	}
	history.ParentRunID = "checkpoint-parent"
	if got := forecastStarts(now, []store.Run{first}, []store.Run{gpu}, []store.Run{history}, 0); len(got) != 0 {
		t.Fatalf("resumed cumulative steps must not be used as fresh throughput: %v", got)
	}
}

func TestQueueSnapshotIncludesCoarseTimeFromPersistedProgress(t *testing.T) {
	m, db, _ := newTestManager(t)
	now := time.Now().UTC()
	job := store.Run{ID: "running", WorkflowSnapshotHash: "demo", Launcher: "none", Status: store.StatusQueued, SubmittedAt: now, UpdatedAt: now, Devices: []int{1}}
	old := job
	old.ID = "history"
	if err := db.InsertRun(t.Context(), old); err != nil {
		t.Fatal(err)
	}
	if err := db.InsertRun(t.Context(), job); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{old.ID, job.ID} {
		if err := db.UpdateRunStatus(t.Context(), id, store.StatusRunning, ""); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.UpdateProgress(t.Context(), old.ID, 10, 1, 10); err != nil {
		t.Fatal(err)
	}
	// Create distinct persisted start/finish timestamps even on coarse Windows clocks.
	time.Sleep(20 * time.Millisecond)
	if err := db.UpdateRunStatus(t.Context(), old.ID, store.StatusSucceeded, ""); err != nil {
		t.Fatal(err)
	}
	if err := db.UpdateProgress(t.Context(), job.ID, 4, 1, 10000); err != nil {
		t.Fatal(err)
	}
	m.reserveLocked(job)
	queued := job
	queued.ID = "queued"
	m.pending = []store.Run{queued}
	entry := m.QueueSnapshot(t.Context(), []store.Run{queued})[queued.ID]
	at, err := time.Parse(time.RFC3339, entry.EstimatedStart)
	if entry.Position != 1 || err != nil || at.Second() != 0 || !at.After(now) {
		t.Fatalf("entry = %+v (parse: %v)", entry, err)
	}
}

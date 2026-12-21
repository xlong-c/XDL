//go:build linux

package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

//go:embed testdata/nccl_probe.py
var ncclProbe string

type ncclRankProgress struct {
	PID            int    `json:"pid"`
	Step           int    `json:"step"`
	Rank           int    `json:"rank"`
	LocalRank      int    `json:"local_rank"`
	CUDADevice     int    `json:"cuda_device"`
	VisibleDevices string `json:"visible_devices"`
	Backend        string `json:"backend"`
}

func TestDashboardNCCLMultiRankRestart(t *testing.T) {
	launcher := os.Getenv("XDL_DASHBOARD_NCCL_LAUNCHER")
	if launcher == "" {
		t.Skip("opt in on a dedicated Linux host with >=2 NVIDIA GPUs: XDL_DASHBOARD_NCCL_LAUNCHER=torchrun or accelerate")
	}
	if launcher != "torchrun" && launcher != "accelerate" {
		t.Fatalf("unknown NCCL launcher %q", launcher)
	}
	python := os.Getenv("XDL_DASHBOARD_E2E_PYTHON")
	if python == "" {
		t.Fatal("set XDL_DASHBOARD_E2E_PYTHON to an absolute CUDA-enabled interpreter")
	}
	if !filepath.IsAbs(python) {
		t.Fatal("XDL_DASHBOARD_E2E_PYTHON must be absolute")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Minute)
	defer cancel()
	preflight := "import torch; assert torch.cuda.device_count() >= 2, 'requires two CUDA devices'; assert torch.distributed.is_nccl_available(), 'requires NCCL'"
	if launcher == "accelerate" {
		preflight += "; import accelerate"
	}
	check := exec.CommandContext(ctx, python, "-c", preflight)
	check.Env = append(os.Environ(), "CUDA_VISIBLE_DEVICES=0,1")
	if output, err := check.CombinedOutput(); err != nil {
		t.Fatalf("NCCL preflight failed: %v\n%s", err, output)
	}
	harness := newConfiguredRestartHarness(t, func(root string, cfg map[string]any, run *store.Run) {
		writeFile(t, filepath.Join(root, "project", "nccl_probe.py"), ncclProbe)
		cfg["python_executable"], cfg["worker_module"] = python, "nccl_probe"
		run.Devices, run.Launcher = []int{0, 1}, launcher
	})
	database, err := store.Open(harness.dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	const runID = "restart-run"
	var rankDir string
	if run, err := database.GetRun(ctx, runID); err != nil {
		t.Fatal(err)
	} else {
		rankDir = run.OutputDir
	}
	readRank := func(rank int) (progress ncclRankProgress, ok bool) {
		blob, err := os.ReadFile(filepath.Join(rankDir, fmt.Sprintf("nccl-rank-%d.json", rank)))
		ok = err == nil && json.Unmarshal(blob, &progress) == nil
		return progress, ok
	}
	client := &http.Client{Timeout: 5 * time.Second}
	forceStop := func() (int, error) {
		response, err := client.Post(harness.base()+"/api/runs/"+runID+"/actions/kill", "application/json", nil)
		if err != nil {
			return 0, err
		}
		response.Body.Close()
		return response.StatusCode, nil
	}
	finished := false
	t.Cleanup(func() {
		if !finished {
			// Cleanup also works if an assertion failed during the offline window.
			if harness.process == nil {
				_, _ = harness.start(t)
			}
			_, _ = forceStop()
		}
		if harness.process != nil {
			harness.stop(t)
		}
	})
	firstPID, err := harness.start(t)
	if err != nil || firstPID <= 0 {
		t.Fatalf("start: %d, %v", firstPID, err)
	}
	var before [2]ncclRankProgress
	var tokens [2]string
	waitFor(t, "two NCCL ranks and database progress", 90*time.Second, func() bool {
		for rank := range before {
			progress, ok := readRank(rank)
			if !ok || progress.PID <= 0 || progress.Step <= 0 {
				return false
			}
			before[rank], tokens[rank] = progress, processStart(progress.PID)
		}
		run, err := database.GetRun(ctx, runID)
		return err == nil && run.LastStep > 0
	})
	for rank, progress := range before {
		if progress.Backend != "nccl" || progress.Rank != rank || progress.LocalRank != rank || progress.CUDADevice != rank ||
			progress.VisibleDevices != "0,1" || tokens[rank] == "" || before[0].PID == before[1].PID {
			t.Fatalf("rank %d not using its expected GPU or NCCL backend: %+v", rank, progress)
		}
	}
	lease, err := database.GetSupervisor(ctx, runID)
	if err != nil || lease.Released || lease.Worker.PID <= 0 || processStart(lease.Worker.PID) != lease.Worker.Start {
		t.Fatalf("launcher lease: %+v, %v", lease, err)
	}
	harness.stop(t)
	if response, err := client.Get(harness.base() + "/api/health"); err == nil {
		response.Body.Close()
		t.Fatal("dashboard is still serving while offline")
	}
	var offline [2]ncclRankProgress
	waitFor(t, "offline NCCL training progress on both original ranks", 30*time.Second, func() bool {
		for rank := range before {
			progress, ok := readRank(rank)
			if !ok || progress.PID != before[rank].PID || processStart(progress.PID) != tokens[rank] || progress.Step <= before[rank].Step {
				return false
			}
			offline[rank] = progress
		}
		return true
	})
	secondPID, err := harness.start(t)
	if err != nil || secondPID <= 0 || secondPID == firstPID {
		t.Fatalf("new dashboard: %d -> %d, %v", firstPID, secondPID, err)
	}
	waitFor(t, "same run and lease after dashboard restart", 30*time.Second, func() bool {
		runs, runErr := database.ListRuns(ctx, 10)
		current, leaseErr := database.GetSupervisor(ctx, runID)
		return runErr == nil && leaseErr == nil && len(runs) == 1 && runs[0].ID == runID && runs[0].Status == store.StatusRunning &&
			runs[0].LastStep >= offline[0].Step && !current.Released && current.Worker == lease.Worker
	})
	if status, err := forceStop(); err != nil || status != http.StatusAccepted {
		t.Fatalf("kill after restart: %d, %v", status, err)
	}
	waitFor(t, "killed run and reservation released after original ranks exit", 40*time.Second, func() bool {
		run, runErr := database.GetRun(ctx, runID)
		current, leaseErr := database.GetSupervisor(ctx, runID)
		return runErr == nil && leaseErr == nil && run.Status == store.StatusKilled && current.Released &&
			processStart(before[0].PID) != tokens[0] && processStart(before[1].PID) != tokens[1]
	})
	finished = true
	t.Logf("%s captured main %d -> %d, launcher %d/%s, run %s, NCCL rank steps %d -> %d and %d -> %d",
		launcher, firstPID, secondPID, lease.Worker.PID, lease.Worker.Start, runID, before[0].Step, offline[0].Step, before[1].Step, offline[1].Step)
}

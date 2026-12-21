package queue

import (
	"context"
	"encoding/json"
	"slices"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type QueueEntry struct {
	Position       int
	EstimatedStart string
}

// QueueSnapshot returns global dispatch positions for the requested queued runs.
func (m *Manager) QueueSnapshot(ctx context.Context, runs []store.Run) map[string]QueueEntry {
	wanted := make(map[string]store.Run)
	for _, run := range runs {
		if run.Status == store.StatusQueued {
			wanted[run.ID] = run
		}
	}
	if len(wanted) == 0 {
		return nil
	}
	m.mu.Lock()
	pending := slices.Clone(m.pending)
	active := make([]store.Run, 0, len(m.active))
	for _, run := range m.active {
		active = append(active, run)
	}
	stopped := m.stopped
	m.mu.Unlock()
	entries := make(map[string]QueueEntry)
	for index, run := range pending {
		if persisted, ok := wanted[run.ID]; ok {
			entries[run.ID] = QueueEntry{Position: index + 1}
			// Recovered pending items may only contain the scheduling fields.
			pending[index] = persisted
		}
	}
	if len(entries) == 0 || stopped || len(active) == 0 {
		return entries
	}
	// Missing history only degrades the optional forecast, not queue positions.
	history, err := m.database.QueueHistory(ctx)
	if err != nil || len(history) == 0 {
		return entries
	}
	for i := range active {
		if run, err := m.database.GetRun(ctx, active[i].ID); err == nil {
			active[i] = run
		}
	}
	now := time.Now().UTC()
	for id, at := range forecastStarts(now, pending, active, history, m.cfg.MaxParallelRuns) {
		if entry, ok := entries[id]; ok {
			entry.EstimatedStart = at.Add(time.Minute - time.Nanosecond).Truncate(time.Minute).Format(time.RFC3339)
			entries[id] = entry
		}
	}
	return entries
}

func canAllocate(run store.Run, maxParallel, active int, cpuBusy bool, owners map[int]string) bool {
	if (maxParallel > 0 && active >= maxParallel) || (len(run.Devices) == 0 && cpuBusy) {
		return false
	}
	for _, device := range run.Devices {
		if _, busy := owners[device]; busy {
			return false
		}
	}
	return true
}

type timing struct {
	perStep time.Duration
	total   time.Duration
}

func isCheckpointResume(run store.Run) bool {
	rerun, _ := run.ConfigJSON["rerun_from_run_id"].(string)
	return run.ParentRunID != "" && rerun == ""
}

// Require the same recorded workload and device IDs; different cards can have different throughput.
func timingKey(run store.Run) string {
	var workload any
	switch {
	case run.WorkflowSnapshotHash != "":
		workload = []any{"workflow", run.WorkflowSnapshotHash}
	case run.TemplateID != "":
		revision, _ := run.ConfigJSON["template_revision"].(string)
		params, ok := run.ConfigJSON["resolved_parameters"].(map[string]any)
		if revision == "" || !ok {
			return ""
		}
		workload = []any{"template", run.TemplateID, revision, params}
	default:
		digest, _ := run.ConfigJSON["script_sha256"].(string)
		if digest == "" {
			return ""
		}
		workload = []any{"script", digest, run.ConfigJSON["yaml_sha256"], run.ConfigJSON["max_epochs"], run.ConfigJSON["overrides"], run.ConfigJSON["yaml_overrides"]}
	}
	project := run.ProjectID
	if project == "" {
		project = store.DefaultProjectID
	}
	devices := append([]int{}, run.Devices...)
	slices.Sort(devices)
	key, err := json.Marshal([]any{project, run.Launcher, devices, workload})
	if err != nil {
		return ""
	}
	return string(key)
}

func historyTimings(history []store.Run) map[string]timing {
	type samples struct{ perStep, total []time.Duration }
	byWorkload := make(map[string]samples)
	for _, run := range history {
		if run.Status != store.StatusSucceeded || isCheckpointResume(run) || run.StartedAt == nil || run.FinishedAt == nil || run.LastStep <= 0 {
			continue
		}
		key := timingKey(run)
		elapsed := run.FinishedAt.Sub(*run.StartedAt)
		if key == "" || elapsed <= 0 {
			continue
		}
		sample := byWorkload[key]
		sample.perStep = append(sample.perStep, elapsed/time.Duration(run.LastStep))
		sample.total = append(sample.total, elapsed)
		byWorkload[key] = sample
	}
	result := make(map[string]timing, len(byWorkload))
	for key, sample := range byWorkload {
		slices.Sort(sample.perStep)
		slices.Sort(sample.total)
		middle := len(sample.total) / 2
		result[key] = timing{perStep: sample.perStep[middle], total: sample.total[middle]}
	}
	return result
}

type estimatedLease struct {
	run   store.Run
	until time.Time // Zero means there is no supported release estimate.
}

// Rescan in actual queue order at each estimated release; unknown leases stay occupied.
func forecastStarts(now time.Time, pending, active, history []store.Run, maxParallel int) map[string]time.Time {
	models := historyTimings(history)
	if len(models) == 0 {
		return nil
	}
	var leases []estimatedLease
	for _, run := range active {
		lease := estimatedLease{run: run}
		model := models[timingKey(run)]
		if run.Status == store.StatusRunning && model.perStep > 0 && run.LastStep >= 0 && run.LastStep < run.TotalTrainSteps {
			remaining := time.Duration(run.TotalTrainSteps - run.LastStep)
			if !run.UpdatedAt.IsZero() && !run.UpdatedAt.After(now) && remaining <= time.Duration(1<<63-1)/model.perStep {
				// Don't move the estimate forward merely because another poll arrived.
				if release := run.UpdatedAt.Add(remaining * model.perStep); release.After(now) {
					lease.until = release
				}
			}
		}
		leases = append(leases, lease)
	}
	result := make(map[string]time.Time)
	// Bound forecast work on each poll; positions remain available for the entire queue.
	for at, waves := now, 0; len(pending) > 0 && waves < 128; waves++ {
		owners := make(map[int]string)
		cpuBusy := false
		var next time.Time
		reserve := func(lease estimatedLease) {
			if len(lease.run.Devices) == 0 {
				cpuBusy = true
			}
			for _, device := range lease.run.Devices {
				owners[device] = lease.run.ID
			}
			if !lease.until.IsZero() && (next.IsZero() || lease.until.Before(next)) {
				next = lease.until
			}
		}
		kept := leases[:0]
		for _, lease := range leases {
			if lease.until.IsZero() || lease.until.After(at) {
				reserve(lease)
				kept = append(kept, lease)
			}
		}
		leases = kept
		var waiting []store.Run
		for _, run := range pending {
			if !canAllocate(run, maxParallel, len(leases), cpuBusy, owners) {
				waiting = append(waiting, run)
				continue
			}
			if at.After(now) {
				result[run.ID] = at
			}
			lease := estimatedLease{run: run}
			if model := models[timingKey(run)]; model.total > 0 && !isCheckpointResume(run) {
				lease.until = at.Add(model.total)
			}
			reserve(lease)
			leases = append(leases, lease)
		}
		if next.IsZero() {
			break
		}
		at, pending = next, waiting
	}
	return result
}

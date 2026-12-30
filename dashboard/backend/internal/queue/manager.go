package queue

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/runner"
	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/system"
	"github.com/xlong-c/xdl-dashboard/internal/templates"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

var ErrTemplateChanged = errors.New("template changed; reopen New run to load the current version")

type SubmitRequest struct {
	TemplateRevision string         `json:"template_revision"`
	TemplateID       string         `json:"template_id"`
	ProjectID        string         `json:"project_id"`
	ExperimentID     string         `json:"experiment_id"`
	Name             string         `json:"name"`
	Parameters       map[string]any `json:"parameters"`
	Launcher         string         `json:"launcher"`
	Accelerator      string         `json:"accelerator"`
	Devices          []int          `json:"devices"`
	ParentRunID      string         `json:"parent_run_id"`
	ResumeCheckpoint string         `json:"resume_checkpoint"`
}

// WorkflowSubmitRequest 描述以 workflow 快照创建 run 的请求.
type WorkflowSubmitRequest struct {
	Name             string `json:"name"`
	Launcher         string `json:"launcher"`
	Accelerator      string `json:"accelerator"`
	Devices          []int  `json:"devices"`
	ParentRunID      string `json:"parent_run_id"`
	ResumeCheckpoint string `json:"resume_checkpoint"`
	// ExpectedProject/ExpectedExperiment 由 API 层按当前请求作用域填入, 客户端不能覆盖.
	ExpectedProject    string `json:"-"`
	ExpectedExperiment string `json:"-"`
	RerunSourceID      string `json:"-"`
}

// WorkflowManifestKind 标记 manifest 描述的是 workflow run.
const WorkflowManifestKind = "workflow"

// WorkflowSnapshotFilename 是固化到 run 目录的快照文件名.
const WorkflowSnapshotFilename = "workflow.json"

type Supervisor interface {
	Start(context.Context, store.Run) error
	Reconcile(context.Context, store.ScheduledRun) error
	Verify(store.RunSupervisor) error
	Stop(context.Context, store.RunSupervisor) error
	ProcessID(store.RunSupervisor) int
}

type Manager struct {
	cfg       config.Config
	database  *store.Store
	catalog   *templates.Store
	workflows *workflow.Catalog
	runner    *runner.Runner
	hub       *events.Hub
	gpu       system.GPUProvider

	mu           sync.Mutex
	pending      []store.Run
	active       map[string]store.Run
	deviceOwner  map[int]string
	cpuActive    bool
	autoActive   bool
	supervisor   Supervisor
	stopped      bool
	launches     sync.WaitGroup
	controlMu    sync.Mutex
	checkpointMu sync.Mutex
}

func New(cfg config.Config, database *store.Store, catalog *templates.Store, workflows *workflow.Catalog, jobRunner *runner.Runner, hub *events.Hub, gpu system.GPUProvider) *Manager {
	manager := &Manager{
		cfg: cfg, database: database, catalog: catalog, workflows: workflows,
		runner: jobRunner, hub: hub, gpu: gpu,
		active: make(map[string]store.Run), deviceOwner: make(map[int]string),
	}
	jobRunner.SetExitHandler(manager.onRunnerExit)
	return manager
}

// SetSupervisor is called before recovery and before accepting HTTP requests.
func (m *Manager) SetSupervisor(supervisor Supervisor) { m.supervisor = supervisor }

func (m *Manager) Recover(ctx context.Context) error {
	items, err := m.database.SchedulingRuns(ctx)
	if err != nil {
		return err
	}
	for _, item := range items {
		switch {
		case item.Supervisor.Version != 0 && !item.Supervisor.Released:
			if m.supervisor == nil {
				// 没有进程原语就无法核验训练树, 也不能伪造接管.
				if err := m.database.FinishManagedRun(ctx, item.ID, item.Supervisor.Generation, store.StatusInterrupted,
					"run supervision is unavailable on this platform; the run cannot be reattached"); err != nil {
					return err
				}
				continue
			}
			if err := m.supervisor.Reconcile(ctx, item); err != nil {
				return err
			}
			lease, err := m.database.GetSupervisor(ctx, item.ID)
			if err != nil {
				return err
			}
			if !lease.Released {
				m.reserveLocked(item.Run)
			}
		case item.Status == store.StatusQueued && item.Supervisor.Version == 0:
			m.pending = append(m.pending, item.Run)
		case item.Supervisor.Version == 0:
			if err := m.database.UpdateRunStatus(ctx, item.ID, store.StatusInterrupted, "legacy run cannot be reattached after dashboard restart"); err != nil {
				return err
			}
		}
	}
	return nil
}

// Run reconciles detached workers and dispatches only while the service is live.
func (m *Manager) Run(ctx context.Context) {
	m.dispatch()
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if m.supervisor != nil {
				m.reconcile(ctx)
			}
		}
	}
}

func (m *Manager) reconcile(ctx context.Context) {
	m.mu.Lock()
	active := make([]store.Run, 0, len(m.active))
	for _, run := range m.active {
		active = append(active, run)
	}
	m.mu.Unlock()
	for _, run := range active {
		lease, err := m.database.GetSupervisor(ctx, run.ID)
		if err != nil {
			continue
		}
		if !lease.Released {
			if err := m.supervisor.Reconcile(ctx, store.ScheduledRun{Run: run, Supervisor: lease}); err != nil {
				if ctx.Err() == nil {
					log.Printf("reconcile run %s: %v", run.ID, err)
				}
				continue
			}
			lease, err = m.database.GetSupervisor(ctx, run.ID)
		}
		if err == nil && lease.Released {
			m.onRunnerExit(run.ID)
		}
	}
}

func (m *Manager) ActiveProcessIDs() []int {
	if m.supervisor == nil {
		return m.runner.ActiveProcessIDs()
	}
	m.mu.Lock()
	ids := make([]string, 0, len(m.active))
	for id := range m.active {
		ids = append(ids, id)
	}
	m.mu.Unlock()
	var pids []int
	for _, id := range ids {
		if lease, err := m.database.GetSupervisor(context.Background(), id); err == nil {
			if pid := m.supervisor.ProcessID(lease); pid > 0 {
				pids = append(pids, pid)
			}
		}
	}
	return pids
}

func (m *Manager) Freeze() {
	m.mu.Lock()
	m.stopped = true
	m.mu.Unlock()
	m.launches.Wait()
}

func (m *Manager) Submit(ctx context.Context, request SubmitRequest) (store.Run, error) {
	project, err := m.projectScope(ctx, request.ProjectID, request.ExperimentID)
	if err != nil {
		return store.Run{}, err
	}
	catalog, _ := m.catalog.Current()
	definition, catalogItem, ok := catalog.Get(request.TemplateID)
	if request.TemplateRevision != "" && (!ok || request.TemplateRevision != definition.Revision) {
		return store.Run{}, ErrTemplateChanged
	}
	if !ok {
		return store.Run{}, fmt.Errorf("unknown template %q", request.TemplateID)
	}
	parent, resumeCheckpoint, err := m.resolveParent(ctx, request.ParentRunID, request.ResumeCheckpoint)
	if err != nil {
		return store.Run{}, err
	}
	if request.ParentRunID != "" && (parent.ProjectID != project.ID || (request.ExperimentID != "" && parent.ExperimentID != request.ExperimentID)) {
		return store.Run{}, errors.New("checkpoint recovery must stay inside the same project and experiment")
	}
	if request.ParentRunID != "" && parent.TemplateID != request.TemplateID {
		return store.Run{}, errors.New("checkpoint recovery must use the parent run template")
	}
	if request.ParentRunID != "" && request.Parameters == nil && parent.ConfigJSON != nil {
		if saved, ok := parent.ConfigJSON["submitted_parameters"].(map[string]any); ok {
			request.Parameters = saved
		}
	}
	parameters, err := catalog.ValidateParameters(request.TemplateID, request.Parameters)
	if err != nil {
		return store.Run{}, err
	}
	launcher := request.Launcher
	if launcher == "" {
		launcher = "none"
	}
	if launcher != "none" && launcher != "torchrun" && launcher != "accelerate" {
		return store.Run{}, fmt.Errorf("unsupported launcher %q", launcher)
	}
	devices, err := normalizeDevices(request.Devices)
	if err != nil {
		return store.Run{}, err
	}
	accelerator, err := normalizeAccelerator(request.Accelerator, devices)
	if err != nil {
		return store.Run{}, err
	}
	if catalogItem.RequiresGPU && accelerator == "cpu" {
		return store.Run{}, errors.New("this template requires at least one accelerator device")
	}
	if len(devices) > 1 && launcher == "none" {
		return store.Run{}, errors.New("multi-GPU runs require torchrun or accelerate")
	}
	if len(devices) == 0 && launcher != "none" {
		return store.Run{}, errors.New("distributed launcher requires selected GPU devices")
	}
	if err := m.validateDeviceIDs(ctx, accelerator, devices); err != nil {
		return store.Run{}, err
	}

	id, err := newID()
	if err != nil {
		return store.Run{}, err
	}
	runDir := m.runDirectory(project, request.ExperimentID, id)
	for _, dir := range []string{
		runDir,
		filepath.Join(runDir, "logs"),
		filepath.Join(runDir, "checkpoints"),
		filepath.Join(runDir, "previews"),
	} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return store.Run{}, fmt.Errorf("create run directory: %w", err)
		}
	}
	sourcePath := filepath.Join(runDir, "template.yaml")
	if err := catalog.WriteSourceSnapshot(request.TemplateID, sourcePath); err != nil {
		return store.Run{}, fmt.Errorf("write template snapshot: %w", err)
	}
	configPath := filepath.Join(runDir, "config.yaml")
	manifestPath := filepath.Join(runDir, "manifest.json")
	controlPath := filepath.Join(runDir, "control.json")
	name := request.Name
	if name == "" {
		name = request.TemplateID + "-" + id[:8]
	}
	deviceName := accelerator
	systemOverrides := map[string]any{
		"runtime.experiment_name":    name,
		"runtime.output_dir":         runDir,
		"runtime.device":             deviceName,
		"logging.log_dir":            filepath.Join(runDir, "logs"),
		"logging.enable_console":     false,
		"logging.enable_tensorboard": false,
		"logging.enable_wandb":       false,
		"checkpoint.dirpath":         filepath.Join(runDir, "checkpoints"),
		"checkpoint.save_last":       true,
	}
	if download, ok := parameters["train_dataset.params.download"]; ok {
		systemOverrides["val_dataset.params.download"] = download
	}
	manifest := map[string]any{
		"config_path":           configPath,
		"template_path":         sourcePath,
		"control_path":          controlPath,
		"project_root":          project.ProjectRoot,
		"overrides":             parameters,
		"resolved_parameters":   parameters,
		"allowed_paths":         catalogItem.AllowedOverride,
		"system_overrides":      systemOverrides,
		"use_accelerate":        launcher == "accelerate",
		"resume_checkpoint":     resumeCheckpoint,
		"accelerator":           accelerator,
		"metrics_interval_s":    m.cfg.MetricsInterval.Seconds(),
		"metrics_every_n_steps": 1,
	}
	if experiment, err := m.database.GetExperiment(ctx, request.ExperimentID); err == nil {
		manifest["experiment_revision"] = experiment.Revision
	}
	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return store.Run{}, fmt.Errorf("encode run manifest: %w", err)
	}
	if err := os.WriteFile(manifestPath, manifestBytes, 0o600); err != nil {
		return store.Run{}, fmt.Errorf("write run manifest: %w", err)
	}
	now := time.Now().UTC()
	configJSON := map[string]any{
		"max_epochs":           parameters["trainer.max_epochs"],
		"submitted_parameters": request.Parameters,
		"template_revision":    definition.Revision,
		"resolved_parameters":  parameters,
		"launcher":             launcher,
		"accelerator":          accelerator,
		"devices":              devices,
		"name":                 name,
		"project_id":           project.ID,
		"experiment_id":        request.ExperimentID,
		"project_root":         project.ProjectRoot,
		"output_root":          project.OutputRoot,
	}
	run := store.Run{
		ID: id, ParentRunID: request.ParentRunID, TemplateID: request.TemplateID,
		ProjectID: project.ID, ExperimentID: request.ExperimentID,
		Status: store.StatusQueued, SubmittedAt: now, UpdatedAt: now,
		ConfigJSON: configJSON, ConfigPath: configPath, ManifestPath: manifestPath,
		ControlPath: controlPath, OutputDir: runDir, CheckpointPath: resumeCheckpoint,
		Launcher: launcher, Devices: devices,
	}
	if err := m.insertQueuedRun(ctx, run); err != nil {
		return store.Run{}, err
	}
	m.mu.Lock()
	m.pending = append(m.pending, run)
	m.mu.Unlock()
	_, _ = m.database.RecordEvent(ctx, store.Event{
		RunID: id, Type: "run_state", CreatedAt: now,
		Payload:  map[string]any{"state": store.StatusQueued, "template_id": request.TemplateID},
		Reliable: true,
	})
	m.hub.Publish(events.Event{
		RunID: id, Type: "run_state", CreatedAt: now,
		Payload:  map[string]any{"state": store.StatusQueued, "template_id": request.TemplateID},
		Reliable: true,
	})
	m.dispatch()
	return run, nil
}

func workflowMaxEpochs(snapshot workflow.Snapshot) int {
	fallback := 0
	for _, node := range snapshot.Nodes {
		value, exists := node.Params["max_epochs"]
		if !exists {
			if field, ok := node.Fields["max_epochs"]; ok {
				value, exists = fieldLiteral(field)
			}
		}
		if !exists {
			continue
		}
		if epochs, ok := intValue(value); ok {
			if node.Kind == "trainer" || strings.Contains(node.Type, "train") || strings.Contains(node.Kind, "train") {
				return epochs
			}
			if fallback == 0 {
				fallback = epochs
			}
		}
	}
	return fallback
}

func fieldLiteral(value any) (any, bool) {
	field, ok := value.(map[string]any)
	if !ok {
		return value, true
	}
	if source, _ := field["source"].(string); source != "" && source != "literal" {
		return nil, false
	}
	literal, exists := field["value"]
	return literal, exists
}

func intValue(value any) (int, bool) {
	switch typed := value.(type) {
	case json.Number:
		number, err := typed.Int64()
		return int(number), err == nil
	case float64:
		return int(typed), true
	case int:
		return typed, true
	case int64:
		return int(typed), true
	}
	return 0, false
}

// SubmitWorkflow creates a run with a frozen copy of the validated workflow snapshot.
func (m *Manager) SubmitWorkflow(ctx context.Context, workflowID string, request WorkflowSubmitRequest) (store.Run, error) {
	item, err := m.database.GetWorkflow(ctx, workflowID)
	if err != nil {
		return store.Run{}, fmt.Errorf("load workflow %q: %w", workflowID, err)
	}
	if request.ExpectedProject != "" && item.ProjectID != request.ExpectedProject {
		return store.Run{}, errors.New("workflow belongs to another project")
	}
	if request.ExpectedExperiment != "" && item.ExperimentID != request.ExpectedExperiment {
		return store.Run{}, errors.New("workflow belongs to another experiment")
	}
	project, err := m.database.GetProject(ctx, item.ProjectID)
	if err != nil {
		if item.ProjectID == store.DefaultProjectID {
			project = m.defaultProject()
		} else {
			return store.Run{}, fmt.Errorf("load workflow project %q: %w", item.ProjectID, err)
		}
	}
	snapshot, issues := workflow.Prepare([]byte(item.SnapshotJSON), m.workflows)
	if workflow.HasErrors(issues) {
		return store.Run{}, fmt.Errorf("workflow snapshot is invalid: %s", workflow.ErrorMessages(issues))
	}
	launcher := request.Launcher
	if launcher == "" {
		launcher = snapshot.Settings.Launcher
	}
	if launcher == "" {
		launcher = "none"
	}
	if launcher != "none" && launcher != "torchrun" && launcher != "accelerate" {
		return store.Run{}, fmt.Errorf("unsupported launcher %q", launcher)
	}
	requestedDevices := request.Devices
	if len(requestedDevices) == 0 {
		requestedDevices = snapshot.Settings.Devices
	}
	devices, err := normalizeDevices(requestedDevices)
	if err != nil {
		return store.Run{}, err
	}
	requestedAccelerator := request.Accelerator
	if requestedAccelerator == "" {
		requestedAccelerator = snapshot.Settings.Accelerator
	}
	accelerator, err := normalizeAccelerator(requestedAccelerator, devices)
	if err != nil {
		return store.Run{}, err
	}
	if len(devices) > 1 && launcher == "none" {
		return store.Run{}, errors.New("multi-GPU runs require torchrun or accelerate")
	}
	if len(devices) == 0 && launcher != "none" {
		return store.Run{}, errors.New("distributed launcher requires selected GPU devices")
	}
	if err := m.validateDeviceIDs(ctx, accelerator, devices); err != nil {
		return store.Run{}, err
	}
	parent, resumeCheckpoint, err := m.resolveParent(ctx, request.ParentRunID, request.ResumeCheckpoint)
	if err != nil {
		return store.Run{}, err
	}
	if request.ParentRunID != "" && parent.WorkflowID != workflowID {
		return store.Run{}, errors.New("checkpoint recovery must use the parent run workflow")
	}
	lineage := request.ParentRunID
	if request.RerunSourceID != "" {
		if request.ParentRunID != "" || request.ResumeCheckpoint != "" {
			return store.Run{}, errors.New("rerun cannot resume a checkpoint")
		}
		source, err := m.Get(ctx, request.RerunSourceID)
		if err != nil || source.ProjectID != project.ID || source.WorkflowID != workflowID {
			return store.Run{}, errors.New("rerun must use the source run workflow in the same project")
		}
		lineage = source.ID
	}

	id, err := newID()
	if err != nil {
		return store.Run{}, err
	}
	runDir := m.runDirectory(project, item.ExperimentID, id)
	for _, dir := range []string{
		runDir,
		filepath.Join(runDir, "logs"),
		filepath.Join(runDir, "checkpoints"),
		filepath.Join(runDir, "previews"),
	} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return store.Run{}, fmt.Errorf("create run directory: %w", err)
		}
	}
	snapshotPath := filepath.Join(runDir, WorkflowSnapshotFilename)
	snapshotBytes, err := snapshot.CanonicalJSON()
	if err != nil {
		return store.Run{}, fmt.Errorf("encode workflow snapshot: %w", err)
	}
	if err := os.WriteFile(snapshotPath, snapshotBytes, 0o600); err != nil {
		return store.Run{}, fmt.Errorf("write workflow snapshot: %w", err)
	}
	snapshotHash := workflow.HashBytes(snapshotBytes)
	configPath := filepath.Join(runDir, "config.yaml")
	manifestPath := filepath.Join(runDir, "manifest.json")
	controlPath := filepath.Join(runDir, "control.json")
	name := request.Name
	if name == "" {
		name = snapshot.Name + "-" + id[:8]
	}
	deviceName := accelerator
	systemOverrides := map[string]any{
		"runtime.experiment_name":    name,
		"runtime.output_dir":         runDir,
		"runtime.device":             deviceName,
		"runtime.data_dir":           m.cfg.DataRoot,
		"logging.log_dir":            filepath.Join(runDir, "logs"),
		"logging.enable_console":     false,
		"logging.enable_tensorboard": false,
		"logging.enable_wandb":       false,
		"checkpoint.dirpath":         filepath.Join(runDir, "checkpoints"),
		"checkpoint.save_last":       true,
	}
	manifest := map[string]any{
		"kind":                   WorkflowManifestKind,
		"workflow_path":          snapshotPath,
		"workflow_catalog_path":  m.cfg.WorkflowCatalog,
		"workflow_snapshot_hash": snapshotHash,
		"resolved_parameters":    snapshotParameters(snapshot.Nodes),
		"execution_profile":      snapshot.ExecutionProfile,
		"config_path":            configPath,
		"control_path":           controlPath,
		"project_root":           project.ProjectRoot,
		"output_root":            project.OutputRoot,
		"project_id":             project.ID,
		"experiment_id":          item.ExperimentID,
		"data_root":              m.cfg.DataRoot,
		"system_overrides":       systemOverrides,
		"resume_checkpoint":      resumeCheckpoint,
		"accelerator":            accelerator,
		"metrics_interval_s":     m.cfg.MetricsInterval.Seconds(),
		"metrics_every_n_steps":  1,
	}
	if experiment, err := m.database.GetExperiment(ctx, item.ExperimentID); err == nil && experiment.WorkflowID == workflowID {
		manifest["experiment_revision"] = experiment.Revision
	}
	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return store.Run{}, fmt.Errorf("encode run manifest: %w", err)
	}
	if err := os.WriteFile(manifestPath, manifestBytes, 0o600); err != nil {
		return store.Run{}, fmt.Errorf("write run manifest: %w", err)
	}
	now := time.Now().UTC()
	configJSON := map[string]any{
		"max_epochs":             workflowMaxEpochs(snapshot),
		"workflow_id":            workflowID,
		"workflow_name":          snapshot.Name,
		"workflow_snapshot_hash": snapshotHash,
		"execution_profile":      snapshot.ExecutionProfile,
		"launcher":               launcher,
		"accelerator":            accelerator,
		"devices":                devices,
		"name":                   name,
		"project_id":             project.ID,
		"experiment_id":          item.ExperimentID,
		"project_root":           project.ProjectRoot,
		"output_root":            project.OutputRoot,
	}
	if request.RerunSourceID != "" {
		configJSON["rerun_from_run_id"] = request.RerunSourceID
	}
	run := store.Run{
		ID: id, ParentRunID: lineage, TemplateID: "",
		ProjectID: project.ID, ExperimentID: item.ExperimentID,
		Status: store.StatusQueued, SubmittedAt: now, UpdatedAt: now,
		ConfigJSON: configJSON, ConfigPath: configPath, ManifestPath: manifestPath,
		ControlPath: controlPath, OutputDir: runDir, CheckpointPath: resumeCheckpoint,
		Launcher: launcher, Devices: devices,
		WorkflowID: workflowID, WorkflowSnapshotHash: snapshotHash,
	}
	payload := map[string]any{
		"state":             store.StatusQueued,
		"workflow_id":       workflowID,
		"execution_profile": snapshot.ExecutionProfile,
	}
	return m.enqueue(ctx, run, payload)
}

func (m *Manager) enqueue(ctx context.Context, run store.Run, payload map[string]any) (store.Run, error) {
	if err := m.insertQueuedRun(ctx, run); err != nil {
		return store.Run{}, err
	}
	m.mu.Lock()
	m.pending = append(m.pending, run)
	m.mu.Unlock()
	id, now := run.ID, run.SubmittedAt
	_, _ = m.database.RecordEvent(ctx, store.Event{
		RunID: id, Type: "run_state", CreatedAt: now, Payload: payload, Reliable: true,
	})
	m.hub.Publish(events.Event{
		RunID: id, Type: "run_state", CreatedAt: now, Payload: payload, Reliable: true,
	})
	m.dispatch()
	return run, nil
}

func (m *Manager) List(ctx context.Context, limit int) ([]store.Run, error) {
	return m.database.ListRunsByProject(ctx, store.DefaultProjectID, "", limit)
}

// ListByProject 返回项目作用域内的运行.
func (m *Manager) ListByProject(ctx context.Context, projectID, experimentID string, limit int) ([]store.Run, error) {
	return m.database.ListRunsByProject(ctx, projectID, experimentID, limit)
}

func (m *Manager) Get(ctx context.Context, id string) (store.Run, error) {
	return m.database.GetRun(ctx, id)
}

func (m *Manager) Control(ctx context.Context, id, action string) error {
	m.controlMu.Lock()
	defer m.controlMu.Unlock()
	run, err := m.database.GetRun(ctx, id)
	if err != nil {
		return err
	}
	if action != "kill" && action != "pause" && action != "resume" && action != "stop" && action != "checkpoint-pause" {
		return fmt.Errorf("unsupported action %q", action)
	}
	if action == "kill" {
		if m.supervisor == nil {
			return m.runner.Stop(ctx, id, true)
		}
		lease, err := m.database.GetSupervisor(ctx, id)
		if err != nil {
			return fmt.Errorf("run %s has no active supervisor: %w", id, err)
		}
		return m.supervisor.Stop(ctx, lease)
	}
	if run.Status != store.StatusRunning && run.Status != store.StatusPaused {
		return fmt.Errorf("run %s cannot accept %s while %s", id, action, run.Status)
	}
	if m.supervisor != nil {
		lease, err := m.database.GetSupervisor(ctx, id)
		if err != nil {
			return fmt.Errorf("run %s has no active supervisor: %w", id, err)
		}
		if err := m.supervisor.Verify(lease); err != nil {
			return err
		}
	}
	sequence, err := runner.NextControlSequence(run.ControlPath)
	if err != nil {
		return err
	}
	commandName := strings.ReplaceAll(action, "-", "_")
	command := runner.ControlCommand{
		Sequence:       sequence,
		Command:        commandName,
		SaveCheckpoint: action == "stop" || action == "checkpoint-pause",
	}
	if err := m.runner.WriteControl(run, command); err != nil {
		return err
	}
	switch action {
	case "pause":
		return m.database.TransitionControl(ctx, id, run.Status, store.StatusPauseRequested)
	case "resume":
		return m.database.TransitionControl(ctx, id, run.Status, store.StatusRunning)
	case "stop":
		return m.database.TransitionControl(ctx, id, run.Status, store.StatusStopping)
	case "checkpoint-pause":
		return m.database.TransitionControl(ctx, id, run.Status, store.StatusCheckpointPausing)
	}
	return nil
}

func (m *Manager) dispatch() {
	m.mu.Lock()
	if m.stopped {
		m.mu.Unlock()
		return
	}
	var starts []store.Run
	for i := 0; i < len(m.pending); {
		run := m.pending[i]
		if !m.canStartLocked(run) {
			i++
			continue
		}
		m.pending = append(m.pending[:i], m.pending[i+1:]...)
		m.reserveLocked(run)
		starts = append(starts, run)
	}
	m.launches.Add(len(starts))
	m.mu.Unlock()
	for _, run := range starts {
		go func() { defer m.launches.Done(); m.launch(run) }()
	}
}

func (m *Manager) reserveLocked(run store.Run) {
	m.active[run.ID] = run
	if runAccelerator(run) == "auto" {
		m.autoActive = true
	}
	for _, device := range run.Devices {
		m.deviceOwner[device] = run.ID
	}
	if len(run.Devices) == 0 {
		m.cpuActive = true
	}
}

func (m *Manager) canStartLocked(run store.Run) bool {
	if m.autoActive {
		return false
	}
	if runAccelerator(run) == "auto" {
		return len(m.active) == 0
	}
	return canAllocate(run, m.cfg.MaxParallelRuns, len(m.active), m.cpuActive, m.deviceOwner)
}

func runAccelerator(run store.Run) string {
	if accelerator, ok := run.ConfigJSON["accelerator"].(string); ok && accelerator != "" {
		return accelerator
	}
	if len(run.Devices) > 0 {
		return "cuda"
	}
	return "cpu"
}

func (m *Manager) launch(run store.Run) {
	ctx := context.Background()
	if m.supervisor != nil {
		if err := m.supervisor.Start(ctx, run); err != nil {
			log.Printf("start managed run %s: %v", run.ID, err)
			changed, updateErr := m.database.FailQueuedRun(ctx, run.ID, err.Error())
			if updateErr != nil {
				log.Printf("persist run %s startup failure: %v", run.ID, updateErr)
			}
			if changed {
				m.onRunnerExit(run.ID)
			}
		}
		return
	}
	_ = m.database.UpdateRunStatus(ctx, run.ID, store.StatusStarting, "")
	if err := m.runner.Start(ctx, run); err != nil {
		_ = m.database.UpdateRunStatus(ctx, run.ID, store.StatusFailed, err.Error())
		m.onRunnerExit(run.ID)
		return
	}
}

func (m *Manager) onRunnerExit(runID string) {
	m.mu.Lock()
	run, ok := m.active[runID]
	if ok {
		delete(m.active, runID)
		if runAccelerator(run) == "auto" {
			m.autoActive = false
		}
		for _, device := range run.Devices {
			if m.deviceOwner[device] == runID {
				delete(m.deviceOwner, device)
			}
		}
		if len(run.Devices) == 0 {
			m.cpuActive = false
		}
	}
	m.mu.Unlock()
	m.dispatch()
}

func (m *Manager) resolveParent(ctx context.Context, parentID, checkpoint string) (store.Run, string, error) {
	if parentID == "" {
		if checkpoint != "" {
			return store.Run{}, "", errors.New("resume_checkpoint requires parent_run_id")
		}
		return store.Run{}, "", nil
	}
	parent, err := m.database.GetRun(ctx, parentID)
	if err != nil {
		return store.Run{}, "", fmt.Errorf("load parent run: %w", err)
	}
	if checkpoint == "" {
		if parent.Status == store.StatusSucceeded {
			return store.Run{}, "", errors.New("run already completed; select an earlier checkpoint to resume")
		}
		checkpoint = parent.CheckpointPath
	}
	if checkpoint == "" {
		return store.Run{}, "", errors.New("parent run has no checkpoint")
	}
	if err := m.CheckpointResumeErrors(ctx, parent, []string{checkpoint})[checkpoint]; err != nil {
		return store.Run{}, "", err
	}
	if !filepath.IsAbs(checkpoint) {
		checkpoint = filepath.Join(parent.OutputDir, checkpoint)
	}
	return parent, filepath.Clean(checkpoint), nil
}

func (m *Manager) projectScope(ctx context.Context, projectID, experimentID string) (store.Project, error) {
	if strings.TrimSpace(projectID) == "" {
		projectID = store.DefaultProjectID
	}
	project, err := m.database.GetProject(ctx, projectID)
	if err != nil {
		if projectID == store.DefaultProjectID {
			project = m.defaultProject()
		} else {
			return store.Project{}, fmt.Errorf("load project %q: %w", projectID, err)
		}
	}
	if experimentID != "" {
		experiment, err := m.database.GetExperiment(ctx, experimentID)
		if err != nil {
			return store.Project{}, fmt.Errorf("load experiment %q: %w", experimentID, err)
		}
		if experiment.ProjectID != project.ID {
			return store.Project{}, errors.New("experiment does not belong to the selected project")
		}
	}
	return project, nil
}

// defaultProject 供未经过 API 初始化的旧测试/旧库回退; 正常服务启动时记录已存在.
func (m *Manager) defaultProject() store.Project {
	return store.Project{
		ID: store.DefaultProjectID, Name: "Default",
		ProjectRoot: m.cfg.ProjectRoot, OutputRoot: m.cfg.OutputRoot,
	}
}

func (m *Manager) runDirectory(project store.Project, experimentID, runID string) string {
	base := project.OutputRoot
	if experimentID != "" {
		base = filepath.Join(base, experimentID)
	}
	return filepath.Join(base, runID)
}

func normalizeAccelerator(input string, devices []int) (string, error) {
	accelerator := input
	if accelerator == "" {
		if len(devices) > 0 {
			accelerator = "cuda"
		} else {
			accelerator = "cpu"
		}
	}
	switch accelerator {
	case "cpu":
		if len(devices) > 0 {
			return "", errors.New("cpu accelerator cannot reserve GPU devices")
		}
	case "cuda", "xpu":
		if len(devices) == 0 {
			return "", fmt.Errorf("%s accelerator requires selected device IDs", accelerator)
		}
	case "auto":
		if len(devices) > 0 {
			return "", errors.New("auto accelerator cannot reserve explicit device IDs")
		}
	default:
		return "", fmt.Errorf("unsupported accelerator %q", accelerator)
	}
	return accelerator, nil
}

func (m *Manager) validateDeviceIDs(ctx context.Context, accelerator string, devices []int) error {
	if len(devices) == 0 {
		return nil
	}
	if m.gpu == nil {
		return fmt.Errorf("%s device inventory is unavailable", accelerator)
	}
	available, err := m.gpu.Collect(ctx)
	if err != nil {
		return fmt.Errorf("query %s device inventory: %w", accelerator, err)
	}
	indices := make(map[int]bool, len(available))
	for _, device := range available {
		kind, _ := device["accelerator"].(string)
		if kind == "" {
			kind = "cuda"
		}
		if kind != accelerator {
			continue
		}
		index, ok := numericIndex(device["index"])
		if ok {
			indices[index] = true
		}
	}
	for _, id := range devices {
		if !indices[id] {
			return fmt.Errorf("%s device %d is not available", accelerator, id)
		}
	}
	return nil
}

func numericIndex(value any) (int, bool) {
	switch typed := value.(type) {
	case int:
		return typed, true
	case int32:
		return int(typed), true
	case float64:
		return int(typed), true
	default:
		return 0, false
	}
}

func normalizeDevices(input []int) ([]int, error) {
	seen := make(map[int]bool, len(input))
	result := append([]int(nil), input...)
	sort.Ints(result)
	for _, id := range result {
		if id < 0 {
			return nil, errors.New("GPU device ids must be non-negative")
		}
		if seen[id] {
			return nil, fmt.Errorf("GPU device %d was selected more than once", id)
		}
		seen[id] = true
	}
	return result, nil
}

func newID() (string, error) {
	var value [16]byte
	if _, err := rand.Read(value[:]); err != nil {
		return "", fmt.Errorf("generate run id: %w", err)
	}
	return hex.EncodeToString(value[:]), nil
}

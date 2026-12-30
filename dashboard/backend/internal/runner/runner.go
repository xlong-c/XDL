package runner

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/alerts"
	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/projects"
	"github.com/xlong-c/xdl-dashboard/internal/runartifact"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const eventPrefix = "XDL_EVENT\t"

type Runner struct {
	cfg          config.Config
	store        *store.Store
	hub          *events.Hub
	mu           sync.Mutex
	processes    map[string]*exec.Cmd
	exitHandler  func(string)
	flushMu      sync.Mutex
	batchMu      sync.Mutex
	batchError   error
	batchPending []batchItem
	batchFlusher bool
}

// batchItem 是一条待批写的不 reliable 事件; progress 非 nil 时折进同事务.
type batchItem struct {
	runID     string
	eventType string
	payload   map[string]any
	created   time.Time
	progress  *store.ProgressUpdate
}

type ControlCommand struct {
	Sequence       int64  `json:"seq"`
	Command        string `json:"command"`
	SaveCheckpoint bool   `json:"save_checkpoint"`
}

func New(cfg config.Config, database *store.Store, hub *events.Hub) *Runner {
	return &Runner{cfg: cfg, store: database, hub: hub, processes: make(map[string]*exec.Cmd)}
}

func (r *Runner) SetExitHandler(handler func(string)) {
	r.mu.Lock()
	r.exitHandler = handler
	r.mu.Unlock()
}

func (r *Runner) Start(ctx context.Context, run store.Run) error {
	if run.ID == "" {
		return errors.New("run id cannot be empty")
	}
	if err := os.MkdirAll(filepath.Dir(run.ManifestPath), 0o755); err != nil {
		return fmt.Errorf("create manifest directory: %w", err)
	}
	cmd, err := r.buildCommand(run)
	if err != nil {
		return err
	}
	configureProcess(cmd)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("create worker stdout pipe: %w", err)
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return fmt.Errorf("create worker stderr pipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start worker: %w", err)
	}
	r.mu.Lock()
	r.processes[run.ID] = cmd
	r.mu.Unlock()
	if err := r.store.SetProcess(ctx, run.ID, cmd.Process.Pid); err != nil {
		_ = terminateProcess(cmd, true)
		return err
	}
	outputReaders := sync.WaitGroup{}
	outputReaders.Add(2)
	go func() {
		defer outputReaders.Done()
		r.readOutput(run.ID, stdout, "stdout")
	}()
	go func() {
		defer outputReaders.Done()
		r.readOutput(run.ID, stderr, "stderr")
	}()
	go func() {
		outputReaders.Wait()
		r.wait(run.ID, cmd)
	}()
	return nil
}

func (r *Runner) Stop(ctx context.Context, runID string, force bool) error {
	r.mu.Lock()
	cmd := r.processes[runID]
	r.mu.Unlock()
	if cmd == nil {
		return fmt.Errorf("run %s is not active", runID)
	}
	if err := terminateProcess(cmd, force); err != nil {
		return fmt.Errorf("terminate run %s: %w", runID, err)
	}
	return r.store.UpdateRunStatus(ctx, runID, store.StatusKilled, "force terminated")
}

func (r *Runner) WriteControl(run store.Run, command ControlCommand) error {
	if command.Sequence <= 0 {
		return errors.New("control sequence must be positive")
	}
	if command.Command != "pause" && command.Command != "resume" && command.Command != "stop" && command.Command != "checkpoint_pause" {
		return fmt.Errorf("unsupported control command %q", command.Command)
	}
	payload, err := json.Marshal(command)
	if err != nil {
		return fmt.Errorf("encode control command: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(run.ControlPath), 0o755); err != nil {
		return fmt.Errorf("create control directory: %w", err)
	}
	tmp, err := os.CreateTemp(filepath.Dir(run.ControlPath), ".control-*.tmp")
	if err != nil {
		return fmt.Errorf("create control temp file: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(payload); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write control command: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close control command: %w", err)
	}
	if err := os.Rename(tmpName, run.ControlPath); err != nil {
		return fmt.Errorf("publish control command: %w", err)
	}
	return nil
}

func (r *Runner) ActiveProcessIDs() []int {
	r.mu.Lock()
	defer r.mu.Unlock()
	result := make([]int, 0, len(r.processes))
	for _, cmd := range r.processes {
		if cmd.Process != nil {
			result = append(result, cmd.Process.Pid)
		}
	}
	return result
}

func (r *Runner) buildCommand(run store.Run) (*exec.Cmd, error) {
	if r.cfg.PythonExecutable == "" {
		return nil, errors.New("python_executable is not configured")
	}
	worker := r.cfg.WorkerModule
	if worker == "" {
		worker = "dashboard.worker.train_worker"
	}
	args := []string{"-m"}
	switch run.Launcher {
	case "", "none":
		args = append(args, worker)
	case "torchrun":
		if len(run.Devices) < 1 {
			return nil, errors.New("torchrun requires at least one device")
		}
		args = append(args, "torch.distributed.run", "--standalone", "--nproc-per-node", strconv.Itoa(len(run.Devices)), "-m", worker)
	case "accelerate":
		if len(run.Devices) < 1 {
			return nil, errors.New("accelerate requires at least one device")
		}
		args = append(args, "accelerate.commands.launch")
		if len(run.Devices) > 1 {
			args = append(args, "--multi_gpu")
		}
		args = append(args, "--num_processes", strconv.Itoa(len(run.Devices)), "-m", worker)
	default:
		return nil, fmt.Errorf("unsupported launcher %q", run.Launcher)
	}
	pythonExecutable, err := resolvePythonExecutable(r.cfg.PythonExecutable)
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(pythonExecutable, args...)
	// 项目运行用项目根的 Python 代码与相对路径; 安装根仍保留在 PYTHONPATH 以加载 worker.
	projectRoot := r.cfg.ProjectRoot
	if value, ok := run.ConfigJSON["project_root"].(string); ok && strings.TrimSpace(value) != "" {
		projectRoot = value
	}
	pythonPath := prependPythonPath(r.cfg.ProjectRoot, os.Getenv("PYTHONPATH"))
	if projectRoot != r.cfg.ProjectRoot {
		pythonPath = prependPythonPath(projectRoot, pythonPath)
	}
	runtime, err := projects.ResolveRuntime(projectRoot)
	if err != nil {
		return nil, err
	}
	// 项目声明的 python_paths 排在项目根与安装根之前, 让外部组件包优先于同名占位.
	for i := len(runtime.PythonPaths) - 1; i >= 0; i-- {
		pythonPath = prependPythonPath(runtime.PythonPaths[i], pythonPath)
	}
	cmd.Dir = projectRoot
	cmd.Env = append(os.Environ(),
		"XDL_DASHBOARD_MANIFEST="+run.ManifestPath,
		"PYTHONPATH="+pythonPath,
	)
	deviceEnv, err := deviceEnvironment(run)
	if err != nil {
		return nil, err
	}
	cmd.Env = append(cmd.Env, deviceEnv...)
	return cmd, nil
}

func (r *Runner) readOutput(runID string, reader io.Reader, stream string) {
	scanner := bufio.NewScanner(reader)
	buffer := make([]byte, 64*1024)
	scanner.Buffer(buffer, 2*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, eventPrefix) {
			if err := r.handleStructuredEvent(runID, strings.TrimPrefix(line, eventPrefix)); err != nil {
				_ = r.publish(runID, "log", map[string]any{"stream": "runner", "message": err.Error()}, false)
			}
			continue
		}
		_ = r.publish(runID, "log", map[string]any{"stream": stream, "message": line}, false)
	}
	if err := scanner.Err(); err != nil {
		_ = r.publish(runID, "log", map[string]any{"stream": stream, "message": err.Error()}, true)
	}
}

func (r *Runner) handleStructuredEvent(runID, raw string) error {
	var value struct {
		Type      string         `json:"type"`
		Payload   map[string]any `json:"payload"`
		Reliable  bool           `json:"reliable"`
		Timestamp float64        `json:"ts"`
	}
	if err := json.Unmarshal([]byte(raw), &value); err != nil {
		return fmt.Errorf("decode worker event: %w", err)
	}
	if value.Type == "" {
		return errors.New("worker event type is empty")
	}
	if value.Type == "alert" {
		return errors.New("alert is a reserved server event type")
	}
	if value.Type == "artifact_ready" {
		return r.indexPreview(runID, value.Payload)
	}
	created := time.Now().UTC()
	if value.Timestamp > 0 && value.Timestamp < 1e12 {
		created = time.Unix(0, int64(value.Timestamp*1e9)).UTC()
	}
	if err := r.publishAt(runID, value.Type, value.Payload, value.Reliable, created); err != nil {
		return err
	}
	// unreliable metrics 的进度已折进批事务; reliable metrics 仍立即更新.
	if store.MetricKind(value.Type) != "" && value.Reliable {
		if err := r.store.UpdateProgress(context.Background(), runID, intValue(value.Payload["global_step"]), intValue(value.Payload["epoch"]), 0); err != nil {
			return err
		}
	}
	if value.Type == "run_state" {
		if state, ok := value.Payload["state"].(string); ok {
			mapped := mapWorkerState(state)
			if totalSteps := intValue(value.Payload["total_train_steps"]); mapped == store.StatusRunning && totalSteps > 0 {
				_ = r.store.UpdateProgress(context.Background(), runID, intValue(value.Payload["global_step"]), intValue(value.Payload["epoch"]), totalSteps)
			}
			if mapped != "" {
				_ = r.store.UpdateRunStatus(context.Background(), runID, mapped, "")
			}
		}
	}
	if value.Type == "worker_exit" {
		// metrics 事件会被 EventSink 合并, 快速结束的 run 可能只上报了第一帧;
		// worker_exit 携带最终 step/epoch, 用它把运行记录对齐到真实进度.
		_ = r.store.UpdateProgress(
			context.Background(),
			runID,
			intValue(value.Payload["global_step"]),
			intValue(value.Payload["epoch"]),
			0,
		)
		controlState := stringValue(value.Payload["control_state"])
		stopMode := stringValue(value.Payload["stop_mode"])
		checkpointRequested := boolValue(value.Payload["checkpoint_requested"])
		if stopMode == "checkpoint_pause" || (stopMode == "" && controlState == "stopping" && checkpointRequested) {
			_ = r.store.UpdateRunStatus(context.Background(), runID, store.StatusCheckpointPaused, "")
		} else if stopMode == "stop" || controlState == "stopping" {
			_ = r.store.UpdateRunStatus(context.Background(), runID, store.StatusStopped, "")
		}
		if checkpoint := stringValue(value.Payload["checkpoint_path"]); checkpoint != "" {
			if run, err := r.store.GetRun(context.Background(), runID); err == nil {
				if absolute, err := filepath.Abs(checkpoint); err == nil {
					relative, relErr := filepath.Rel(run.OutputDir, absolute)
					if relErr == nil && relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
						_ = r.store.SetCheckpointPath(context.Background(), runID, absolute)
					}
				}
			}
		}
	}
	if value.Type == "workflow_compiled" {
		if version := stringValue(value.Payload["compiler_version"]); version != "" {
			_ = r.store.SetCompilerVersion(context.Background(), runID, version)
		}
	}
	if value.Type == "worker_error" || value.Type == "run_error" {
		_ = r.store.UpdateRunStatus(context.Background(), runID, store.StatusFailed, stringValue(value.Payload["message"]))
	}
	return nil
}

func (r *Runner) indexPreview(runID string, payload map[string]any) error {
	ctx := context.Background()
	run, err := r.store.GetRun(ctx, runID)
	if err != nil {
		return err
	}
	relative := stringValue(payload["path"])
	metadata := make(map[string]any, 6)
	for _, key := range []string{"global_step", "epoch"} {
		value, ok := payload[key].(float64)
		if !ok || value < 0 || value > (1<<53)-1 || value != float64(int64(value)) {
			return fmt.Errorf("invalid preview %s", key)
		}
		metadata[key] = value
	}
	if raw, present := payload["sample_id"]; present {
		sampleID, ok := raw.(string)
		if !ok || sampleID == "" || len([]rune(sampleID)) > 256 {
			return errors.New("invalid preview sample_id")
		}
		metadata["sample_id"] = sampleID
	}
	file, info, err := runartifact.Open(run.OutputDir, relative)
	if err != nil {
		return fmt.Errorf("index completed preview: %w", err)
	}
	defer file.Close()
	modified := info.ModTime().UTC()
	size := info.Size()
	metadata["modified_at"] = modified.Format(time.RFC3339Nano)
	metadata["size_bytes"] = size
	metadata["extension"] = runartifact.Extension(relative)
	if err := r.store.RecordArtifact(ctx, store.Artifact{
		RunID: runID, Kind: "preview", RelativePath: relative, CreatedAt: modified, SizeBytes: &size, Metadata: metadata,
	}); err != nil {
		return err
	}
	return r.publish(runID, "artifact_ready", payload, true)
}

func (r *Runner) publish(runID, eventType string, payload map[string]any, reliable bool) error {
	return r.publishAt(runID, eventType, payload, reliable, time.Now().UTC())
}

func (r *Runner) publishAt(runID, eventType string, payload map[string]any, reliable bool, created time.Time) error {
	if !reliable {
		// metrics/log 走批事务 (<=256 条或 <=50ms), 把每事件 2 次 fsync 降为每批 1 次.
		var progress *store.ProgressUpdate
		if store.MetricKind(eventType) != "" {
			progress = &store.ProgressUpdate{Step: intValue(payload["global_step"]), Epoch: intValue(payload["epoch"])}
		}
		r.batchMu.Lock()
		r.batchPending = append(r.batchPending, batchItem{runID: runID, eventType: eventType, payload: payload, created: created, progress: progress})
		full := len(r.batchPending) >= 256
		if !r.batchFlusher {
			r.batchFlusher = true
			go r.batchLoop()
		}
		r.batchMu.Unlock()
		if full {
			r.flushBatch()
		}
		return nil
	}
	event := store.Event{RunID: runID, Type: eventType, CreatedAt: created, Payload: payload, Reliable: reliable}
	id, committed, err := r.recordWithAlerts(event)
	if err != nil {
		return err
	}
	r.hub.Publish(events.Event{ID: id, RunID: runID, Type: eventType, CreatedAt: created, Payload: payload, Reliable: reliable})
	alerts.Publish(r.hub, committed)
	return nil
}

// batchLoop 每 50ms  flush 一批; 连续 2s 空闲后退出, 下次 enqueue 再懒启动.
func (r *Runner) batchLoop() {
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()
	idle := 0
	for range ticker.C {
		if r.flushBatch() == 0 {
			idle++
			if idle >= 40 {
				r.batchMu.Lock()
				if len(r.batchPending) == 0 {
					r.batchFlusher = false
					r.batchMu.Unlock()
					return
				}
				r.batchMu.Unlock()
			}
		} else {
			idle = 0
		}
	}
}

// flushBatch 取走当前 pending 单事务落盘, 再按序 SSE; 批失败回退逐条写.
func (r *Runner) flushBatch() int {
	r.flushMu.Lock()
	defer r.flushMu.Unlock()
	r.batchMu.Lock()
	items := r.batchPending
	r.batchPending = nil
	r.batchMu.Unlock()
	if len(items) == 0 {
		return 0
	}
	batch := make([]store.Event, 0, len(items))
	progress := make(map[string]store.ProgressUpdate)
	var candidates []store.Event
	for _, item := range items {
		event := store.Event{RunID: item.runID, Type: item.eventType, CreatedAt: item.created, Payload: item.payload, Reliable: false}
		batch = append(batch, event)
		if candidate, ok := alerts.Candidate(r.cfg.Alerts, event); ok {
			candidates = append(candidates, candidate)
		}
		if item.progress != nil {
			if current, exists := progress[item.runID]; exists {
				progress[item.runID] = store.ProgressUpdate{Step: max(current.Step, item.progress.Step), Epoch: max(current.Epoch, item.progress.Epoch)}
			} else {
				progress[item.runID] = *item.progress
			}
		}
	}
	ids, committed, err := r.store.RecordEventBatchWithAlerts(context.Background(), batch, progress, candidates)
	if err != nil {
		ids = make([]int64, len(items))
		for i, event := range batch {
			if id, findings, single := r.recordWithAlerts(event); single == nil {
				ids[i] = id
				committed = append(committed, findings...)
			} else {
				r.batchError = single
			}
		}
		for runID, update := range progress {
			if err := r.store.UpdateProgress(context.Background(), runID, update.Step, update.Epoch, 0); err != nil {
				r.batchError = err
			}
		}
	}
	for i, item := range items {
		if ids[i] == 0 {
			continue
		}
		r.hub.Publish(events.Event{ID: ids[i], RunID: item.runID, Type: item.eventType, CreatedAt: item.created, Payload: item.payload, Reliable: false})
	}
	alerts.Publish(r.hub, committed)
	return len(items)
}

func (r *Runner) wait(runID string, cmd *exec.Cmd) {
	err := cmd.Wait()
	r.flushBatch()
	r.mu.Lock()
	delete(r.processes, runID)
	r.mu.Unlock()
	status := store.StatusSucceeded
	message := ""
	if err != nil {
		status = store.StatusFailed
		message = err.Error()
	}
	if run, getErr := r.store.GetRun(context.Background(), runID); getErr == nil {
		switch run.Status {
		case store.StatusKilled:
			status = store.StatusKilled
			message = run.ErrorMessage
		case store.StatusStopped:
			status = store.StatusStopped
		case store.StatusCheckpointPaused:
			status = store.StatusCheckpointPaused
		case store.StatusFailed:
			status = store.StatusFailed
			if run.ErrorMessage != "" {
				message = run.ErrorMessage
			}
		}
	}
	_ = r.store.UpdateRunStatus(context.Background(), runID, status, message)
	_ = r.publish(runID, "worker_exit", map[string]any{"status": status, "error": message}, true)
	r.mu.Lock()
	exitHandler := r.exitHandler
	r.mu.Unlock()
	if exitHandler != nil {
		exitHandler(runID)
	}
}

func resolvePythonExecutable(configured string) (string, error) {
	if configured == "" {
		return "", errors.New("python_executable is not configured")
	}
	if path, err := exec.LookPath(configured); err == nil {
		return path, nil
	}
	if configured == "python" {
		for _, candidate := range []string{"python3", "py"} {
			if path, err := exec.LookPath(candidate); err == nil {
				return path, nil
			}
		}
	}
	return "", fmt.Errorf("python executable %q was not found; set python_executable to the XDL environment interpreter", configured)
}

func prependPythonPath(projectRoot, existing string) string {
	if existing == "" {
		return projectRoot
	}
	return projectRoot + string(os.PathListSeparator) + existing
}

func mapWorkerState(value string) string {
	switch value {
	case "starting":
		return store.StatusStarting
	case "validating":
		return store.StatusValidating
	case "running":
		return store.StatusRunning
	case "pause_requested":
		return store.StatusPauseRequested
	case "paused":
		return store.StatusPaused
	case "stopping":
		return store.StatusStopping
	case "succeeded":
		return store.StatusSucceeded
	default:
		return ""
	}
}

func intValue(value any) int {
	switch typed := value.(type) {
	case float64:
		return int(typed)
	case int:
		return typed
	default:
		return 0
	}
}

func boolValue(value any) bool {
	if typed, ok := value.(bool); ok {
		return typed
	}
	return false
}

func stringValue(value any) string {
	if text, ok := value.(string); ok {
		return text
	}
	return ""
}

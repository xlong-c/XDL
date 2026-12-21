package queue

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

var errCheckpointComplete = errors.New("checkpoint already reached the training step target; select an earlier checkpoint to resume")

// WithCheckpointLock serializes indexing and deletion with the final resume
// validation and insertion of the persistent queued row.
func (m *Manager) WithCheckpointLock(fn func() error) error {
	m.checkpointMu.Lock()
	defer m.checkpointMu.Unlock()
	return fn()
}

func (m *Manager) insertQueuedRun(ctx context.Context, run store.Run) error {
	if run.ParentRunID == "" || run.CheckpointPath == "" {
		return m.database.InsertRun(ctx, run)
	}
	return m.WithCheckpointLock(func() error {
		parent, err := m.database.GetRun(ctx, run.ParentRunID)
		if err != nil {
			return err
		}
		if _, err := checkpointDirectory(parent.OutputDir, run.CheckpointPath); err != nil {
			return err
		}
		return m.database.InsertRun(ctx, run)
	})
}

// CheckpointResumeErrors shares queue validation with artifact listing. Keys are the supplied paths.
func (m *Manager) CheckpointResumeErrors(ctx context.Context, run store.Run, paths []string) map[string]error {
	result := make(map[string]error)
	legacy := make(map[string]string)
	legacyTarget := run.TotalTrainSteps
	if legacyTarget == 0 && run.Status == store.StatusSucceeded {
		legacyTarget = run.LastStep
	}
	for _, path := range paths {
		absolute, err := checkpointDirectory(run.OutputDir, path)
		if err != nil {
			result[path] = err
			continue
		}
		data, err := os.ReadFile(filepath.Join(absolute, "training-progress.json"))
		if errors.Is(err, os.ErrNotExist) {
			if legacyTarget > 0 {
				legacy[path] = absolute
			}
			continue
		}
		var progress struct {
			Step  *int `json:"global_step"`
			Total int  `json:"total_train_steps"`
		}
		if err != nil || json.Unmarshal(data, &progress) != nil || progress.Step == nil || *progress.Step < 0 || progress.Total <= 0 {
			result[path] = errors.New("checkpoint training progress is unreadable")
			continue
		}
		if *progress.Step >= progress.Total {
			result[path] = errCheckpointComplete
		}
	}
	if len(legacy) > 0 {
		steps, err := m.legacyCheckpointSteps(ctx, legacy)
		for path := range legacy {
			step, ok := steps[path]
			if err != nil || !ok || step < 0 {
				result[path] = errors.New("checkpoint training step could not be verified")
			} else if step >= legacyTarget {
				result[path] = errCheckpointComplete
			}
		}
	}
	return result
}

func checkpointDirectory(root, path string) (string, error) {
	if !filepath.IsAbs(path) {
		path = filepath.Join(root, path)
	}
	absolute, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	for _, real := range []bool{false, true} {
		base, candidate := root, absolute
		if real {
			base, err = filepath.EvalSymlinks(root)
			if err != nil {
				return "", err
			}
			candidate, err = filepath.EvalSymlinks(absolute)
			if err != nil {
				return "", errors.New("checkpoint must be an existing directory under the parent run")
			}
		}
		rel, err := filepath.Rel(base, candidate)
		if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return "", errors.New("checkpoint path escapes parent run directory")
		}
	}
	info, err := os.Stat(absolute)
	if err != nil || !info.IsDir() {
		return "", errors.New("checkpoint must be an existing directory under the parent run")
	}
	return absolute, nil
}

func (m *Manager) legacyCheckpointSteps(ctx context.Context, paths map[string]string) (map[string]int, error) {
	python, err := workflow.ResolvePythonExecutable(m.cfg.PythonExecutable)
	if err != nil {
		return nil, err
	}
	input, err := json.Marshal(paths)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, "-m", "dashboard.worker.checkpoint_steps")
	cmd.Dir = m.cfg.ProjectRoot
	cmd.Stdin = bytes.NewReader(input)
	output, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("read legacy checkpoint steps: %w", err)
	}
	var steps map[string]int
	err = json.Unmarshal(output, &steps)
	return steps, err
}

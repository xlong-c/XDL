package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"sync"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

// RunManaged owns the worker pipes until the process and all descendants have
// exited. A canceled context represents an accepted force-stop request.
func (r *Runner) RunManaged(ctx context.Context, run store.Run, started func(int) error, drain func() error) (status, message string, err error) {
	if ctx.Err() != nil {
		return store.StatusKilled, "force terminated", nil
	}
	cmd, err := r.buildCommand(run)
	if err != nil {
		return store.StatusFailed, err.Error(), nil
	}
	configureProcess(cmd)
	stdout, stdoutWriter, err := os.Pipe()
	if err != nil {
		return store.StatusFailed, err.Error(), nil
	}
	defer stdout.Close()
	defer stdoutWriter.Close()
	stderr, stderrWriter, err := os.Pipe()
	if err != nil {
		return store.StatusFailed, err.Error(), nil
	}
	defer stderr.Close()
	defer stderrWriter.Close()
	cmd.Stdout, cmd.Stderr = stdoutWriter, stderrWriter
	if err := cmd.Start(); err != nil {
		return store.StatusFailed, err.Error(), nil
	}
	stdoutWriter.Close()
	stderrWriter.Close()
	var readers sync.WaitGroup
	readers.Go(func() { r.readOutput(run.ID, stdout, "stdout") })
	readers.Go(func() { r.readOutput(run.ID, stderr, "stderr") })
	startErr := started(cmd.Process.Pid)
	if startErr != nil {
		_ = terminateProcess(cmd, true)
	}
	exited := make(chan struct{})
	signalDone := make(chan struct{})
	go func() {
		defer close(signalDone)
		select {
		case <-ctx.Done():
			// 强制终止针对整个进程组: launcher 的子 rank 同一组, 一次信号即可覆盖训练树.
			_ = terminateProcess(cmd, true)
		case <-exited:
		}
	}()
	waitErr := cmd.Wait()
	close(exited)
	<-signalDone
	if err := drain(); err != nil {
		return "", "", fmt.Errorf("confirm training tree exited: %w", err)
	}
	readers.Wait()
	r.flushBatch()
	r.flushMu.Lock()
	batchErr := r.batchError
	r.flushMu.Unlock()
	if batchErr != nil {
		return "", "", fmt.Errorf("persist worker events: %w", batchErr)
	}
	if ctx.Err() != nil {
		return store.StatusKilled, "force terminated", nil
	}
	if startErr != nil {
		return store.StatusFailed, startErr.Error(), nil
	}
	return r.exitStatus(run.ID, waitErr)
}

func (r *Runner) exitStatus(runID string, waitErr error) (string, string, error) {
	run, err := r.store.GetRun(context.Background(), runID)
	if err != nil {
		return "", "", err
	}
	switch run.Status {
	case store.StatusKilled, store.StatusFailed:
		if run.ErrorMessage != "" {
			return run.Status, run.ErrorMessage, nil
		}
	case store.StatusStopped, store.StatusCheckpointPaused:
		if waitErr == nil {
			return run.Status, "", nil
		}
	}
	if waitErr != nil {
		return store.StatusFailed, waitErr.Error(), nil
	}
	if run.Status == store.StatusFailed {
		return run.Status, "worker reported failure", nil
	}
	return store.StatusSucceeded, "", nil
}

// NextControlSequence resumes from the last atomically published command.
func NextControlSequence(path string) (int64, error) {
	var command ControlCommand
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return 1, nil
	}
	if err != nil {
		return 0, err
	}
	if err := json.Unmarshal(data, &command); err != nil {
		return 0, fmt.Errorf("decode persisted control: %w", err)
	}
	if command.Sequence <= 0 || command.Sequence == math.MaxInt64 {
		return 0, fmt.Errorf("invalid persisted control sequence %d", command.Sequence)
	}
	return command.Sequence + 1, nil
}

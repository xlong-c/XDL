//go:build !linux

package service

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/shirou/gopsutil/v4/process"
)

// 非 Linux 平台没有 flock/pidfd/subreaper, 因此只提供尽力而为的单实例与停止,
// 不提供 run 托管: 训练进程随 Dashboard 一起结束, 不能跨重启续跑.

type Identity struct {
	PID          int    `json:"pid"`
	ProcessStart string `json:"process_start"`
	ListenAddr   string `json:"listen_addr"`
}

type State struct {
	Identity Identity
	Status   string // running, stale, missing
}

type Instance struct {
	path string
	Self Identity
}

func Path(databasePath string) string { return databasePath + ".instance" }

func processStart(pid int) string {
	handle, err := process.NewProcess(int32(pid))
	if err != nil {
		return ""
	}
	created, err := handle.CreateTime()
	if err != nil {
		return ""
	}
	return strconv.FormatInt(created, 10)
}

func running(identity Identity) bool {
	if identity.PID <= 0 || identity.ProcessStart == "" {
		return false
	}
	return processStart(identity.PID) == identity.ProcessStart
}

func Read(path string) (Identity, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Identity{}, err
	}
	var identity Identity
	if err := json.Unmarshal(data, &identity); err != nil {
		return Identity{}, fmt.Errorf("decode dashboard instance file: %w", err)
	}
	return identity, nil
}

func Inspect(databasePath string) State {
	identity, err := Read(Path(databasePath))
	if err != nil {
		return State{Status: "missing"}
	}
	if !running(identity) {
		return State{Identity: identity, Status: "stale"}
	}
	return State{Identity: identity, Status: "running"}
}

func Status(databasePath string) (Identity, bool) {
	state := Inspect(databasePath)
	return state.Identity, state.Status == "running"
}

// Acquire 是尽力而为的互斥: 没有 flock, 存在同 PID 复用风险, 因此只用身份文件判断.
func Acquire(databasePath, listenAddr string) (*Instance, error) {
	path := Path(databasePath)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	if state := Inspect(databasePath); state.Status == "running" {
		return nil, fmt.Errorf("another dashboard instance is running on this database (pid %d)", state.Identity.PID)
	}
	identity := Identity{PID: os.Getpid(), ProcessStart: processStart(os.Getpid()), ListenAddr: listenAddr}
	if identity.ProcessStart == "" {
		return nil, errors.New("cannot read the dashboard process identity on this platform")
	}
	payload, err := json.Marshal(identity)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(path, payload, 0o600); err != nil {
		return nil, err
	}
	return &Instance{path: path, Self: identity}, nil
}

func (i *Instance) Release() {
	if i == nil {
		return
	}
	_ = os.Remove(i.path)
}

// Stop 直接结束主进程: 该平台没有可用的优雅退出信号, 也没有需要保留的托管 run.
func Stop(databasePath string, timeout time.Duration) (Identity, error) {
	state := Inspect(databasePath)
	if state.Status != "running" {
		return state.Identity, fmt.Errorf("dashboard instance is not running (state %s)", state.Status)
	}
	handle, err := process.NewProcess(int32(state.Identity.PID))
	if err != nil {
		return state.Identity, err
	}
	if err := handle.Kill(); err != nil {
		return state.Identity, fmt.Errorf("terminate dashboard main process: %w", err)
	}
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if !running(state.Identity) {
			// A killed process cannot run the deferred Release, so clear its
			// identity file here. Otherwise status keeps reporting a stale
			// instance and a second stop is not idempotent.
			_ = os.Remove(Path(databasePath))
			return state.Identity, nil
		}
		time.Sleep(50 * time.Millisecond)
	}
	return state.Identity, fmt.Errorf("dashboard main process %d did not exit within %s", state.Identity.PID, timeout)
}

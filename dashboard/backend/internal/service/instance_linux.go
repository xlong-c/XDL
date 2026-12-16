//go:build linux

package service

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/hostproc"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type Identity struct {
	PID           int    `json:"pid"`
	ProcessStart  string `json:"process_start"`
	BootID        string `json:"boot_id"`
	ListenAddr    string `json:"listen_addr"`
	BinaryModTime int64  `json:"binary_mod_time"`
}

// Instance is the single-writer guarantee for one Dashboard database.
type Instance struct {
	path string
	file *os.File
	Self Identity
}

func Path(databasePath string) string { return databasePath + ".instance" }

// Acquire refuses to start a second service on the same database.
func Acquire(databasePath, listenAddr string) (*Instance, error) {
	path := Path(databasePath)
	lock, err := hostproc.LockFile(path + ".lock")
	if err != nil {
		if errors.Is(err, syscall.EWOULDBLOCK) {
			holder, _ := Read(path)
			return nil, fmt.Errorf("another dashboard instance is running on this database (pid %d)", holder.PID)
		}
		return nil, err
	}
	self, err := HostIdentity(listenAddr)
	if err != nil {
		lock.Close()
		return nil, err
	}
	payload, err := json.Marshal(self)
	if err != nil {
		lock.Close()
		return nil, err
	}
	if err := os.WriteFile(path, payload, 0o600); err != nil {
		lock.Close()
		return nil, err
	}
	return &Instance{path: path, file: lock, Self: self}, nil
}

func (i *Instance) Release() {
	if i == nil {
		return
	}
	_ = os.Remove(i.path)
	if i.file != nil {
		_ = i.file.Close()
	}
}

func HostIdentity(listenAddr string) (Identity, error) {
	process, err := hostproc.Identity(os.Getpid())
	if err != nil {
		return Identity{}, err
	}
	boot, err := hostproc.BootID()
	if err != nil {
		return Identity{}, err
	}
	identity := Identity{PID: process.PID, ProcessStart: process.Start, BootID: boot, ListenAddr: listenAddr}
	if executable, err := os.Executable(); err == nil {
		if info, statErr := os.Stat(executable); statErr == nil {
			identity.BinaryModTime = info.ModTime().UnixNano()
		}
	}
	return identity, nil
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

// State 区分"无实例文件"和"有文件但身份不可信", 后者不发送任何信号.
type State struct {
	Identity Identity
	Status   string // running, stale, missing
}

func Inspect(databasePath string) State {
	identity, err := Read(Path(databasePath))
	if err != nil {
		return State{Status: "missing"}
	}
	boot, err := hostproc.BootID()
	if err != nil || boot != identity.BootID {
		return State{Identity: identity, Status: "stale"}
	}
	if !hostproc.Matches(store.ProcessIdentity{PID: identity.PID, Start: identity.ProcessStart}) {
		return State{Identity: identity, Status: "stale"}
	}
	return State{Identity: identity, Status: "running"}
}

func Status(databasePath string) (Identity, bool) {
	state := Inspect(databasePath)
	return state.Identity, state.Status == "running"
}

// Stop signals exactly the recorded main process and waits for it to leave.
func Stop(databasePath string, timeout time.Duration) (Identity, error) {
	identity, err := Read(Path(databasePath))
	if err != nil {
		return Identity{}, err
	}
	boot, err := hostproc.BootID()
	if err != nil {
		return identity, err
	}
	if boot != identity.BootID {
		return identity, errors.New("dashboard instance was started in another boot; refusing to signal")
	}
	process := store.ProcessIdentity{PID: identity.PID, Start: identity.ProcessStart}
	if state := Inspect(databasePath); state.Status != "running" {
		return identity, fmt.Errorf("dashboard instance file is stale for pid %d; refusing to signal", identity.PID)
	}
	if err := hostproc.SignalVerified(process, syscall.SIGTERM); err != nil {
		return identity, fmt.Errorf("signal dashboard main process: %w", err)
	}
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if !hostproc.Matches(process) {
			return identity, nil
		}
		time.Sleep(50 * time.Millisecond)
	}
	return identity, fmt.Errorf("dashboard main process %d did not exit within %s", identity.PID, timeout)
}

func LogPath(databasePath string) string {
	return filepath.Join(filepath.Dir(databasePath), "dashboard.log")
}

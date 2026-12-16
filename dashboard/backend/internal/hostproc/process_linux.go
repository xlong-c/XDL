//go:build linux

package hostproc

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func BootID() (string, error) {
	data, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	return strings.TrimSpace(string(data)), err
}

// Identity returns the kernel start token of pid, which is what makes a PID
// identity rather than a guess. Zombies count as already exited.
func Identity(pid int) (store.ProcessIdentity, error) {
	identity, _, state, err := processStat(pid)
	if err == nil && (state == "Z" || state == "X") {
		return identity, os.ErrProcessDone
	}
	return identity, err
}

func processStat(pid int) (store.ProcessIdentity, int, string, error) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return store.ProcessIdentity{}, 0, "", err
	}
	text := string(data)
	open := strings.LastIndex(text, ")")
	if open < 0 {
		return store.ProcessIdentity{}, 0, "", fmt.Errorf("invalid stat for pid %d", pid)
	}
	fields := strings.Fields(text[open+1:])
	if len(fields) < 20 {
		return store.ProcessIdentity{}, 0, "", fmt.Errorf("invalid stat for pid %d", pid)
	}
	parent, err := strconv.Atoi(fields[1])
	if err != nil {
		return store.ProcessIdentity{}, 0, "", fmt.Errorf("parse stat for pid %d: %w", pid, err)
	}
	return store.ProcessIdentity{PID: pid, Start: fields[19]}, parent, fields[0], nil
}

// processGroupSession 读取进程组与会话, 用于判断训练进程树是否仍有成员存活.
func processGroupSession(pid int) (group, session int, state string, err error) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0, 0, "", err
	}
	text := string(data)
	open := strings.LastIndex(text, ")")
	if open < 0 {
		return 0, 0, "", fmt.Errorf("invalid stat for pid %d", pid)
	}
	fields := strings.Fields(text[open+1:])
	if len(fields) < 20 {
		return 0, 0, "", fmt.Errorf("invalid stat for pid %d", pid)
	}
	group, err = strconv.Atoi(fields[2])
	if err != nil {
		return 0, 0, "", err
	}
	session, err = strconv.Atoi(fields[3])
	return group, session, fields[0], err
}

// TreeAlive 判断一次训练是否仍有后代进程存活. 根进程退出后后代会被
// reparent, 所以必须按进程组, 会话和继承的 run 环境标记判断, 不能只信根 PID.
// 返回 true 时 reason 说明命中的证据.
func TreeAlive(group, session int, marker string) (bool, string, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return false, "", err
	}
	self := os.Getpid()
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		// supervisor 自身单独按身份核验, 这里只找它名下的训练进程.
		if err != nil || pid == self || pid == session {
			continue
		}
		procGroup, procSession, state, err := processGroupSession(pid)
		if err != nil || state == "Z" || state == "X" {
			continue
		}
		if group > 0 && procGroup == group {
			return true, fmt.Sprintf("pid %d is still in worker process group %d", pid, group), nil
		}
		if session > 0 && procSession == session {
			return true, fmt.Sprintf("pid %d is still in supervisor session %d", pid, session), nil
		}
		if marker == "" {
			continue
		}
		environ, err := os.ReadFile(fmt.Sprintf("/proc/%d/environ", pid))
		if err != nil {
			continue
		}
		for _, item := range strings.Split(string(environ), "\x00") {
			if item == "XDL_DASHBOARD_MANIFEST="+marker {
				return true, fmt.Sprintf("pid %d still carries this run's manifest environment", pid), nil
			}
		}
	}
	return false, "", nil
}

func Matches(identity store.ProcessIdentity) bool {
	if identity.PID <= 0 || identity.Start == "" {
		return false
	}
	current, err := Identity(identity.PID)
	return err == nil && current == identity
}

// SignalVerified pins the process with pidfd before delivering the signal so a
// recycled PID can never receive it.
func SignalVerified(identity store.ProcessIdentity, signal unix.Signal) error {
	if !Matches(identity) {
		return fmt.Errorf("process %d identity changed", identity.PID)
	}
	fd, err := unix.PidfdOpen(identity.PID, 0)
	if err != nil {
		return err
	}
	defer unix.Close(fd)
	if !Matches(identity) {
		return fmt.Errorf("process %d exited before the signal was delivered", identity.PID)
	}
	return unix.PidfdSendSignal(fd, signal, nil, 0)
}

func LockFile(path string) (fileCloser, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	fd, err := unix.Open(path, unix.O_CREAT|unix.O_RDWR|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0o600)
	if err != nil {
		return nil, err
	}
	file := os.NewFile(uintptr(fd), path)
	if err := unix.Flock(fd, unix.LOCK_EX|unix.LOCK_NB); err != nil {
		file.Close()
		return nil, err
	}
	return file, nil
}

// KillAdopted kills only children of this subreaper, so a supervisor never
// signals a process it does not own.
func KillAdopted() error {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return err
	}
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil {
			continue
		}
		_, parent, _, err := processStat(pid)
		if err != nil || parent != os.Getpid() {
			continue
		}
		identity, err := Identity(pid)
		if err != nil {
			continue
		}
		if err := SignalVerified(identity, unix.SIGKILL); err != nil && err != unix.ESRCH {
			return err
		}
	}
	return nil
}

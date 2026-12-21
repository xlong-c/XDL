//go:build linux

package supervisor

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/hostproc"
	"github.com/xlong-c/xdl-dashboard/internal/runner"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const version = 1

type Manager struct {
	cfg  config.Config
	db   *store.Store
	boot string
}

func New(cfg config.Config, db *store.Store) (*Manager, error) {
	boot, err := hostproc.BootID()
	if err != nil {
		return nil, err
	}
	return &Manager{cfg: cfg, db: db, boot: boot}, nil
}

type launchSpec struct {
	Database, Project, Python, Module, RunID, Generation string
	Alerts                                               config.Alerts
}

func lockPath(run store.Run) string { return filepath.Join(run.OutputDir, ".supervisor.lock") }

func (m *Manager) Start(ctx context.Context, run store.Run) error {
	lock, err := hostproc.LockFile(lockPath(run))
	if err != nil {
		return err
	}
	defer lock.Close()
	var token [16]byte
	if _, err := rand.Read(token[:]); err != nil {
		return err
	}
	generation := hex.EncodeToString(token[:])
	spec, err := json.Marshal(launchSpec{
		Database: m.cfg.DatabasePath, Project: m.cfg.ProjectRoot, Python: m.cfg.PythonExecutable,
		Module: m.cfg.WorkerModule, RunID: run.ID, Generation: generation, Alerts: m.cfg.Alerts,
	})
	if err != nil {
		return err
	}
	logFile, err := os.OpenFile(filepath.Join(run.OutputDir, "supervisor.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer logFile.Close()
	if err := m.db.ClaimRun(ctx, run.ID, store.RunSupervisor{Version: version, Generation: generation, BootID: m.boot}); err != nil {
		return err
	}
	// /proc/self/exe keeps the running server's version across an atomic replacement.
	cmd := exec.Command("/proc/self/exe", "supervise", string(spec))
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	cmd.ExtraFiles = []*os.File{lock}
	cmd.Stdout, cmd.Stderr = logFile, logFile
	if err := cmd.Start(); err != nil {
		return errors.Join(err, m.db.FinishManagedRun(ctx, run.ID, generation, store.StatusFailed, err.Error()))
	}
	go func() {
		if err := cmd.Wait(); err != nil {
			log.Printf("supervisor %s: %v", run.ID, err)
		}
	}()
	return nil
}

// Reconcile releases a reservation only when the whole training tree is provably
// gone. A lost supervisor with a live worker keeps the reservation and reports.
func (m *Manager) Reconcile(ctx context.Context, item store.ScheduledRun) error {
	lease := item.Supervisor
	if lease.Released || m.live(lease) {
		return nil
	}
	const lost = "run supervisor identity cannot be verified; device reservation retained"
	lock, err := hostproc.LockFile(lockPath(item.Run))
	if errors.Is(err, unix.EWOULDBLOCK) {
		// Before publication the inherited lock proves the handoff is still in flight.
		if lease.Supervisor.PID == 0 {
			return nil
		}
		return m.db.DiagnoseSupervisor(ctx, item.ID, lease.Generation, lost)
	}
	if err != nil {
		return err
	}
	defer lock.Close()
	current, err := m.db.GetSupervisor(ctx, item.ID)
	if err != nil {
		return err
	}
	if current.Released || m.live(current) {
		return nil
	}
	if current.BootID != m.boot {
		return m.db.FinishManagedRun(ctx, item.ID, current.Generation, store.StatusInterrupted, "host rebooted while the run was active")
	}
	if current.Supervisor.PID == 0 {
		return m.db.FinishManagedRun(ctx, item.ID, current.Generation, store.StatusInterrupted, "supervisor startup was interrupted")
	}
	if !hostproc.Matches(current.Supervisor) && !hostproc.Matches(current.Worker) {
		// 根进程消失不等于训练树消失: launcher/rank 等后代可能已被 reparent.
		alive, evidence, err := hostproc.TreeAlive(current.PGID, current.Supervisor.PID, item.Run.ManifestPath)
		if err != nil {
			return err
		}
		if alive {
			return m.db.DiagnoseSupervisor(ctx, item.ID, current.Generation,
				"worker root exited but the training tree is still alive ("+evidence+"); device reservation retained")
		}
		return m.db.FinishManagedRun(ctx, item.ID, current.Generation, store.StatusInterrupted, "supervisor, worker and their descendants exited without a terminal record")
	}
	return m.db.DiagnoseSupervisor(ctx, item.ID, current.Generation, lost)
}

func (m *Manager) live(lease store.RunSupervisor) bool {
	return !lease.Released && lease.Version == version && lease.BootID == m.boot && hostproc.Matches(lease.Supervisor)
}

func (m *Manager) Verify(lease store.RunSupervisor) error {
	if !m.live(lease) || !hostproc.Matches(lease.Worker) {
		return errors.New("run supervisor or worker is not active or its identity cannot be verified")
	}
	return nil
}

func (m *Manager) ProcessID(lease store.RunSupervisor) int {
	if m.Verify(lease) == nil {
		return lease.Worker.PID
	}
	return 0
}

func address(generation string) string { return "@xdl-dashboard-run-v1-" + generation }

func (m *Manager) Stop(ctx context.Context, lease store.RunSupervisor) error {
	if !m.live(lease) {
		return errors.New("run supervisor is not active or its identity cannot be verified")
	}
	dialer := net.Dialer{Timeout: time.Second}
	conn, err := dialer.DialContext(ctx, "unix", address(lease.Generation))
	if err != nil {
		return err
	}
	defer conn.Close()
	peer, err := credentials(conn.(*net.UnixConn))
	if err != nil || int(peer.Pid) != lease.Supervisor.PID || peer.Uid != uint32(os.Geteuid()) || !m.live(lease) {
		return errors.New("run supervisor socket identity mismatch")
	}
	if err := conn.SetDeadline(time.Now().Add(time.Second)); err != nil {
		return err
	}
	if _, err := io.WriteString(conn, "kill\n"); err != nil {
		return err
	}
	var reply [3]byte
	if _, err := io.ReadFull(conn, reply[:]); err != nil {
		return err
	}
	if string(reply[:]) != "ok\n" {
		return errors.New("supervisor rejected force stop")
	}
	return nil
}

func credentials(conn *net.UnixConn) (*unix.Ucred, error) {
	raw, err := conn.SyscallConn()
	if err != nil {
		return nil, err
	}
	var peer *unix.Ucred
	var peerErr error
	err = raw.Control(func(fd uintptr) { peer, peerErr = unix.GetsockoptUcred(int(fd), unix.SOL_SOCKET, unix.SO_PEERCRED) })
	return peer, errors.Join(err, peerErr)
}

func Serve(encoded string) error {
	var spec launchSpec
	if err := json.Unmarshal([]byte(encoded), &spec); err != nil {
		return err
	}
	lock := os.NewFile(3, "inherited run lock")
	defer lock.Close()
	unix.CloseOnExec(3)
	db, err := store.Open(spec.Database)
	if err != nil {
		return err
	}
	defer db.Close()
	ctx := context.Background()
	run, err := db.GetRun(ctx, spec.RunID)
	if err != nil {
		return err
	}
	lockInfo, err := lock.Stat()
	if err != nil {
		return err
	}
	pathInfo, err := os.Stat(lockPath(run))
	if err != nil || !os.SameFile(lockInfo, pathInfo) {
		return errors.New("inherited run lock does not match run")
	}
	if err := unix.Flock(3, unix.LOCK_EX|unix.LOCK_NB); err != nil {
		return err
	}
	lease, err := db.GetSupervisor(ctx, run.ID)
	if err != nil {
		return err
	}
	boot, err := hostproc.BootID()
	if err != nil {
		return err
	}
	if lease.Generation != spec.Generation || lease.Version != version || lease.BootID != boot || lease.Released {
		return errors.New("invalid run supervisor claim")
	}
	finish := func(status, message string) error {
		return db.FinishManagedRun(ctx, run.ID, spec.Generation, status, message)
	}
	if err := unix.Prctl(unix.PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0); err != nil {
		return finish(store.StatusFailed, err.Error())
	}
	identity, err := hostproc.Identity(os.Getpid())
	if err != nil {
		return finish(store.StatusFailed, err.Error())
	}
	if err := db.SetSupervisor(ctx, run.ID, spec.Generation, identity); err != nil {
		return err
	}
	listener, err := net.ListenUnix("unix", &net.UnixAddr{Name: address(spec.Generation), Net: "unix"})
	if err != nil {
		return finish(store.StatusFailed, err.Error())
	}
	control, cancel := context.WithCancel(ctx)
	defer cancel()
	done := make(chan struct{})
	go func() { defer close(done); acceptControl(listener, cancel) }()
	worker := runner.New(config.Config{ProjectRoot: spec.Project, PythonExecutable: spec.Python, WorkerModule: spec.Module, Alerts: spec.Alerts}, db, events.NewHub(32))
	status, message, runErr := worker.RunManaged(control, run, func(pid int) error {
		process, err := hostproc.Identity(pid)
		if errors.Is(err, os.ErrProcessDone) {
			return nil
		}
		if err != nil {
			return err
		}
		return db.SetManagedWorker(ctx, run.ID, spec.Generation, process)
	}, drainChildren)
	listener.Close()
	<-done
	if runErr != nil {
		return errors.Join(runErr, db.DiagnoseSupervisor(ctx, run.ID, spec.Generation, runErr.Error()))
	}
	return finish(status, message)
}

func acceptControl(listener *net.UnixListener, cancel context.CancelFunc) {
	for {
		conn, err := listener.AcceptUnix()
		if err != nil {
			return
		}
		peer, err := credentials(conn)
		if err == nil && peer.Uid == uint32(os.Geteuid()) {
			_ = conn.SetDeadline(time.Now().Add(time.Second))
			var request [5]byte
			if _, err := io.ReadFull(conn, request[:]); err == nil && string(request[:]) == "kill\n" {
				cancel()
				_, _ = io.WriteString(conn, "ok\n")
			}
		}
		conn.Close()
	}
}

func drainChildren() error {
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		pid, err := unix.Wait4(-1, nil, unix.WNOHANG, nil)
		if err == unix.ECHILD {
			return nil
		}
		if err != nil && err != unix.EINTR {
			return err
		}
		if pid > 0 {
			continue
		}
		if err := hostproc.KillAdopted(); err != nil {
			return err
		}
		time.Sleep(20 * time.Millisecond)
	}
	return fmt.Errorf("waiting for adopted worker descendants timed out")
}

//go:build !linux

package supervisor

import (
	"context"
	"errors"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

var errUnsupported = errors.New("dashboard run supervision requires Linux or WSL")

type Manager struct{}

func New(config.Config, *store.Store) (*Manager, error) { return nil, errUnsupported }

func (m *Manager) Start(context.Context, store.Run) error { return errUnsupported }

func (m *Manager) Reconcile(context.Context, store.ScheduledRun) error { return errUnsupported }

func (m *Manager) Verify(store.RunSupervisor) error { return errUnsupported }

func (m *Manager) Stop(context.Context, store.RunSupervisor) error { return errUnsupported }

func (m *Manager) ProcessID(store.RunSupervisor) int { return 0 }

func Serve(string) error { return errUnsupported }

var _ queue.Supervisor = (*Manager)(nil)

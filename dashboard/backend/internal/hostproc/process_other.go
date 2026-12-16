//go:build !linux

package hostproc

import (
	"errors"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

var errUnsupported = errors.New("process identity inspection requires Linux or WSL")

func BootID() (string, error) { return "", errUnsupported }

func Identity(int) (store.ProcessIdentity, error) { return store.ProcessIdentity{}, errUnsupported }

func Matches(store.ProcessIdentity) bool { return false }

func TreeAlive(int, int, string) (bool, string, error) { return false, "", errUnsupported }

func LockFile(string) (fileCloser, error) { return nil, errUnsupported }

func KillAdopted() error { return errUnsupported }

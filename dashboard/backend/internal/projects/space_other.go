//go:build !linux

package projects

import "errors"

func freeBytes(_ string) (uint64, error) {
	return 0, errors.New("disk space probing is unavailable on this platform")
}

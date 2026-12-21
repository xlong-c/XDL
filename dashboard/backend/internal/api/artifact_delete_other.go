//go:build !windows

package api

import "io/fs"

func plainCheckpointEntry(info fs.FileInfo) bool {
	return info.Mode()&fs.ModeSymlink == 0
}

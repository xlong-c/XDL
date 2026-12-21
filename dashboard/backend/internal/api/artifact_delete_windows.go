package api

import (
	"io/fs"
	"syscall"
)

func plainCheckpointEntry(info fs.FileInfo) bool {
	attrs, ok := info.Sys().(*syscall.Win32FileAttributeData)
	return ok && attrs.FileAttributes&syscall.FILE_ATTRIBUTE_REPARSE_POINT == 0
}

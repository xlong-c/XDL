// Package runartifact implements run-scoped image path validation.
package runartifact

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
)

var ErrPath = errors.New("image path must be relative to the run output")
var ErrType = errors.New("only completed PNG, JPEG and WebP files are supported")

func Extension(relative string) string {
	extension := strings.ToLower(path.Ext(relative))
	switch extension {
	case ".png", ".jpg", ".jpeg", ".webp":
		return extension
	default:
		return ""
	}
}

// Open uses os.Root so resolution stays inside the run even if a symlink changes.
func Open(directory, relative string) (*os.File, os.FileInfo, error) {
	if !fs.ValidPath(relative) || relative == "." || strings.Contains(relative, "\\") || !filepath.IsLocal(filepath.FromSlash(relative)) {
		return nil, nil, ErrPath
	}
	if Extension(relative) == "" {
		return nil, nil, ErrType
	}
	root, err := os.OpenRoot(directory)
	if err != nil {
		return nil, nil, err
	}
	defer root.Close()
	local := filepath.FromSlash(relative)
	info, err := root.Lstat(local)
	if err != nil {
		return nil, nil, err
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return nil, nil, fmt.Errorf("%w: image must be a non-empty regular file", ErrType)
	}
	file, err := root.Open(local)
	if err != nil {
		return nil, nil, err
	}
	info, err = file.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		file.Close()
		return nil, nil, ErrType
	}
	return file, info, nil
}

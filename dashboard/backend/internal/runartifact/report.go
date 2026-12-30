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

// MaxReportBytes bounds a single report read and response body.
const MaxReportBytes int64 = 1 << 20

var (
	ErrReportPath     = errors.New("report path must be a top-level Markdown or JSON file under reports")
	ErrReportType     = errors.New("only reports/*.md and reports/*.json files are supported")
	ErrReportTooLarge = errors.New("report exceeds the 1 MiB read limit")
)

// ReportFormat returns the report format for top-level files under reports/.
func ReportFormat(relative string) string {
	if !fs.ValidPath(relative) || strings.Contains(relative, "\\") {
		return ""
	}
	parts := strings.Split(relative, "/")
	if len(parts) != 2 || parts[0] != "reports" {
		return ""
	}
	switch strings.ToLower(path.Ext(parts[1])) {
	case ".md":
		return "markdown"
	case ".json":
		return "json"
	default:
		return ""
	}
}

// OpenReport opens a bounded report regular file through os.Root without following symlinks.
func OpenReport(directory, relative string) (*os.File, os.FileInfo, error) {
	if !fs.ValidPath(relative) || strings.Contains(relative, "\\") || !filepath.IsLocal(filepath.FromSlash(relative)) {
		return nil, nil, ErrReportPath
	}
	parts := strings.Split(relative, "/")
	if len(parts) != 2 || parts[0] != "reports" {
		return nil, nil, ErrReportPath
	}
	if ReportFormat(relative) == "" {
		return nil, nil, ErrReportType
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
		return nil, nil, fmt.Errorf("%w: report must be a non-empty regular file", ErrReportType)
	}
	if info.Size() > MaxReportBytes {
		return nil, nil, ErrReportTooLarge
	}
	file, err := root.Open(local)
	if err != nil {
		return nil, nil, err
	}
	info, err = file.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		file.Close()
		return nil, nil, ErrReportType
	}
	if info.Size() > MaxReportBytes {
		file.Close()
		return nil, nil, ErrReportTooLarge
	}
	return file, info, nil
}

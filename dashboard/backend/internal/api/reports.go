package api

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/xlong-c/xdl-dashboard/internal/runartifact"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const runReportScanLimit = 100

type reportResponse struct {
	Path       string `json:"path"`
	Format     string `json:"format"`
	Content    string `json:"content"`
	SizeBytes  int64  `json:"size_bytes"`
	ModifiedAt string `json:"modified_at"`
}

func indexRunReports(ctx context.Context, database *store.Store, run store.Run, root *os.Root) error {
	info, err := root.Lstat("reports")
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return nil
	}
	entries, err := fs.ReadDir(root.FS(), "reports")
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	count := 0
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
		if count >= runReportScanLimit {
			break
		}
		relative := "reports/" + entry.Name()
		format := runartifact.ReportFormat(relative)
		if format == "" || !entry.Type().IsRegular() {
			continue
		}
		entryInfo, err := entry.Info()
		if err != nil || !entryInfo.Mode().IsRegular() || entryInfo.Size() == 0 {
			continue
		}
		size := entryInfo.Size()
		modified := entryInfo.ModTime().UTC()
		count++
		if err := database.RecordArtifact(ctx, store.Artifact{
			RunID: run.ID, Kind: "report", RelativePath: relative,
			CreatedAt: modified, SizeBytes: &size,
			Metadata: map[string]any{
				"size_bytes": size, "extension": strings.ToLower(path.Ext(relative)),
				"format": format, "modified_at": modified.Format(time.RFC3339Nano),
			},
		}); err != nil {
			return err
		}
	}
	return nil
}

func (s *Server) handleReportFile(writer http.ResponseWriter, request *http.Request, runID, relative string) {
	run, err := s.manager.Get(request.Context(), runID)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) || errors.Is(err, os.ErrNotExist) {
			writeError(writer, http.StatusNotFound, "run_not_found", "run was not found")
			return
		}
		writeError(writer, http.StatusInternalServerError, "run_lookup_failed", err.Error())
		return
	}
	file, info, err := runartifact.OpenReport(run.OutputDir, relative)
	if err != nil {
		switch {
		case errors.Is(err, runartifact.ErrReportPath):
			writeError(writer, http.StatusBadRequest, "invalid_report_path", err.Error())
		case errors.Is(err, runartifact.ErrReportType):
			writeError(writer, http.StatusForbidden, "report_type_denied", "only reports/*.md and reports/*.json files can be read")
		case errors.Is(err, runartifact.ErrReportTooLarge):
			writeError(writer, http.StatusRequestEntityTooLarge, "report_too_large", "report exceeds the 1 MiB read limit")
		case errors.Is(err, fs.ErrNotExist):
			writeError(writer, http.StatusNotFound, "report_not_found", "report was not found")
		default:
			writeError(writer, http.StatusInternalServerError, "report_read_failed", err.Error())
		}
		return
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, runartifact.MaxReportBytes+1))
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "report_read_failed", err.Error())
		return
	}
	if int64(len(data)) > runartifact.MaxReportBytes {
		writeError(writer, http.StatusRequestEntityTooLarge, "report_too_large", "report exceeds the 1 MiB read limit")
		return
	}
	if !utf8.Valid(data) {
		writeError(writer, http.StatusUnprocessableEntity, "report_not_utf8", "report must be UTF-8 text")
		return
	}
	writeJSON(writer, http.StatusOK, reportResponse{
		Path: relative, Format: runartifact.ReportFormat(relative), Content: string(data),
		SizeBytes: info.Size(), ModifiedAt: info.ModTime().UTC().Format(time.RFC3339Nano),
	})
}

func reportURL(runID, relative string) string {
	parts := strings.Split(filepath.ToSlash(relative), "/")
	for i := range parts {
		parts[i] = url.PathEscape(parts[i])
	}
	return fmt.Sprintf("/api/runs/%s/report/%s", url.PathEscape(runID), strings.Join(parts, "/"))
}

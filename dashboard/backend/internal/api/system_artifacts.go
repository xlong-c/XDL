package api

import (
	"database/sql"
	"errors"
	"fmt"
	"mime"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/runartifact"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type artifactResponse struct {
	Kind          string         `json:"kind"`
	Path          string         `json:"path"`
	CreatedAt     string         `json:"created_at"`
	SizeBytes     *int64         `json:"size_bytes"`
	ResumeAllowed *bool          `json:"resume_allowed,omitempty"`
	DeleteAllowed bool           `json:"delete_allowed,omitempty"`
	URL           string         `json:"url,omitempty"`
	Metadata      map[string]any `json:"metadata,omitempty"`
}

func (s *Server) handleLatestSystem(writer http.ResponseWriter, request *http.Request) {
	createdAt, payload, err := s.database.LatestSystemSample(request.Context())
	if err == sql.ErrNoRows {
		writeJSON(writer, http.StatusOK, map[string]any{"sample": map[string]any{}})
		return
	}
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "system_sample_failed", err.Error())
		return
	}
	writeJSON(writer, http.StatusOK, map[string]any{"created_at": createdAt.Format(time.RFC3339Nano), "sample": payload})
}

func (s *Server) handleArtifacts(writer http.ResponseWriter, request *http.Request, runID string) {
	ctx := request.Context()
	var run store.Run
	var artifacts []store.Artifact
	err := s.manager.WithCheckpointLock(func() error {
		var err error
		run, err = s.manager.Get(ctx, runID)
		if err != nil {
			return err
		}
		if err := indexRunArtifacts(ctx, s.database, run); err != nil {
			return err
		}
		run, err = s.manager.Get(ctx, runID)
		if err != nil {
			return err
		}
		artifacts, err = s.database.ListArtifacts(ctx, runID)
		return err
	})
	if errors.Is(err, sql.ErrNoRows) {
		writeError(writer, http.StatusNotFound, "run_not_found", "run was not found")
		return
	}
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "artifact_index_failed", err.Error())
		return
	}
	root, err := os.OpenRoot(run.OutputDir)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "artifacts_failed", err.Error())
		return
	}
	defer root.Close()
	var checkpoints []string
	for _, artifact := range artifacts {
		if artifact.Kind == "checkpoint" {
			checkpoints = append(checkpoints, artifact.RelativePath)
		}
	}
	resumeErrors := s.manager.CheckpointResumeErrors(request.Context(), run, checkpoints)
	result := make([]artifactResponse, 0, len(artifacts))
	var totalSize int64
	var unknownSizes int
	deleteRoot, deleteRootErr := openPlainRoot(run.OutputDir)
	if deleteRootErr == nil {
		defer deleteRoot.Close()
	}
	for _, artifact := range artifacts {
		if _, statErr := root.Lstat(filepath.FromSlash(artifact.RelativePath)); statErr != nil {
			continue
		}
		if artifact.SizeBytes == nil {
			unknownSizes++
		} else {
			totalSize += *artifact.SizeBytes
		}
		item := artifactResponse{
			Kind: artifact.Kind, Path: artifact.RelativePath,
			CreatedAt: artifact.CreatedAt.Format(time.RFC3339Nano),
			SizeBytes: artifact.SizeBytes, Metadata: artifact.Metadata,
		}
		if artifact.Kind == "checkpoint" {
			allowed := resumeErrors[artifact.RelativePath] == nil
			item.ResumeAllowed = &allowed
			if deleteRoot != nil && store.CheckpointTerminal(run.Status) && validCheckpointDeletePath(artifact.RelativePath) {
				parent, err := checkpointParent(deleteRoot, artifact.RelativePath)
				if err == nil {
					_, _, err = planCheckpointFiles(parent, filepath.Base(artifact.RelativePath))
					item.DeleteAllowed = err == nil
					if parent != deleteRoot {
						parent.Close()
					}
				}
			}
		}
		if artifact.Kind == "preview" || artifact.Kind == "image" {
			item.URL = artifactURL(runID, artifact.RelativePath)
		}
		if artifact.Kind == "report" && runartifact.ReportFormat(artifact.RelativePath) != "" {
			item.URL = reportURL(runID, artifact.RelativePath)
		}
		result = append(result, item)
	}
	writeJSON(writer, http.StatusOK, map[string]any{"artifacts": result, "checkpoint_path": run.CheckpointPath,
		"total_size_bytes": totalSize, "unknown_size_count": unknownSizes})
}

func (s *Server) handleArtifactFile(writer http.ResponseWriter, request *http.Request, runID, relative string) {
	run, err := s.manager.Get(request.Context(), runID)
	if err != nil {
		writeError(writer, http.StatusNotFound, "run_not_found", err.Error())
		return
	}
	file, info, err := runartifact.Open(run.OutputDir, relative)
	if err != nil {
		switch {
		case errors.Is(err, runartifact.ErrPath):
			writeError(writer, http.StatusBadRequest, "invalid_artifact_path", "artifact path must stay inside the run output")
		case errors.Is(err, runartifact.ErrType):
			writeError(writer, http.StatusForbidden, "artifact_type_denied", "only completed image artifacts can be previewed")
		default:
			writeError(writer, http.StatusNotFound, "artifact_not_found", "artifact was not found")
		}
		return
	}
	defer file.Close()
	contentType := mime.TypeByExtension(runartifact.Extension(relative))
	if contentType == "" {
		contentType = "application/octet-stream"
	}
	writer.Header().Set("Content-Type", contentType)
	writer.Header().Set("Content-Disposition", "inline")
	writer.Header().Set("X-Content-Type-Options", "nosniff")
	http.ServeContent(writer, request, info.Name(), info.ModTime(), file)
}

func artifactURL(runID, relative string) string {
	parts := strings.Split(filepath.ToSlash(relative), "/")
	for i := range parts {
		parts[i] = url.PathEscape(parts[i])
	}
	return fmt.Sprintf("/api/runs/%s/artifact/%s", url.PathEscape(runID), strings.Join(parts, "/"))
}

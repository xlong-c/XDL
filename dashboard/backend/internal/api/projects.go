package api

import (
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/projects"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type projectResponse struct {
	ID              string `json:"id"`
	Name            string `json:"name"`
	ProjectRoot     string `json:"project_root"`
	OutputRoot      string `json:"output_root"`
	Environment     string `json:"environment,omitempty"`
	CreatedAt       string `json:"created_at"`
	UpdatedAt       string `json:"updated_at"`
	ExperimentCount int    `json:"experiment_count"`
	RunCount        int    `json:"run_count"`
	Default         bool   `json:"default,omitempty"`
}

func (s *Server) projectResponse(request *http.Request, project store.Project) projectResponse {
	response := projectResponse{
		ID: project.ID, Name: project.Name, ProjectRoot: project.ProjectRoot,
		OutputRoot: project.OutputRoot, Environment: project.Environment,
		CreatedAt: project.CreatedAt.Format(time.RFC3339Nano),
		UpdatedAt: project.UpdatedAt.Format(time.RFC3339Nano),
		Default:   project.ID == store.DefaultProjectID,
	}
	if experiments, err := s.database.ListExperiments(request.Context(), project.ID); err == nil {
		response.ExperimentCount = len(experiments)
	}
	if runs, err := s.database.ListRunsByProject(request.Context(), project.ID, "", 1000); err == nil {
		response.RunCount = len(runs)
	}
	return response
}

func (s *Server) handleListProjects(writer http.ResponseWriter, request *http.Request) {
	items, err := s.database.ListProjects(request.Context())
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "list_failed", err.Error())
		return
	}
	response := make([]projectResponse, 0, len(items))
	for _, item := range items {
		response = append(response, s.projectResponse(request, item))
	}
	writeJSON(writer, http.StatusOK, map[string]any{
		"projects": response, "default_project_id": store.DefaultProjectID,
	})
}

func (s *Server) handleCreateProject(writer http.ResponseWriter, request *http.Request) {
	var input projects.CreateRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	preflight, err := s.projects.Preflight(request.Context(), input, "")
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	if !preflight.Valid {
		writeJSON(writer, http.StatusBadRequest, map[string]any{
			"error":     map[string]string{"code": "preflight_failed", "message": "目录预检未通过"},
			"preflight": preflight,
		})
		return
	}
	project, err := s.projects.Create(request.Context(), input)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	writeJSON(writer, http.StatusCreated, s.projectResponse(request, project))
}

func (s *Server) handleOpenProject(writer http.ResponseWriter, request *http.Request) {
	var input projects.OpenRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	result, err := s.projects.Open(request.Context(), input)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	payload := map[string]any{
		"needs_confirmation": result.NeedsConfirm,
	}
	if result.Project != nil {
		payload["project"] = s.projectResponse(request, *result.Project)
	}
	if result.Initialization != nil {
		payload["initialization"] = result.Initialization
	}
	writeJSON(writer, http.StatusOK, payload)
}

func (s *Server) handleProjectPath(writer http.ResponseWriter, request *http.Request, path string) {
	parts := strings.Split(strings.Trim(path, "/"), "/")
	if len(parts) == 0 || parts[0] == "" {
		writeError(writer, http.StatusNotFound, "project_not_found", "project id is missing")
		return
	}
	projectID := parts[0]
	project, err := s.database.GetProject(request.Context(), projectID)
	if err != nil {
		writeError(writer, http.StatusNotFound, "project_not_found", "project not found")
		return
	}
	switch {
	case len(parts) == 1 && request.Method == http.MethodGet:
		writeJSON(writer, http.StatusOK, s.projectResponse(request, project))
	case len(parts) == 1 && request.Method == http.MethodPatch:
		s.handleUpdateProject(writer, request, project)
	case len(parts) == 2 && parts[1] == "preflight" && request.Method == http.MethodPost:
		var input projects.CreateRequest
		if err := decodeJSON(request, &input); err != nil && !errors.Is(err, io.EOF) {
			writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
		if input.ProjectRoot == "" {
			input.ProjectRoot = project.ProjectRoot
		}
		if input.OutputRoot == "" {
			input.OutputRoot = project.OutputRoot
		}
		preflight, err := s.projects.Preflight(request.Context(), input, project.ID)
		if err != nil {
			writeProjectError(writer, err)
			return
		}
		writeJSON(writer, http.StatusOK, preflight)
	case len(parts) == 2 && parts[1] == "files" && request.Method == http.MethodGet:
		s.handleProjectFiles(writer, request, project)
	case len(parts) == 2 && parts[1] == "experiments" && request.Method == http.MethodGet:
		s.handleListExperiments(writer, request, project)
	case len(parts) == 2 && parts[1] == "experiments" && request.Method == http.MethodPost:
		s.handleCreateExperiment(writer, request, project)
	case len(parts) == 2 && parts[1] == "rescan" && request.Method == http.MethodPost:
		s.handleRescanProject(writer, request, project)
	case len(parts) == 2 && parts[1] == "runs" && request.Method == http.MethodGet:
		s.handleProjectRuns(writer, request, project)
	default:
		writeError(writer, http.StatusNotFound, "not_found", "project endpoint not found")
	}
}

func (s *Server) handleUpdateProject(writer http.ResponseWriter, request *http.Request, project store.Project) {
	var input projects.UpdateRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	updated, err := s.projects.Update(request.Context(), project.ID, input)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	writeJSON(writer, http.StatusOK, s.projectResponse(request, updated))
}

func (s *Server) handleProjectFiles(writer http.ResponseWriter, request *http.Request, project store.Project) {
	relative := request.URL.Query().Get("path")
	if request.URL.Query().Get("content") == "1" {
		content, err := s.projects.ReadFile(request.Context(), project.ID, relative)
		if err != nil {
			writeProjectError(writer, err)
			return
		}
		writeJSON(writer, http.StatusOK, content)
		return
	}
	depth := 3
	if raw := request.URL.Query().Get("depth"); raw != "" {
		if parsed, err := strconv.Atoi(raw); err == nil {
			depth = parsed
		}
	}
	entries, err := s.projects.Tree(request.Context(), project.ID, relative, depth)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	writeJSON(writer, http.StatusOK, map[string]any{"path": relative, "entries": entries})
}

func (s *Server) handleDirectories(writer http.ResponseWriter, request *http.Request) {
	path := request.URL.Query().Get("path")
	listing, err := s.projects.ListDirectory(request.Context(), path)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	writeJSON(writer, http.StatusOK, listing)
}

func (s *Server) handleCreateDirectory(writer http.ResponseWriter, request *http.Request) {
	var input struct {
		Parent string `json:"parent"`
		Name   string `json:"name"`
	}
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	created, err := s.projects.CreateDirectory(request.Context(), input.Parent, input.Name)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	writeJSON(writer, http.StatusCreated, map[string]any{"path": created})
}

func writeProjectError(writer http.ResponseWriter, err error) {
	var projectErr *projects.Error
	if errors.As(err, &projectErr) {
		status := projectErr.Status
		if status == 0 {
			status = http.StatusBadRequest
		}
		payload := map[string]any{
			"error": map[string]string{"code": projectErr.Code, "message": projectErr.Message},
		}
		if projectErr.Field != "" {
			payload["field"] = projectErr.Field
		}
		writeJSON(writer, status, payload)
		return
	}
	var scoped *projectError
	if errors.As(err, &scoped) {
		writeError(writer, scoped.status, scoped.code, scoped.message)
		return
	}
	if errors.Is(err, store.ErrProjectNotFound) {
		writeError(writer, http.StatusNotFound, "project_not_found", "project not found")
		return
	}
	if errors.Is(err, store.ErrExperimentNotFound) {
		writeError(writer, http.StatusNotFound, "experiment_not_found", "experiment not found")
		return
	}
	writeError(writer, http.StatusInternalServerError, "project_failed", err.Error())
}

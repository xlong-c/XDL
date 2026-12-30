package api

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
	"gopkg.in/yaml.v3"
)

type experimentResponse struct {
	ID           string          `json:"id"`
	ProjectID    string          `json:"project_id"`
	Name         string          `json:"name"`
	Purpose      string          `json:"purpose"`
	Notes        string          `json:"notes"`
	Revision     int             `json:"revision"`
	WorkflowID   string          `json:"workflow_id,omitempty"`
	WorkflowHash string          `json:"workflow_snapshot_hash,omitempty"`
	SourceKind   string          `json:"source_kind,omitempty"`
	SourcePath   string          `json:"source_path,omitempty"`
	CreatedAt    string          `json:"created_at"`
	UpdatedAt    string          `json:"updated_at"`
	Workflow     json.RawMessage `json:"workflow,omitempty"`
}

type createExperimentRequest struct {
	Name       string          `json:"name"`
	Purpose    string          `json:"purpose"`
	SourceKind string          `json:"source_kind"`
	SourcePath string          `json:"source_path"`
	Workflow   json.RawMessage `json:"workflow"`
}

type updateExperimentRequest struct {
	ExpectedRevision int             `json:"expected_revision"`
	Name             *string         `json:"name"`
	Purpose          *string         `json:"purpose"`
	Notes            *string         `json:"notes"`
	SourceKind       *string         `json:"source_kind"`
	SourcePath       *string         `json:"source_path"`
	Workflow         json.RawMessage `json:"workflow"`
}

func (s *Server) experimentResponse(request *http.Request, experiment store.Experiment, includeWorkflow bool) experimentResponse {
	response := experimentResponse{
		ID: experiment.ID, ProjectID: experiment.ProjectID, Name: experiment.Name,
		Purpose: experiment.Purpose, Notes: experiment.Notes, Revision: experiment.Revision,
		WorkflowID: experiment.WorkflowID, SourceKind: experiment.SourceKind,
		SourcePath: experiment.SourcePath,
		CreatedAt:  experiment.CreatedAt.Format(time.RFC3339Nano),
		UpdatedAt:  experiment.UpdatedAt.Format(time.RFC3339Nano),
	}
	if experiment.WorkflowID != "" {
		if item, err := s.database.GetWorkflow(request.Context(), experiment.WorkflowID); err == nil {
			response.WorkflowHash = item.SnapshotHash
			if includeWorkflow {
				response.Workflow = json.RawMessage(item.SnapshotJSON)
			}
		}
	}
	return response
}

func (s *Server) handleListExperiments(writer http.ResponseWriter, request *http.Request, project store.Project) {
	items, err := s.database.ListExperiments(request.Context(), project.ID)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "list_failed", err.Error())
		return
	}
	response := make([]experimentResponse, 0, len(items))
	for _, item := range items {
		response = append(response, s.experimentResponse(request, item, false))
	}
	writeJSON(writer, http.StatusOK, map[string]any{"experiments": response})
}

func (s *Server) handleCreateExperiment(writer http.ResponseWriter, request *http.Request, project store.Project) {
	var input createExperimentRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	name := strings.TrimSpace(input.Name)
	if name == "" {
		writeError(writer, http.StatusBadRequest, "name_required", "experiment name is required")
		return
	}
	id, err := workflow.NewID("exp-")
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "id_failed", err.Error())
		return
	}
	now := time.Now().UTC()
	experiment := store.Experiment{
		ID: id, ProjectID: project.ID, Name: name, Purpose: strings.TrimSpace(input.Purpose),
		Notes: "", Revision: 1, SourceKind: strings.TrimSpace(input.SourceKind),
		SourcePath: strings.TrimSpace(input.SourcePath), CreatedAt: now, UpdatedAt: now,
	}
	var workflowBytes []byte
	if len(input.Workflow) > 0 && string(input.Workflow) != "null" {
		item, canonical, issues, err := s.prepareExperimentWorkflow(request.Context(), project.ID, id, input.Workflow)
		if err != nil {
			writeError(writer, http.StatusInternalServerError, "workflow_failed", err.Error())
			return
		}
		if len(issues) > 0 {
			writeIssues(writer, http.StatusBadRequest, "invalid_workflow", "workflow snapshot rejected", issues)
			return
		}
		experiment.WorkflowID = item.ID
		workflowBytes = canonical
	}
	directory := experimentDirectory(project, id)
	if err := writeExperimentFiles(directory, experiment, workflowBytes); err != nil {
		writeError(writer, http.StatusInternalServerError, "write_failed", err.Error())
		return
	}
	if err := s.database.InsertExperiment(request.Context(), experiment); err != nil {
		_ = os.RemoveAll(directory)
		if strings.Contains(err.Error(), "UNIQUE") {
			writeError(writer, http.StatusConflict, "experiment_exists", "an experiment with this name already exists")
			return
		}
		writeError(writer, http.StatusInternalServerError, "store_failed", err.Error())
		return
	}
	writeJSON(writer, http.StatusCreated, s.experimentResponse(request, experiment, true))
}

func (s *Server) handleExperimentPath(writer http.ResponseWriter, request *http.Request, path string) {
	parts := strings.Split(strings.Trim(path, "/"), "/")
	if len(parts) == 0 || parts[0] == "" {
		writeError(writer, http.StatusNotFound, "experiment_not_found", "experiment id is missing")
		return
	}
	experiment, err := s.database.GetExperiment(request.Context(), parts[0])
	if err != nil {
		writeError(writer, http.StatusNotFound, "experiment_not_found", "experiment not found")
		return
	}
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	if experiment.ProjectID != scope.ProjectID {
		writeError(writer, http.StatusNotFound, "experiment_not_found", "experiment not found in the selected project")
		return
	}
	project, err := s.database.GetProject(request.Context(), experiment.ProjectID)
	if err != nil {
		writeError(writer, http.StatusNotFound, "project_not_found", "project not found")
		return
	}
	switch {
	case len(parts) == 1 && request.Method == http.MethodGet:
		writeJSON(writer, http.StatusOK, s.experimentResponse(request, experiment, true))
	case len(parts) == 1 && request.Method == http.MethodPut:
		s.handleUpdateExperiment(writer, request, project, experiment)
	case len(parts) == 2 && parts[1] == "copy" && request.Method == http.MethodPost:
		s.handleCopyExperiment(writer, request, project, experiment)
	case len(parts) == 2 && parts[1] == "runs" && request.Method == http.MethodGet:
		runs, err := s.database.ListRunsByProject(request.Context(), project.ID, experiment.ID, 1000)
		if err != nil {
			writeError(writer, http.StatusInternalServerError, "list_failed", err.Error())
			return
		}
		response := make([]runResponse, 0, len(runs))
		for _, run := range runs {
			response = append(response, toRunResponse(run))
		}
		writeJSON(writer, http.StatusOK, map[string]any{"runs": response})
	case len(parts) == 2 && parts[1] == "runs" && request.Method == http.MethodPost:
		s.handleSubmitExperimentRun(writer, request, experiment)
	case len(parts) == 2 && parts[1] == "summary" && request.Method == http.MethodGet:
		s.handleExperimentSummary(writer, request, project, experiment)
	case len(parts) == 2 && parts[1] == "export" && request.Method == http.MethodPost:
		s.handleExportExperiment(writer, request, project, experiment)
	case len(parts) == 2 && parts[1] == "export" && request.Method == http.MethodGet:
		s.handleExportExperiment(writer, request, project, experiment)
	case len(parts) == 2 && parts[1] == "apply-changes" && request.Method == http.MethodPost:
		s.handleApplyChanges(writer, request, project, experiment)
	default:
		writeError(writer, http.StatusNotFound, "not_found", "experiment endpoint not found")
	}
}

func (s *Server) handleUpdateExperiment(writer http.ResponseWriter, request *http.Request, project store.Project, experiment store.Experiment) {
	var input updateExperimentRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	if input.ExpectedRevision <= 0 {
		writeError(writer, http.StatusBadRequest, "revision_required", "expected_revision is required")
		return
	}
	updated := experiment
	if input.Name != nil {
		name := strings.TrimSpace(*input.Name)
		if name == "" {
			writeError(writer, http.StatusBadRequest, "name_required", "experiment name is required")
			return
		}
		updated.Name = name
	}
	if input.Purpose != nil {
		updated.Purpose = strings.TrimSpace(*input.Purpose)
	}
	if input.Notes != nil {
		updated.Notes = *input.Notes
	}
	if input.SourceKind != nil {
		updated.SourceKind = strings.TrimSpace(*input.SourceKind)
	}
	if input.SourcePath != nil {
		updated.SourcePath = strings.TrimSpace(*input.SourcePath)
	}
	var workflowBytes []byte
	if len(input.Workflow) > 0 && string(input.Workflow) != "null" {
		item, canonical, issues, err := s.prepareExperimentWorkflow(request.Context(), project.ID, experiment.ID, input.Workflow)
		if err != nil {
			writeError(writer, http.StatusInternalServerError, "workflow_failed", err.Error())
			return
		}
		if len(issues) > 0 {
			writeIssues(writer, http.StatusBadRequest, "invalid_workflow", "workflow snapshot rejected", issues)
			return
		}
		updated.WorkflowID = item.ID
		workflowBytes = canonical
	}
	updated.Revision = input.ExpectedRevision + 1
	updated.UpdatedAt = time.Now().UTC()
	saved, err := s.database.UpdateExperiment(request.Context(), updated, input.ExpectedRevision)
	if errors.Is(err, store.ErrRevisionConflict) {
		writeJSON(writer, http.StatusConflict, map[string]any{
			"error":      map[string]string{"code": "revision_conflict", "message": "experiment was updated by another page"},
			"experiment": s.experimentResponse(request, saved, true),
		})
		return
	}
	if err != nil {
		if strings.Contains(err.Error(), "UNIQUE") {
			writeError(writer, http.StatusConflict, "experiment_exists", "an experiment with this name already exists")
			return
		}
		writeError(writer, http.StatusInternalServerError, "store_failed", err.Error())
		return
	}
	if err := writeExperimentFiles(experimentDirectory(project, saved.ID), saved, workflowBytes); err != nil {
		writeError(writer, http.StatusInternalServerError, "files_write_failed", err.Error())
		return
	}
	writeJSON(writer, http.StatusOK, s.experimentResponse(request, saved, true))
}

func (s *Server) handleCopyExperiment(writer http.ResponseWriter, request *http.Request, project store.Project, experiment store.Experiment) {
	var input struct {
		Name string `json:"name"`
	}
	if request.Body != nil {
		if err := decodeJSON(request, &input); err != nil && !errors.Is(err, io.EOF) {
			writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
	}
	name := strings.TrimSpace(input.Name)
	if name == "" {
		name = experiment.Name + " copy"
	}
	id, err := workflow.NewID("exp-")
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "id_failed", err.Error())
		return
	}
	now := time.Now().UTC()
	copied := experiment
	copied.ID = id
	copied.Name = name
	copied.Revision = 1
	copied.CreatedAt = now
	copied.UpdatedAt = now
	var workflowBytes []byte
	if experiment.WorkflowID != "" {
		source, err := s.database.GetWorkflow(request.Context(), experiment.WorkflowID)
		if err != nil {
			writeError(writer, http.StatusInternalServerError, "workflow_missing", err.Error())
			return
		}
		itemID, err := workflow.NewID("wf-")
		if err != nil {
			writeError(writer, http.StatusInternalServerError, "id_failed", err.Error())
			return
		}
		item := store.Workflow{
			ID: itemID, ProjectID: project.ID, ExperimentID: id,
			Version: source.Version, Name: name, ExecutionProfile: source.ExecutionProfile,
			SnapshotJSON: source.SnapshotJSON, SnapshotHash: source.SnapshotHash,
			CreatedAt: now, UpdatedAt: now,
		}
		if err := s.database.InsertWorkflow(request.Context(), item); err != nil {
			writeError(writer, http.StatusInternalServerError, "store_failed", err.Error())
			return
		}
		copied.WorkflowID = itemID
		workflowBytes = []byte(source.SnapshotJSON)
	}
	directory := experimentDirectory(project, id)
	if err := writeExperimentFiles(directory, copied, workflowBytes); err != nil {
		writeError(writer, http.StatusInternalServerError, "write_failed", err.Error())
		return
	}
	if err := s.database.InsertExperiment(request.Context(), copied); err != nil {
		_ = os.RemoveAll(directory)
		writeError(writer, http.StatusInternalServerError, "store_failed", err.Error())
		return
	}
	writeJSON(writer, http.StatusCreated, s.experimentResponse(request, copied, true))
}

func (s *Server) handleSubmitExperimentRun(writer http.ResponseWriter, request *http.Request, experiment store.Experiment) {
	if experiment.WorkflowID == "" {
		writeError(writer, http.StatusBadRequest, "workflow_required", "save a workflow before queueing a run")
		return
	}
	var input queue.WorkflowSubmitRequest
	if request.Body != nil {
		if err := decodeJSON(request, &input); err != nil && !errors.Is(err, io.EOF) {
			writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
	}
	input.ExpectedProject = experiment.ProjectID
	input.ExpectedExperiment = experiment.ID
	run, err := s.manager.SubmitWorkflow(request.Context(), experiment.WorkflowID, input)
	if err != nil {
		writeError(writer, http.StatusBadRequest, "submission_rejected", err.Error())
		return
	}
	writeJSON(writer, http.StatusAccepted, toRunResponse(run))
}

func (s *Server) prepareExperimentWorkflow(ctx context.Context, projectID, experimentID string, raw []byte) (store.Workflow, []byte, []workflow.Issue, error) {
	snapshot, issues := workflow.Prepare(raw, s.workflows)
	if workflow.HasErrors(issues) {
		return store.Workflow{}, nil, issues, nil
	}
	id, err := workflow.NewID("wf-")
	if err != nil {
		return store.Workflow{}, nil, nil, err
	}
	snapshot.ID = id
	canonical, err := snapshot.CanonicalJSON()
	if err != nil {
		return store.Workflow{}, nil, []workflow.Issue{workflow.ErrorIssue("invalid_workflow", err.Error(), "")}, nil
	}
	issues = append(issues, s.semanticIssuesContext(ctx, projectID, canonical)...)
	if workflow.HasErrors(issues) {
		return store.Workflow{}, nil, issues, nil
	}
	now := time.Now().UTC()
	item := store.Workflow{
		ID: id, ProjectID: projectID, ExperimentID: experimentID,
		Version: snapshot.Version, Name: snapshot.Name,
		ExecutionProfile: snapshot.ExecutionProfile, SnapshotJSON: string(canonical),
		SnapshotHash: workflow.HashBytes(canonical), CreatedAt: now, UpdatedAt: now,
	}
	if err := s.database.InsertWorkflow(ctx, item); err != nil {
		return store.Workflow{}, nil, nil, err
	}
	return item, canonical, nil, nil
}

func experimentDirectory(project store.Project, experimentID string) string {
	return filepath.Join(project.ProjectRoot, "experiments", experimentID)
}

type experimentYAML struct {
	Version      int    `yaml:"version"`
	ExperimentID string `yaml:"experiment_id"`
	Name         string `yaml:"name"`
	Purpose      string `yaml:"purpose,omitempty"`
	Revision     int    `yaml:"revision"`
	WorkflowID   string `yaml:"workflow_id,omitempty"`
	SourceKind   string `yaml:"source_kind,omitempty"`
	SourcePath   string `yaml:"source_path,omitempty"`
	UpdatedAt    string `yaml:"updated_at"`
}

func writeExperimentFiles(directory string, experiment store.Experiment, workflowBytes []byte) error {
	if err := os.MkdirAll(directory, 0o755); err != nil {
		return err
	}
	descriptor := experimentYAML{
		Version: 1, ExperimentID: experiment.ID, Name: experiment.Name,
		Purpose: experiment.Purpose, Revision: experiment.Revision,
		WorkflowID: experiment.WorkflowID, SourceKind: experiment.SourceKind,
		SourcePath: experiment.SourcePath,
		UpdatedAt:  experiment.UpdatedAt.Format(time.RFC3339Nano),
	}
	data, err := yaml.Marshal(descriptor)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(directory, "experiment.yaml"), data, 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(directory, "notes.md"), []byte(experiment.Notes), 0o644); err != nil {
		return err
	}
	if workflowBytes != nil {
		if err := os.WriteFile(filepath.Join(directory, "workflow.json"), workflowBytes, 0o644); err != nil {
			return err
		}
	}
	return nil
}

// semanticIssuesContext 与 semanticIssues 相同, 但允许实验保存路径传入请求上下文与项目作用域.
func (s *Server) semanticIssuesContext(ctx context.Context, projectID string, canonical []byte) []workflow.Issue {
	if s.checker == nil {
		return []workflow.Issue{workflow.ErrorIssue(
			workflow.CodeCompilerUnavailable,
			"workflow 语义预检未配置, 拒绝创建或排队 workflow",
			"",
		)}
	}
	projectRoot := ""
	if projectID != "" {
		if project, projectErr := s.database.GetProject(ctx, projectID); projectErr == nil {
			projectRoot = project.ProjectRoot
		}
	}
	var (
		issues []workflow.Issue
		err    error
	)
	if scoped, ok := s.checker.(interface {
		ValidateForProject(context.Context, string, []byte) ([]workflow.Issue, error)
	}); ok && projectRoot != "" {
		issues, err = scoped.ValidateForProject(ctx, projectRoot, canonical)
	} else {
		issues, err = s.checker.Validate(ctx, canonical)
	}
	if err != nil {
		return []workflow.Issue{workflow.ErrorIssue(
			workflow.CodeCompilerUnavailable,
			"workflow 语义预检失败: "+err.Error(),
			"",
		)}
	}
	return issues
}

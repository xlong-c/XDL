package api

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/alerts"
	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/projects"
	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/system"
	"github.com/xlong-c/xdl-dashboard/internal/templates"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

type Server struct {
	cfg       config.Config
	database  *store.Store
	manager   *queue.Manager
	catalog   *templates.Store
	workflows *workflow.Catalog
	checker   workflow.SemanticChecker
	hub       *events.Hub
	projects  *projects.Service
	peers     peerRegistry
	started   time.Time
	frontend  http.Handler
	design    http.Handler
	ready     atomic.Bool
	tbImages  tbImageAccess
}

// maxSnapshotBody 限制 workflow 请求体大小, 与目录 limits 无关, 用于兜住畸形请求.
const maxSnapshotBody = 1 << 20

type runResponse struct {
	ID              string               `json:"id"`
	ParentRunID     string               `json:"parent_run_id,omitempty"`
	TemplateID      string               `json:"template_id"`
	Status          string               `json:"status"`
	SubmittedAt     string               `json:"submitted_at"`
	UpdatedAt       string               `json:"updated_at"`
	StartedAt       string               `json:"started_at,omitempty"`
	FinishedAt      string               `json:"finished_at,omitempty"`
	Devices         []int                `json:"devices"`
	Launcher        string               `json:"launcher"`
	ProcessID       int                  `json:"process_id,omitempty"`
	LastStep        int                  `json:"last_step"`
	LastEpoch       int                  `json:"last_epoch"`
	TotalTrainSteps int                  `json:"total_train_steps,omitempty"`
	CheckpointPath  string               `json:"checkpoint_path,omitempty"`
	OutputDir       string               `json:"output_dir"`
	ErrorMessage    string               `json:"error_message,omitempty"`
	FailureDigest   *store.FailureDigest `json:"failure_digest,omitempty"`
	Config          map[string]any       `json:"config,omitempty"`
	WorkflowID      string               `json:"workflow_id,omitempty"`
	WorkflowHash    string               `json:"workflow_snapshot_hash,omitempty"`
	CompilerVersion string               `json:"compiler_version,omitempty"`
	QueuePosition   int                  `json:"queue_position,omitempty"`
	EstimatedStart  string               `json:"estimated_start,omitempty"`
}

type workflowResponse struct {
	ID               string          `json:"id"`
	ProjectID        string          `json:"project_id,omitempty"`
	ExperimentID     string          `json:"experiment_id,omitempty"`
	Version          int             `json:"version"`
	Name             string          `json:"name"`
	ExecutionProfile string          `json:"execution_profile"`
	SnapshotHash     string          `json:"snapshot_hash"`
	CreatedAt        string          `json:"created_at"`
	UpdatedAt        string          `json:"updated_at"`
	Snapshot         json.RawMessage `json:"snapshot,omitempty"`
}

type validateWorkflowRequest struct {
	Snapshot json.RawMessage `json:"snapshot"`
}

type eventResponse struct {
	ID        int64          `json:"id"`
	RunID     string         `json:"run_id"`
	Type      string         `json:"type"`
	CreatedAt string         `json:"created_at"`
	Payload   map[string]any `json:"payload"`
	Reliable  bool           `json:"reliable"`
}

func NewServer(cfg config.Config, database *store.Store, manager *queue.Manager, catalog *templates.Store, workflows *workflow.Catalog, checker workflow.SemanticChecker, hub *events.Hub) (*Server, error) {
	peers, err := newPeerRegistry(cfg)
	if err != nil {
		return nil, err
	}
	projectRoot, err := filepath.Abs(cfg.ProjectRoot)
	if err != nil {
		return nil, fmt.Errorf("resolve project root: %w", err)
	}
	outputRoot, err := filepath.Abs(cfg.OutputRoot)
	if err != nil {
		return nil, fmt.Errorf("resolve output root: %w", err)
	}
	if _, err := database.EnsureDefaultProject(context.Background(), store.Project{
		ID: store.DefaultProjectID, Name: "Default", ProjectRoot: projectRoot, OutputRoot: outputRoot,
	}); err != nil {
		return nil, err
	}
	server := &Server{
		cfg: cfg, database: database, manager: manager, catalog: catalog,
		workflows: workflows, checker: checker, hub: hub, started: time.Now().UTC(),
		projects: projects.New(cfg, database),
		peers:    peers,
	}
	server.frontend = http.FileServer(http.Dir(cfg.FrontendDir))
	designRoot := filepath.Join(cfg.ProjectRoot, "dashboard", "design")
	server.design = http.FileServer(http.Dir(designRoot))
	return server, nil
}

func (s *Server) SetReady(value bool) {
	s.ready.Store(value)
}

func (s *Server) ServeHTTP(writer http.ResponseWriter, request *http.Request) {
	writer.Header().Set("X-Content-Type-Options", "nosniff")
	writer.Header().Set("X-Frame-Options", "SAMEORIGIN")
	writer.Header().Set("Referrer-Policy", "no-referrer")
	writer.Header().Set("Content-Security-Policy", "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; base-uri 'self'; frame-ancestors 'self'")
	if strings.HasPrefix(request.URL.Path, "/api/") {
		s.handleAPI(writer, request)
		return
	}
	if strings.HasPrefix(request.URL.Path, "/design") {
		s.handleDesign(writer, request)
		return
	}
	s.handleFrontend(writer, request)
}

func (s *Server) handleAPI(writer http.ResponseWriter, request *http.Request) {
	path := strings.TrimPrefix(request.URL.Path, "/api/")
	switch {
	case path == "health" && request.Method == http.MethodGet:
		s.handleHealth(writer)
	case path == "directories" && request.Method == http.MethodGet:
		s.handleDirectories(writer, request)
	case path == "directories" && request.Method == http.MethodPost:
		s.handleCreateDirectory(writer, request)
	case path == "projects" && request.Method == http.MethodGet:
		s.handleListProjects(writer, request)
	case path == "projects" && request.Method == http.MethodPost:
		s.handleCreateProject(writer, request)
	case path == "projects/open" && request.Method == http.MethodPost:
		s.handleOpenProject(writer, request)
	case strings.HasPrefix(path, "projects/"):
		s.handleProjectPath(writer, request, strings.TrimPrefix(path, "projects/"))
	case strings.HasPrefix(path, "experiments/"):
		s.handleExperimentPath(writer, request, strings.TrimPrefix(path, "experiments/"))
	case path == "templates" && request.Method == http.MethodGet:
		s.handleTemplates(writer)
	case strings.HasPrefix(path, "templates/"):
		s.handleTemplateEdit(writer, request, strings.TrimPrefix(path, "templates/"))
	case path == "runs" && request.Method == http.MethodGet:
		s.handleListRuns(writer, request)
	case path == "runs" && request.Method == http.MethodPost:
		s.handleSubmitRun(writer, request)
	case path == "runs/search" && request.Method == http.MethodGet:
		s.handleSearchRuns(writer, request)
	case path == "runs/history" && request.Method == http.MethodGet:
		s.handleRunHistory(writer, request)
	case path == "peers/runs" && request.Method == http.MethodGet:
		s.peers.handleList(writer, request)
	case strings.HasPrefix(path, "peers/runs/") && request.Method == http.MethodGet:
		s.peers.handleMetrics(writer, request, strings.TrimPrefix(path, "peers/runs/"))
	case (path == "alerts" || path == "alerts/stream") && request.Method == http.MethodGet:
		s.handleAlerts(writer, request, path == "alerts/stream")
	case path == "system" && request.Method == http.MethodGet:
		s.handleLatestSystem(writer, request)
	case path == "system/stream" && request.Method == http.MethodGet:
		s.handleSSE(writer, request, "")
	case path == "system/gpu-history" && request.Method == http.MethodGet:
		s.handleGPUHistory(writer, request)
	case path == "system/host-history" && request.Method == http.MethodGet:
		s.handleHostHistory(writer, request)
	case path == "tb/runs" && request.Method == http.MethodGet:
		s.handleTBRuns(writer, request)
	case path == "tb/snapshot" && request.Method == http.MethodGet:
		s.handleTBSnapshot(writer, request)
	case path == "tb/images" && request.Method == http.MethodGet:
		s.handleTBImages(writer, request)
	case strings.HasPrefix(path, "tb/image/") && request.Method == http.MethodGet:
		s.handleTBImage(writer, strings.TrimPrefix(path, "tb/image/"))
	case path == "workflows" && request.Method == http.MethodGet:
		s.handleListWorkflows(writer, request)
	case path == "workflows" && request.Method == http.MethodPost:
		s.handleCreateWorkflow(writer, request)
	case path == "workflows/catalog" && request.Method == http.MethodGet:
		s.handleWorkflowCatalog(writer)
	case path == "workflows/components" && request.Method == http.MethodGet:
		s.handleWorkflowComponents(writer, request)
	case path == "workflows/validate" && request.Method == http.MethodPost:
		s.handleValidateWorkflow(writer, request)
	case path == "workflows/import" && request.Method == http.MethodPost:
		s.handleImportWorkflow(writer, request)
	case path == "scripts/analyze" && request.Method == http.MethodPost:
		s.handleAnalyzeScript(writer, request)
	case (path == "scripts/inspect" || path == "scripts/run") && request.Method == http.MethodPost:
		s.handleScript(writer, request, path == "scripts/run")
	case strings.HasPrefix(path, "workflows/"):
		s.handleWorkflowPath(writer, request, strings.TrimPrefix(path, "workflows/"))
	case strings.HasPrefix(path, "runs/"):
		s.handleRunPath(writer, request, strings.TrimPrefix(path, "runs/"))
	default:
		writeError(writer, http.StatusNotFound, "not_found", "API endpoint not found")
	}
}

func (s *Server) handleHealth(writer http.ResponseWriter) {
	writeJSON(writer, http.StatusOK, map[string]any{
		"ready":       s.ready.Load(),
		"uptime_sec":  time.Since(s.started).Seconds(),
		"listen_addr": s.cfg.ListenAddr,
	})
}

func (s *Server) handleTemplates(writer http.ResponseWriter) {
	catalog, err := s.catalog.Current()
	response := map[string]any{"templates": templateList(catalog)}
	if err != nil {
		response["reload_error"] = err.Error()
	}
	writer.Header().Set("Cache-Control", "no-store")
	writeJSON(writer, http.StatusOK, response)
}

func (s *Server) handleListRuns(writer http.ResponseWriter, request *http.Request) {
	limit := 100
	if raw := request.URL.Query().Get("limit"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil {
			writeError(writer, http.StatusBadRequest, "invalid_limit", "limit must be an integer")
			return
		}
		limit = parsed
	}
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	runs, err := s.database.ListRunsByProject(request.Context(), scope.ProjectID, scope.ExperimentID, limit)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "list_failed", err.Error())
		return
	}
	var snapshot map[string]queue.QueueEntry
	if s.manager != nil {
		snapshot = s.manager.QueueSnapshot(request.Context(), runs)
	}
	response := make([]runResponse, 0, len(runs))
	for _, run := range runs {
		item := toRunResponse(run)
		if entry, ok := snapshot[run.ID]; ok {
			item.QueuePosition = entry.Position
			item.EstimatedStart = entry.EstimatedStart
		}
		response = append(response, item)
	}
	writeJSON(writer, http.StatusOK, map[string]any{"runs": response})
}

func (s *Server) handleSubmitRun(writer http.ResponseWriter, request *http.Request) {
	var input queue.SubmitRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	input.ProjectID = scope.ProjectID
	input.ExperimentID = scope.ExperimentID
	run, err := s.manager.Submit(request.Context(), input)
	if errors.Is(err, queue.ErrTemplateChanged) {
		writeError(writer, http.StatusConflict, "template_changed", err.Error())
		return
	}
	if err != nil {
		writeError(writer, http.StatusBadRequest, "submission_rejected", err.Error())
		return
	}
	writeJSON(writer, http.StatusAccepted, toRunResponse(run))
}

func (s *Server) handleRunPath(writer http.ResponseWriter, request *http.Request, path string) {
	parts := strings.Split(strings.Trim(path, "/"), "/")
	if len(parts) == 0 || parts[0] == "" {
		writeError(writer, http.StatusNotFound, "not_found", "run id is missing")
		return
	}
	runID := parts[0]
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	run, err := s.manager.Get(request.Context(), runID)
	if err != nil || !scope.includesRun(run) {
		writeError(writer, http.StatusNotFound, "run_not_found", "run not found in the selected project")
		return
	}
	if len(parts) == 1 && request.Method == http.MethodGet {
		if run.Status == store.StatusFailed {
			run.FailureDigest, err = s.database.RunFailureDigest(request.Context(), runID)
			if err != nil {
				writeError(writer, http.StatusInternalServerError, "failure_digest_failed", err.Error())
				return
			}
		}
		writeJSON(writer, http.StatusOK, toRunResponse(run))
		return
	}
	if len(parts) == 2 && parts[1] == "stream" && request.Method == http.MethodGet {
		s.handleSSE(writer, request, runID)
		return
	}
	if len(parts) == 2 && parts[1] == "logs" && request.Method == http.MethodGet {
		s.handleRunEvents(writer, request, runID, "log")
		return
	}
	if len(parts) == 3 && parts[1] == "logs" && request.Method == http.MethodGet {
		switch parts[2] {
		case "raw":
			s.handleRawRunLogs(writer, request, runID)
			return
		case "history":
			s.handleRunLogHistory(writer, request, runID)
			return
		}
	}
	if len(parts) == 2 && parts[1] == "metrics" && request.Method == http.MethodGet {
		s.handleRunMetrics(writer, request, runID)
		return
	}
	if len(parts) == 3 && parts[1] == "export" && parts[2] == "tfevents" && request.Method == http.MethodGet {
		s.handleRunExportTfevents(writer, request, runID)
		return
	}
	if len(parts) == 2 && parts[1] == "events" && request.Method == http.MethodGet {
		s.handleRunEvents(writer, request, runID, "")
		return
	}
	if len(parts) == 2 && parts[1] == "artifacts" && request.Method == http.MethodGet {
		s.handleArtifacts(writer, request, runID)
		return
	}
	if len(parts) >= 2 && parts[1] == "artifact" && request.Method == http.MethodDelete {
		_, relative, _ := strings.Cut(path, runID+"/artifact/")
		s.handleCheckpointDelete(writer, request, runID, relative)
		return
	}
	if len(parts) >= 3 && parts[1] == "artifact" && request.Method == http.MethodGet {
		s.handleArtifactFile(writer, request, runID, strings.Join(parts[2:], "/"))
		return
	}
	if len(parts) >= 3 && parts[1] == "report" && request.Method == http.MethodGet {
		s.handleReportFile(writer, request, runID, strings.Join(parts[2:], "/"))
		return
	}
	if len(parts) == 3 && parts[1] == "actions" && request.Method == http.MethodPost {
		if parts[2] == "rerun" {
			s.handleRerun(writer, request, run)
			return
		}
		s.handleAction(writer, request, runID, parts[2])
		return
	}
	writeError(writer, http.StatusNotFound, "not_found", "run endpoint not found")
}

func (s *Server) handleAction(writer http.ResponseWriter, request *http.Request, runID, action string) {
	if action == "resume-from-checkpoint" {
		var input queue.SubmitRequest
		if request.Body != nil {
			if err := decodeJSON(request, &input); err != nil && !errors.Is(err, io.EOF) {
				writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
				return
			}
		}
		input.ParentRunID = runID
		parent, err := s.manager.Get(request.Context(), runID)
		if err != nil {
			writeError(writer, http.StatusNotFound, "run_not_found", err.Error())
			return
		}
		scope, err := s.requestScope(request)
		if err != nil {
			writeScopeError(writer, err)
			return
		}
		if !scope.includesRun(parent) {
			writeError(writer, http.StatusNotFound, "run_not_found", "run not found in the selected project")
			return
		}
		if input.Launcher == "" {
			input.Launcher = parent.Launcher
		}
		if input.Devices == nil {
			input.Devices = parent.Devices
		}
		if parent.WorkflowID != "" {
			workflowItem, workflowErr := s.database.GetWorkflow(request.Context(), parent.WorkflowID)
			if workflowErr != nil || workflowItem.ProjectID != parent.ProjectID {
				writeError(writer, http.StatusBadRequest, "resume_rejected", "parent workflow is missing or belongs to another project")
				return
			}
			resumed, err := s.manager.SubmitWorkflow(
				request.Context(),
				parent.WorkflowID,
				queue.WorkflowSubmitRequest{
					Name:               input.Name,
					Launcher:           input.Launcher,
					Devices:            input.Devices,
					ParentRunID:        runID,
					ResumeCheckpoint:   input.ResumeCheckpoint,
					ExpectedProject:    parent.ProjectID,
					ExpectedExperiment: parent.ExperimentID,
				},
			)
			if err != nil {
				writeError(writer, http.StatusBadRequest, "resume_rejected", err.Error())
				return
			}
			writeJSON(writer, http.StatusAccepted, toRunResponse(resumed))
			return
		}
		input.TemplateID = parent.TemplateID
		input.ProjectID = parent.ProjectID
		input.ExperimentID = parent.ExperimentID
		if input.Parameters == nil {
			if submitted, ok := parent.ConfigJSON["submitted_parameters"].(map[string]any); ok {
				input.Parameters = submitted
			}
		}
		run, err := s.manager.Submit(request.Context(), input)
		if errors.Is(err, queue.ErrTemplateChanged) {
			writeError(writer, http.StatusConflict, "template_changed", err.Error())
			return
		}
		if err != nil {
			writeError(writer, http.StatusBadRequest, "resume_rejected", err.Error())
			return
		}
		writeJSON(writer, http.StatusAccepted, toRunResponse(run))
		return
	}
	if err := s.manager.Control(request.Context(), runID, action); err != nil {
		writeError(writer, http.StatusConflict, "action_rejected", err.Error())
		return
	}
	writeJSON(writer, http.StatusAccepted, map[string]any{"run_id": runID, "action": action})
}

func (s *Server) handleRunEvents(writer http.ResponseWriter, request *http.Request, runID, eventType string) {
	afterID := int64(0)
	if raw := request.Header.Get("Last-Event-ID"); raw != "" {
		afterID, _ = strconv.ParseInt(raw, 10, 64)
	}
	var events []store.Event
	var err error
	if eventType == "" && request.URL.Query().Get("tail") == "logs" {
		events, err = s.database.RecentRunLogs(request.Context(), runID, 250)
	} else {
		events, err = s.database.ListEvents(request.Context(), runID, afterID, 1000)
	}
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "events_failed", err.Error())
		return
	}
	if eventType != "" {
		filtered := make([]store.Event, 0, len(events))
		for _, event := range events {
			if event.Type == eventType {
				filtered = append(filtered, event)
			}
		}
		events = filtered
	}
	response := make([]eventResponse, 0, len(events))
	for _, event := range events {
		response = append(response, toEventResponse(event))
	}
	writeJSON(writer, http.StatusOK, map[string]any{"events": response})
}

func (s *Server) handleRunMetrics(writer http.ResponseWriter, request *http.Request, runID string) {
	if request.URL.Query().Has("view") {
		s.handleMetricSnapshot(writer, request, runID)
		return
	}
	limit := 10000
	if raw := request.URL.Query().Get("limit"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed <= 0 {
			writeError(writer, http.StatusBadRequest, "invalid_limit", "limit must be a positive integer")
			return
		}
		limit = parsed
	}
	metrics, err := s.database.ListMetrics(request.Context(), runID, limit)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "metrics_failed", err.Error())
		return
	}
	response := make([]map[string]any, 0, len(metrics))
	for _, sample := range metrics {
		response = append(response, map[string]any{
			"id":          sample.ID,
			"created_at":  sample.CreatedAt.Format(time.RFC3339Nano),
			"global_step": sample.GlobalStep,
			"epoch":       sample.Epoch,
			"metrics":     sample.Metrics,
		})
	}
	writeJSON(writer, http.StatusOK, map[string]any{"metrics": response})
}

func (s *Server) handleMetricSnapshot(writer http.ResponseWriter, request *http.Request, runID string) {
	query, ok := parseMetricSnapshotQuery(writer, request)
	if !ok {
		return
	}
	snapshot, err := s.database.MetricSnapshot(request.Context(), runID, query)
	if errors.Is(err, sql.ErrNoRows) {
		writeError(writer, http.StatusNotFound, "run_not_found", "run not found")
		return
	}
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "metrics_failed", err.Error())
		return
	}
	if snapshot.FromStep != nil && snapshot.ToStep != nil && *snapshot.FromStep > *snapshot.ToStep {
		writeError(writer, http.StatusBadRequest, "invalid_range", "the step bounds do not overlap the run")
		return
	}
	writeJSON(writer, http.StatusOK, snapshot)
}

func parseMetricSnapshotQuery(writer http.ResponseWriter, request *http.Request) (store.MetricQuery, bool) {
	params := request.URL.Query()
	view := params.Get("view")
	if view != "recent" && view != "overview" {
		writeError(writer, http.StatusBadRequest, "invalid_view", "view must be recent or overview")
		return store.MetricQuery{}, false
	}
	query := store.MetricQuery{Overview: view == "overview"}
	for _, bound := range []struct {
		name string
		step **int
	}{{"from_step", &query.FromStep}, {"to_step", &query.ToStep}} {
		if !params.Has(bound.name) {
			continue
		}
		value, err := strconv.ParseInt(params.Get(bound.name), 10, 53)
		if err != nil || value < 0 || !query.Overview {
			writeError(writer, http.StatusBadRequest, "invalid_range", "step bounds require overview and non-negative integers")
			return store.MetricQuery{}, false
		}
		step := int(value)
		*bound.step = &step
	}
	if query.FromStep != nil && query.ToStep != nil && *query.FromStep > *query.ToStep {
		writeError(writer, http.StatusBadRequest, "invalid_range", "from_step must not exceed to_step")
		return store.MetricQuery{}, false
	}
	if len(params["series"]) > store.OverviewSeriesLimit || (!query.Overview && len(params["series"]) > 0) {
		writeError(writer, http.StatusBadRequest, "invalid_series", "overview accepts up to eight series")
		return store.MetricQuery{}, false
	}
	for _, raw := range params["series"] {
		kind, name, ok := strings.Cut(raw, ":")
		if !ok || name == "" || (kind != store.TrainStep && kind != store.TrainEpoch && kind != store.ValidationEpoch && kind != store.LegacySample) {
			writeError(writer, http.StatusBadRequest, "invalid_series", "expected sample_kind:metric_name")
			return store.MetricQuery{}, false
		}
		query.Series = append(query.Series, store.MetricSeries{Kind: kind, Name: name})
	}
	return query, true
}

func (s *Server) handleSSE(writer http.ResponseWriter, request *http.Request, runID string) {
	flusher, ok := writer.(http.Flusher)
	if !ok {
		writeError(writer, http.StatusInternalServerError, "sse_unavailable", "streaming is unavailable")
		return
	}
	if runID != "" {
		s.handleSnapshotStream(writer, request, flusher, runID)
		return
	}
	writer.Header().Set("Content-Type", "text/event-stream")
	writer.Header().Set("Cache-Control", "no-cache")
	writer.Header().Set("Connection", "keep-alive")
	writer.WriteHeader(http.StatusOK)
	flusher.Flush()
	afterID := int64(0)
	if raw := request.Header.Get("Last-Event-ID"); raw != "" {
		afterID, _ = strconv.ParseInt(raw, 10, 64)
	}
	subscription := s.hub.Subscribe(afterID, s.cfg.EventBuffer)
	defer subscription.Close()
	history, err := s.database.ListSystemEvents(request.Context(), afterID, 1000)
	if err != nil {
		return
	}
	for _, event := range history {
		if err := writeSSE(writer, flusher, event); err != nil {
			return
		}
		if event.ID > afterID {
			afterID = event.ID
		}
	}
	for {
		select {
		case <-request.Context().Done():
			return
		case event, ok := <-subscription.C:
			if !ok {
				return
			}
			if event.ID <= afterID {
				continue
			}
			if event.RunID != "" {
				continue
			}
			if err := writeSSE(writer, flusher, store.Event{
				ID: event.ID, RunID: event.RunID, Type: event.Type,
				CreatedAt: event.CreatedAt, Payload: event.Payload, Reliable: event.Reliable,
			}); err != nil {
				return
			}
			afterID = event.ID
		}
	}
}

func writeSSE(writer http.ResponseWriter, flusher http.Flusher, event store.Event) error {
	data, err := json.Marshal(eventResponse{
		ID: event.ID, RunID: event.RunID, Type: event.Type,
		CreatedAt: event.CreatedAt.Format(time.RFC3339Nano),
		Payload:   event.Payload, Reliable: event.Reliable,
	})
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(writer, "id: %d\nevent: %s\ndata: %s\n\n", event.ID, event.Type, data); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func (s *Server) handleDesign(writer http.ResponseWriter, request *http.Request) {
	root := filepath.Join(s.cfg.ProjectRoot, "dashboard", "design")
	relative := strings.TrimPrefix(request.URL.Path, "/design")
	asset := "index.html"
	switch relative {
	case "", "/", "/index.html":
	case "/design.js":
		asset = "design.js"
	case "/workflow.js":
		asset = "workflow.js"
	case "/workflow.css":
		asset = "workflow.css"
	case "/concepts.html":
		asset = "concepts.html"
	case "/concepts.js":
		asset = "concepts.js"
	case "/concepts.css":
		asset = "concepts.css"
	default:
		writeError(writer, http.StatusNotFound, "design_missing", "design preview asset not found")
		return
	}
	indexPath := filepath.Join(root, asset)
	if _, err := os.Stat(indexPath); err != nil {
		writeError(writer, http.StatusNotFound, "design_missing", "design preview index.html not found")
		return
	}
	file, err := os.Open(indexPath)
	if err != nil {
		writeError(writer, http.StatusNotFound, "design_missing", "design preview index.html not found")
		return
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		writeError(writer, http.StatusNotFound, "design_missing", "design preview index.html not found")
		return
	}
	http.ServeContent(writer, request, asset, info.ModTime(), file)
}

func (s *Server) handleFrontend(writer http.ResponseWriter, request *http.Request) {
	cleanPath := filepath.Clean("/" + request.URL.Path)
	if strings.Contains(cleanPath, "/../") || cleanPath == "/.." {
		writeError(writer, http.StatusBadRequest, "invalid_path", "invalid frontend path")
		return
	}
	if _, err := os.Stat(filepath.Join(s.cfg.FrontendDir, "index.html")); err != nil {
		writeError(writer, http.StatusNotFound, "frontend_missing", "frontend/dist/index.html is not built")
		return
	}
	if request.URL.Path == "/" {
		s.frontend.ServeHTTP(writer, request)
		return
	}
	candidate := filepath.Join(s.cfg.FrontendDir, filepath.Clean(request.URL.Path))
	if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
		s.frontend.ServeHTTP(writer, request)
		return
	}
	request.URL.Path = "/"
	s.frontend.ServeHTTP(writer, request)
}

// systemSampleRetention 是 system_samples 的保留时长, 供 GPU 中长期历史查询.
const systemSampleRetention = 7 * 24 * time.Hour

func (s *Server) StartSystemStream(ctx context.Context, collector *system.Collector, processIDs func() []int) {
	go func() {
		ticks := 0
		monitor := alerts.NewMonitor(s.cfg.Alerts)
		for sample := range collector.Start(ctx, processIDs) {
			id, err := s.database.RecordEvent(ctx, store.Event{RunID: "", Type: "system", CreatedAt: sample.CreatedAt, Payload: sample.Payload, Reliable: false})
			if err != nil {
				continue
			}
			s.hub.Publish(events.Event{ID: id, RunID: "", Type: "system", CreatedAt: sample.CreatedAt, Payload: sample.Payload, Reliable: false})
			_ = s.database.RecordSystemSample(ctx, sample.CreatedAt, sample.Payload)
			_ = monitor.Observe(ctx, s.database, s.hub, sample.CreatedAt, sample.Payload)
			// 每 256 个样本 (默认约 8.5 分钟) 清理一次过期遥测, 避免表无限增长.
			if ticks++; ticks%256 == 0 {
				_, _ = s.database.PruneSystemSamples(ctx, sample.CreatedAt.Add(-systemSampleRetention))
			}
		}
	}()
}

func toRunResponse(run store.Run) runResponse {
	// nil 切片会被编码成 null, 前端按数组处理会崩; 这里统一成空数组.
	devices := run.Devices
	if devices == nil {
		devices = []int{}
	}
	return runResponse{
		ID: run.ID, ParentRunID: run.ParentRunID, TemplateID: run.TemplateID, Status: run.Status,
		SubmittedAt: run.SubmittedAt.Format(time.RFC3339Nano), UpdatedAt: run.UpdatedAt.Format(time.RFC3339Nano),
		StartedAt: formatTime(run.StartedAt), FinishedAt: formatTime(run.FinishedAt), Devices: devices,
		Launcher: run.Launcher, ProcessID: run.ProcessID, LastStep: run.LastStep, LastEpoch: run.LastEpoch, TotalTrainSteps: run.TotalTrainSteps,
		CheckpointPath: run.CheckpointPath, OutputDir: run.OutputDir, ErrorMessage: run.ErrorMessage,
		FailureDigest: run.FailureDigest,
		Config:        run.ConfigJSON, WorkflowID: run.WorkflowID,
		WorkflowHash: run.WorkflowSnapshotHash, CompilerVersion: run.CompilerVersion,
	}
}

func toEventResponse(event store.Event) eventResponse {
	return eventResponse{ID: event.ID, RunID: event.RunID, Type: event.Type, CreatedAt: event.CreatedAt.Format(time.RFC3339Nano), Payload: event.Payload, Reliable: event.Reliable}
}

func formatTime(value *time.Time) string {
	if value == nil {
		return ""
	}
	return value.Format(time.RFC3339Nano)
}

func decodeJSON(request *http.Request, target any) error {
	decoder := json.NewDecoder(io.LimitReader(request.Body, 2<<20))
	decoder.DisallowUnknownFields()
	return decoder.Decode(target)
}

func writeJSON(writer http.ResponseWriter, status int, value any) {
	writer.Header().Set("Content-Type", "application/json")
	writer.WriteHeader(status)
	_ = json.NewEncoder(writer).Encode(value)
}

func writeError(writer http.ResponseWriter, status int, code, message string) {
	writeJSON(writer, status, map[string]any{"error": map[string]string{"code": code, "message": message}})
}

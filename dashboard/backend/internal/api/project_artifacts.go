package api

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type runSummary struct {
	Version              int    `json:"version"`
	RunID                string `json:"run_id"`
	Status               string `json:"status"`
	GlobalStep           int    `json:"global_step"`
	Epoch                int    `json:"epoch"`
	CheckpointPath       string `json:"checkpoint_path"`
	WorkflowSnapshotHash string `json:"workflow_snapshot_hash"`
	ProjectID            string `json:"project_id"`
	ExperimentID         string `json:"experiment_id"`
	Error                string `json:"error"`
	FinishedAt           string `json:"finished_at"`
}

type rescanResponse struct {
	ProjectID        string   `json:"project_id"`
	Indexed          int      `json:"indexed"`
	Skipped          int      `json:"skipped"`
	MissingArtifacts []string `json:"missing_artifacts"`
	Runs             []string `json:"runs"`
}

func (s *Server) handleRescanProject(writer http.ResponseWriter, request *http.Request, project store.Project) {
	response := rescanResponse{ProjectID: project.ID, MissingArtifacts: []string{}, Runs: []string{}}
	root := project.OutputRoot
	info, err := os.Stat(root)
	if err != nil || !info.IsDir() {
		writeError(writer, http.StatusBadRequest, "output_unavailable", "产物根不可读: "+root)
		return
	}
	seen := make(map[string]bool)
	err = filepath.WalkDir(root, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if entry.IsDir() || (entry.Name() != "xdl_summary.json" && entry.Name() != "summary.json") {
			return nil
		}
		// 同一运行目录同时有新旧摘要时只采用新的 xdl_summary.json.
		if entry.Name() == "summary.json" {
			if _, statErr := os.Stat(filepath.Join(filepath.Dir(path), "xdl_summary.json")); statErr == nil {
				return nil
			}
		}
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			return nil
		}
		var summary runSummary
		if json.Unmarshal(raw, &summary) != nil {
			return nil
		}
		runDir := filepath.Dir(path)
		runID := summary.RunID
		if runID == "" {
			runID = filepath.Base(runDir)
		}
		if seen[runID] {
			response.Skipped++
			return nil
		}
		seen[runID] = true
		if _, err := s.database.GetRun(request.Context(), runID); err == nil {
			response.Skipped++
			return nil
		}
		experimentID := summary.ExperimentID
		if experimentID == "" {
			relative, relErr := filepath.Rel(root, runDir)
			if relErr == nil {
				parts := strings.Split(filepath.ToSlash(relative), "/")
				if len(parts) >= 2 {
					experimentID = parts[0]
				}
			}
		}
		if summary.ProjectID != "" && summary.ProjectID != project.ID {
			return nil
		}
		status := summary.Status
		if status == "" {
			status = store.StatusSucceeded
		}
		submitted := time.Now().UTC()
		if fileInfo, statErr := entry.Info(); statErr == nil {
			submitted = fileInfo.ModTime().UTC()
		}
		var finished *time.Time
		if summary.FinishedAt != "" {
			if parsed, parseErr := time.Parse(time.RFC3339, summary.FinishedAt); parseErr == nil {
				finished = &parsed
			}
		}
		checkpoint := summary.CheckpointPath
		if checkpoint != "" && !filepath.IsAbs(checkpoint) {
			checkpoint = filepath.Join(runDir, checkpoint)
		}
		if checkpoint != "" {
			if _, statErr := os.Stat(checkpoint); statErr != nil {
				response.MissingArtifacts = append(response.MissingArtifacts, checkpoint)
			}
		}
		configJSON := map[string]any{
			"project_id": project.ID, "experiment_id": experimentID,
			"name": runID, "recovered": true,
		}
		run := store.Run{
			ID: runID, ProjectID: project.ID, ExperimentID: experimentID,
			Status: status, SubmittedAt: submitted, UpdatedAt: submitted, FinishedAt: finished,
			ConfigJSON:   configJSON,
			ConfigPath:   filepath.Join(runDir, "config.yaml"),
			ManifestPath: filepath.Join(runDir, "manifest.json"),
			ControlPath:  filepath.Join(runDir, "control.json"),
			OutputDir:    runDir, CheckpointPath: checkpoint,
			Launcher: "none", Devices: []int{},
			LastStep: summary.GlobalStep, LastEpoch: summary.Epoch,
			WorkflowSnapshotHash: summary.WorkflowSnapshotHash,
			ErrorMessage:         summary.Error,
		}
		if stat, statErr := os.Stat(run.ConfigPath); statErr != nil || stat.IsDir() {
			run.ConfigPath = ""
		}
		if stat, statErr := os.Stat(run.ManifestPath); statErr != nil || stat.IsDir() {
			run.ManifestPath = ""
		}
		if stat, statErr := os.Stat(run.ControlPath); statErr != nil || stat.IsDir() {
			run.ControlPath = ""
		}
		if err := s.database.InsertRun(request.Context(), run); err != nil {
			return nil
		}
		response.Indexed++
		response.Runs = append(response.Runs, runID)
		return nil
	})
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "rescan_failed", err.Error())
		return
	}
	writeJSON(writer, http.StatusOK, response)
}

type runSearchRow struct {
	Run          runResponse `json:"run"`
	ProjectID    string      `json:"project_id"`
	ProjectName  string      `json:"project_name"`
	ExperimentID string      `json:"experiment_id"`
}

func (s *Server) handleProjectRuns(writer http.ResponseWriter, request *http.Request, project store.Project) {
	query := request.URL.Query()
	query.Set("project_id", project.ID)
	request.URL.RawQuery = query.Encode()
	s.handleSearchRuns(writer, request)
}

// handleSearchRuns 默认只读当前项目; project_ids 显式列出时才跨项目检索.
func (s *Server) handleSearchRuns(writer http.ResponseWriter, request *http.Request) {
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	projectIDs := []string{scope.ProjectID}
	if raw := request.URL.Query().Get("project_ids"); raw != "" {
		projectIDs = projectIDs[:0]
		for _, item := range strings.Split(raw, ",") {
			if trimmed := strings.TrimSpace(item); trimmed != "" {
				projectIDs = append(projectIDs, trimmed)
			}
		}
	}
	queryText := strings.ToLower(strings.TrimSpace(request.URL.Query().Get("q")))
	limit := 100
	if raw := request.URL.Query().Get("limit"); raw != "" {
		if parsed, parseErr := strconv.Atoi(raw); parseErr == nil && parsed > 0 {
			limit = parsed
		}
	}
	rows := make([]runSearchRow, 0)
	for _, projectID := range projectIDs {
		project, projectErr := s.database.GetProject(request.Context(), projectID)
		if projectErr != nil {
			continue
		}
		runs, listErr := s.database.ListRunsByProject(request.Context(), projectID, "", limit)
		if listErr != nil {
			continue
		}
		for _, run := range runs {
			if queryText != "" && !runMatches(run, queryText) {
				continue
			}
			rows = append(rows, runSearchRow{
				Run: toRunResponse(run), ProjectID: project.ID, ProjectName: project.Name,
				ExperimentID: run.ExperimentID,
			})
		}
	}
	sort.Slice(rows, func(i, j int) bool {
		return rows[i].Run.SubmittedAt > rows[j].Run.SubmittedAt
	})
	if len(rows) > limit {
		rows = rows[:limit]
	}
	writeJSON(writer, http.StatusOK, map[string]any{"runs": rows, "project_ids": projectIDs})
}

func runMatches(run store.Run, query string) bool {
	values := []string{run.ID, run.CheckpointPath, run.OutputDir, run.TemplateID}
	if name, ok := run.ConfigJSON["name"].(string); ok {
		values = append(values, name)
	}
	if name, ok := run.ConfigJSON["workflow_name"].(string); ok {
		values = append(values, name)
	}
	for _, value := range values {
		if strings.Contains(strings.ToLower(value), query) {
			return true
		}
	}
	return false
}

// handleRerun 从历史运行的冻结快照重新排队, 不复制产物也不覆盖旧 run.
func (s *Server) handleRerun(writer http.ResponseWriter, request *http.Request, run store.Run) {
	var input struct {
		ExperimentID string `json:"experiment_id"`
		Name         string `json:"name"`
	}
	if request.Body != nil {
		_ = decodeJSON(request, &input)
	}
	if run.WorkflowID == "" {
		writeError(writer, http.StatusBadRequest, "workflow_required", "该运行没有冻结的 workflow 快照, 不能复跑")
		return
	}
	experimentID := input.ExperimentID
	if experimentID == "" {
		experimentID = run.ExperimentID
	}
	if experimentID != "" {
		experiment, err := s.database.GetExperiment(request.Context(), experimentID)
		if err != nil || experiment.ProjectID != run.ProjectID {
			writeError(writer, http.StatusBadRequest, "experiment_mismatch", "复跑目标实验不在同一项目")
			return
		}
	}
	name := strings.TrimSpace(input.Name)
	if name == "" {
		name = "rerun " + run.ID[:min(8, len(run.ID))]
	}
	rerun, err := s.manager.SubmitWorkflow(request.Context(), run.WorkflowID, queue.WorkflowSubmitRequest{
		Name: name, ExpectedProject: run.ProjectID, ExpectedExperiment: experimentID, RerunSourceID: run.ID,
	})
	if err != nil {
		writeError(writer, http.StatusBadRequest, "rerun_rejected", err.Error())
		return
	}
	writeJSON(writer, http.StatusAccepted, toRunResponse(rerun))
}

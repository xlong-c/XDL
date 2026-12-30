package api

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
	"gopkg.in/yaml.v3"
)

type importWorkflowRequest struct {
	SourceFormat     string          `json:"source_format"`
	Snapshot         json.RawMessage `json:"snapshot"`
	YAML             json.RawMessage `json:"yaml"`
	ExpectedRevision int             `json:"expected_revision"`
	Apply            bool            `json:"apply"`
}

type exportWorkflowRequest struct {
	Mode   string `json:"mode"`
	DryRun bool   `json:"dry_run"`
}

type analyzeScriptRequest struct {
	Path     string           `json:"path"`
	Source   string           `json:"source"`
	Bindings []map[string]any `json:"bindings"`
}

func (s *Server) workerCall(ctx context.Context, request map[string]any) (json.RawMessage, error) {
	caller, ok := s.checker.(workflow.WorkerCaller)
	if !ok {
		return nil, errors.New("Python worker bridge is unavailable; configure a compiler checker")
	}
	return caller.Call(ctx, request)
}

func (s *Server) handleImportWorkflow(writer http.ResponseWriter, request *http.Request) {
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	var input importWorkflowRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	format := strings.ToLower(strings.TrimSpace(input.SourceFormat))
	projectRoot := ""
	if project, projectErr := s.database.GetProject(request.Context(), scope.ProjectID); projectErr == nil {
		projectRoot = project.ProjectRoot
	}
	workerRequest := map[string]any{
		"action":        "import",
		"source_format": format,
		"options": map[string]any{
			"catalog_path": s.cfg.WorkflowCatalog,
			"data_root":    s.cfg.DataRoot,
			"project_root": projectRoot,
		},
	}
	switch format {
	case "json":
		if len(input.Snapshot) == 0 {
			writeError(writer, http.StatusBadRequest, "snapshot_required", "JSON 导入需要 snapshot")
			return
		}
		workerRequest["snapshot"] = json.RawMessage(input.Snapshot)
	case "yaml":
		if len(input.YAML) == 0 {
			writeError(writer, http.StatusBadRequest, "yaml_required", "YAML 导入需要 yaml 文本或对象")
			return
		}
		var text string
		if err := json.Unmarshal(input.YAML, &text); err == nil {
			workerRequest["yaml"] = text
		} else {
			var object map[string]any
			if err := json.Unmarshal(input.YAML, &object); err != nil {
				writeError(writer, http.StatusBadRequest, "invalid_yaml", "yaml 必须是字符串或对象")
				return
			}
			workerRequest["yaml"] = object
		}
	default:
		writeError(writer, http.StatusBadRequest, "invalid_source", "source_format 必须是 json 或 yaml")
		return
	}
	raw, err := s.workerCall(request.Context(), workerRequest)
	if err != nil {
		writeError(writer, http.StatusServiceUnavailable, "worker_unavailable", err.Error())
		return
	}
	var result struct {
		OK          bool             `json:"ok"`
		Snapshot    json.RawMessage  `json:"snapshot"`
		Issues      []workflow.Issue `json:"issues"`
		Differences json.RawMessage  `json:"differences"`
	}
	if err := json.Unmarshal(raw, &result); err != nil {
		writeError(writer, http.StatusBadGateway, "worker_invalid", err.Error())
		return
	}
	if !input.Apply || !result.OK || len(result.Snapshot) == 0 {
		writer.Header().Set("Content-Type", "application/json")
		writer.WriteHeader(http.StatusOK)
		_, _ = writer.Write(raw)
		return
	}
	if scope.ExperimentID == "" {
		writeError(writer, http.StatusBadRequest, "experiment_required", "应用导入结果需要 experiment_id")
		return
	}
	saved, err := s.applyImportedWorkflow(request.Context(), scope, input, result.Snapshot)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	payload := map[string]any{
		"ok":          true,
		"applied":     true,
		"experiment":  s.experimentResponse(request, saved, true),
		"differences": result.Differences,
	}
	writeJSON(writer, http.StatusOK, payload)
}

func (s *Server) applyImportedWorkflow(ctx context.Context, scope requestScope, input importWorkflowRequest, snapshot json.RawMessage) (store.Experiment, error) {
	experiment, err := s.database.GetExperiment(ctx, scope.ExperimentID)
	if err != nil {
		return store.Experiment{}, err
	}
	if input.ExpectedRevision <= 0 {
		return store.Experiment{}, &projectError{code: "revision_required", message: "应用导入结果需要 expected_revision", status: 400}
	}
	item, _, issues, err := s.prepareExperimentWorkflow(ctx, experiment.ProjectID, experiment.ID, snapshot)
	if err != nil {
		return store.Experiment{}, err
	}
	if len(issues) > 0 {
		return store.Experiment{}, &projectError{code: "invalid_workflow", message: workflow.ErrorMessages(issues), status: 400}
	}
	updated := experiment
	updated.WorkflowID = item.ID
	updated.Revision = input.ExpectedRevision + 1
	updated.UpdatedAt = time.Now().UTC()
	saved, err := s.database.UpdateExperiment(ctx, updated, input.ExpectedRevision)
	if err != nil {
		return store.Experiment{}, err
	}
	project, err := s.database.GetProject(ctx, experiment.ProjectID)
	if err != nil {
		return store.Experiment{}, err
	}
	if err := writeExperimentFiles(experimentDirectory(project, saved.ID), saved, []byte(item.SnapshotJSON)); err != nil {
		return store.Experiment{}, err
	}
	return saved, nil
}

// projectError 复用 writeProjectError 的错误通道, 避免导入路径复制状态码逻辑.
type projectError struct {
	code, message string
	status        int
}

func (e *projectError) Error() string { return e.message }

func (s *Server) handleExportExperiment(writer http.ResponseWriter, request *http.Request, project store.Project, experiment store.Experiment) {
	var input exportWorkflowRequest
	if err := decodeJSON(request, &input); err != nil && !errors.Is(err, io.EOF) {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	if experiment.WorkflowID == "" {
		writeError(writer, http.StatusBadRequest, "workflow_required", "实验还没有保存工作流")
		return
	}
	item, err := s.database.GetWorkflow(request.Context(), experiment.WorkflowID)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "workflow_missing", err.Error())
		return
	}
	mode := strings.TrimSpace(input.Mode)
	if mode == "" {
		mode = "standard"
	}
	if mode == "yaml" {
		s.handleYAMLExport(writer, request, item)
		return
	}
	outputDir := filepath.Join(project.ProjectRoot, "experiments", experiment.ID, "exports", fmt.Sprintf("%d", experiment.Revision))
	raw, err := s.workerCall(request.Context(), map[string]any{
		"action":   "export",
		"snapshot": json.RawMessage(item.SnapshotJSON),
		"export_options": map[string]any{
			"output_dir":   outputDir,
			"mode":         mode,
			"dry_run":      input.DryRun,
			"project_root": project.ProjectRoot,
			"data_root":    s.cfg.DataRoot,
			"catalog_path": s.cfg.WorkflowCatalog,
		},
	})
	if err != nil {
		writeError(writer, http.StatusServiceUnavailable, "worker_unavailable", err.Error())
		return
	}
	writer.Header().Set("Content-Type", "application/json")
	writer.WriteHeader(http.StatusOK)
	_, _ = writer.Write(raw)
}

func (s *Server) handleYAMLExport(writer http.ResponseWriter, request *http.Request, item store.Workflow) {
	if item.ExecutionProfile != "schema-v1" {
		writeJSON(writer, http.StatusOK, map[string]any{
			"ok":        false,
			"available": false,
			"issues": []map[string]any{{
				"code": "yaml_not_expressible", "level": "error",
				"message": "训练步图无法用标准 YAML 表达; 请保留 workflow.json 或导出 Python 包",
			}},
		})
		return
	}
	projectRoot := s.cfg.ProjectRoot
	if project, projectErr := s.database.GetProject(request.Context(), item.ProjectID); projectErr == nil && project.ProjectRoot != "" {
		projectRoot = project.ProjectRoot
	}
	raw, err := s.workerCall(request.Context(), map[string]any{
		"action":   "compile",
		"snapshot": json.RawMessage(item.SnapshotJSON),
		"options": map[string]any{
			"catalog_path": s.cfg.WorkflowCatalog,
			"data_root":    s.cfg.DataRoot,
			"project_root": projectRoot,
		},
	})
	if err != nil {
		writeError(writer, http.StatusServiceUnavailable, "worker_unavailable", err.Error())
		return
	}
	var compiled struct {
		OK     bool             `json:"ok"`
		Config json.RawMessage  `json:"config"`
		Issues []workflow.Issue `json:"issues"`
	}
	if err := json.Unmarshal(raw, &compiled); err != nil {
		writeError(writer, http.StatusBadGateway, "worker_invalid", err.Error())
		return
	}
	var yamlText string
	if len(compiled.Config) > 0 && string(compiled.Config) != "null" {
		var config map[string]any
		if json.Unmarshal(compiled.Config, &config) == nil {
			if data, err := yaml.Marshal(config); err == nil {
				yamlText = string(data)
			}
		}
	}
	writeJSON(writer, http.StatusOK, map[string]any{
		"ok": compiled.OK, "available": compiled.OK, "config": compiled.Config,
		"yaml": yamlText, "issues": compiled.Issues,
	})
}

func (s *Server) handleAnalyzeScript(writer http.ResponseWriter, request *http.Request) {
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	var input analyzeScriptRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	project, err := s.database.GetProject(request.Context(), scope.ProjectID)
	if err != nil {
		writeError(writer, http.StatusNotFound, "project_not_found", "project not found")
		return
	}
	requestedPath := strings.TrimSpace(input.Path)
	if requestedPath == "" {
		writeError(writer, http.StatusBadRequest, "path_required", "需要脚本路径")
		return
	}
	absolute, pathErr := resolveProjectPath(project.ProjectRoot, requestedPath, input.Source != "")
	if pathErr != nil {
		writeProjectError(writer, pathErr)
		return
	}
	workerRequest := map[string]any{
		"action": "analyze_script",
		"path":   absolute,
		"options": map[string]any{
			"catalog_path": s.cfg.WorkflowCatalog,
			"project_root": project.ProjectRoot,
		},
	}
	if input.Source != "" {
		workerRequest["source"] = input.Source
	}
	if len(input.Bindings) > 0 {
		workerRequest["bindings"] = input.Bindings
	}
	raw, err := s.workerCall(request.Context(), workerRequest)
	if err != nil {
		writeError(writer, http.StatusServiceUnavailable, "worker_unavailable", err.Error())
		return
	}
	writer.Header().Set("Content-Type", "application/json")
	writer.WriteHeader(http.StatusOK)
	_, _ = writer.Write(raw)
}

type applyChangesRequest struct {
	ExpectedRevision int      `json:"expected_revision"`
	SourcePath       string   `json:"source_path"`
	SourceSHA256     string   `json:"source_sha256"`
	Changes          []change `json:"changes"`
}

type change struct {
	NodeID   string `json:"node_id"`
	Field    string `json:"field"`
	Before   any    `json:"before"`
	After    any    `json:"after"`
	NodeType string `json:"node_type,omitempty"`
}

// handleApplyChanges 把生成副本的字段差异应用到实验图, 不修改源文件.
// 源文件 SHA-256 或目标字段的 before 值不一致时返回 409, 保证外部修改不会被覆盖.
func (s *Server) handleApplyChanges(writer http.ResponseWriter, request *http.Request, project store.Project, experiment store.Experiment) {
	var input applyChangesRequest
	if err := decodeJSON(request, &input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	if input.ExpectedRevision <= 0 || len(input.Changes) == 0 {
		writeError(writer, http.StatusBadRequest, "changes_required", "expected_revision 与 changes 必填")
		return
	}
	if experiment.WorkflowID == "" {
		writeError(writer, http.StatusBadRequest, "workflow_required", "实验还没有保存工作流")
		return
	}
	if input.SourcePath != "" {
		source, pathErr := resolveProjectPath(project.ProjectRoot, input.SourcePath, false)
		if pathErr != nil {
			writeProjectError(writer, pathErr)
			return
		}
		data, err := os.ReadFile(source)
		if err != nil {
			writeError(writer, http.StatusNotFound, "source_missing", "源文件不存在")
			return
		}
		sum := sha256.Sum256(data)
		if input.SourceSHA256 != "" && hex.EncodeToString(sum[:]) != input.SourceSHA256 {
			writeError(writer, http.StatusConflict, "source_changed", "源文件已被外部修改; 请重新分析")
			return
		}
	}
	item, err := s.database.GetWorkflow(request.Context(), experiment.WorkflowID)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "workflow_missing", err.Error())
		return
	}
	var snapshot map[string]any
	decoder := json.NewDecoder(strings.NewReader(item.SnapshotJSON))
	decoder.UseNumber()
	if err := decoder.Decode(&snapshot); err != nil {
		writeError(writer, http.StatusInternalServerError, "snapshot_invalid", err.Error())
		return
	}
	nodes, _ := snapshot["nodes"].([]any)
	index := make(map[string]map[string]any)
	for _, candidate := range nodes {
		node, ok := candidate.(map[string]any)
		if !ok {
			continue
		}
		if id, _ := node["id"].(string); id != "" {
			index[id] = node
		}
	}
	conflicts := make([]map[string]any, 0)
	for position, change := range input.Changes {
		node, ok := index[change.NodeID]
		if !ok {
			conflicts = append(conflicts, map[string]any{"index": position, "code": "node_not_found", "node_id": change.NodeID})
			continue
		}
		fields, _ := node["fields"].(map[string]any)
		if fields == nil {
			fields = map[string]any{}
			node["fields"] = fields
		}
		field, _ := fields[change.Field].(map[string]any)
		current := any(nil)
		if field != nil {
			current = field["value"]
		}
		if !sameJSON(current, change.Before) {
			conflicts = append(conflicts, map[string]any{
				"index": position, "code": "field_changed", "node_id": change.NodeID,
				"field": change.Field, "expected": change.Before, "current": current,
			})
			continue
		}
		fields[change.Field] = map[string]any{"source": "literal", "value": change.After}
	}
	if len(conflicts) > 0 {
		writeJSON(writer, http.StatusConflict, map[string]any{
			"error":     map[string]string{"code": "diff_conflict", "message": "部分字段已被修改, 未应用任何变更"},
			"conflicts": conflicts,
		})
		return
	}
	raw, err := json.Marshal(snapshot)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "snapshot_encode_failed", err.Error())
		return
	}
	saved, err := s.applyImportedWorkflow(request.Context(), requestScope{
		ProjectID: experiment.ProjectID, ExperimentID: experiment.ID,
	}, importWorkflowRequest{ExpectedRevision: input.ExpectedRevision}, raw)
	if err != nil {
		writeProjectError(writer, err)
		return
	}
	writeJSON(writer, http.StatusOK, map[string]any{
		"ok": true, "applied": input.Changes, "experiment": s.experimentResponse(request, saved, true),
	})
}

func sameJSON(first, second any) bool {
	left, leftErr := json.Marshal(first)
	right, rightErr := json.Marshal(second)
	return leftErr == nil && rightErr == nil && string(left) == string(right)
}

// resolveProjectPath 先解析真实路径, 再验证结果仍位于项目根内.
// 只做 filepath.Clean/Rel 的词法检查不足以阻止项目内符号链接指向外部文件.
func resolveProjectPath(projectRoot, requested string, allowMissing bool) (string, error) {
	root, err := filepath.EvalSymlinks(projectRoot)
	if err != nil {
		return "", &projectError{code: "project_root_unavailable", message: "项目目录不可用: " + err.Error(), status: http.StatusInternalServerError}
	}
	requested = strings.TrimSpace(requested)
	if requested == "" {
		return "", &projectError{code: "path_required", message: "需要文件路径", status: http.StatusBadRequest}
	}
	candidate := requested
	if !filepath.IsAbs(candidate) {
		candidate = filepath.Join(root, filepath.FromSlash(candidate))
	}
	candidate = filepath.Clean(candidate)

	resolved, resolveErr := filepath.EvalSymlinks(candidate)
	if resolveErr == nil {
		if !pathWithin(root, resolved) {
			return "", &projectError{code: "path_not_allowed", message: "文件路径必须位于项目目录内", status: http.StatusBadRequest}
		}
		return resolved, nil
	}
	if !errors.Is(resolveErr, os.ErrNotExist) || !allowMissing {
		return "", &projectError{code: "path_not_found", message: "文件不存在", status: http.StatusNotFound}
	}
	// 允许 source 覆盖尚不存在的文件, 但父目录本身也必须解析到项目根内.
	parent, parentErr := filepath.EvalSymlinks(filepath.Dir(candidate))
	if parentErr != nil {
		return "", &projectError{code: "path_not_found", message: "文件不存在", status: http.StatusNotFound}
	}
	resolved = filepath.Join(parent, filepath.Base(candidate))
	if !pathWithin(root, resolved) {
		return "", &projectError{code: "path_not_allowed", message: "文件路径必须位于项目目录内", status: http.StatusBadRequest}
	}
	return resolved, nil
}

func pathWithin(root, path string) bool {
	relative, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return relative == "." || (relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator)))
}

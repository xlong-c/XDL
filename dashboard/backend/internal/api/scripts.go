package api

import (
	"encoding/json"
	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"net/http"
	"path/filepath"
	"strings"
)

func (s *Server) trustedScript(path string) bool {
	target, err := filepath.EvalSymlinks(path)
	if err != nil {
		return false
	}
	for _, root := range s.cfg.ScriptRoots {
		base, err := filepath.EvalSymlinks(root)
		if err != nil {
			continue
		}
		rel, err := filepath.Rel(base, target)
		if err == nil && filepath.IsLocal(rel) {
			return true
		}
	}
	return false
}

func (s *Server) handleScript(w http.ResponseWriter, r *http.Request, launch bool) {
	scope, err := s.requestScope(r)
	if err != nil {
		writeScopeError(w, err)
		return
	}
	var input struct {
		Path          string         `json:"path"`
		Digest        string         `json:"sha256"`
		Overrides     map[string]any `json:"overrides"`
		YAMLOverrides map[string]any `json:"yaml_overrides"`
		YAMLDigest    string         `json:"yaml_sha256"`
		Accelerator   string         `json:"accelerator"`
		Devices       []int          `json:"devices"`
		ScriptArgs    []string       `json:"script_args"`
	}
	bad := func(msg string) { writeError(w, 400, "invalid_script", msg) }
	if launch && (r.Header.Get("X-XDL-Script") != "run" || !strings.HasPrefix(r.Header.Get("Content-Type"), "application/json")) {
		bad("需要明确确认执行脚本")
		return
	}
	if err := decodeJSON(r, &input); err != nil {
		bad(err.Error())
		return
	}
	ctx := r.Context()
	project, err := s.database.GetProject(ctx, scope.ProjectID)
	if err != nil {
		bad(err.Error())
		return
	}
	file, err := s.projects.ReadFile(ctx, scope.ProjectID, input.Path)
	if err != nil {
		writeProjectError(w, err)
		return
	}
	if filepath.Ext(file.Path) != ".py" || file.Kind != "text" || file.Truncated {
		bad("需要完整的 UTF-8 Python 脚本")
		return
	}
	trusted := s.trustedScript(filepath.Join(project.ProjectRoot, file.Path))
	if launch && !trusted {
		writeError(w, 403, "untrusted_script", "入口未包含在服务端 script_roots 中")
		return
	}
	if (launch || input.Digest != "") && input.Digest != file.SHA256 {
		writeError(w, 409, "script_changed", "脚本已改变, 请重新解析")
		return
	}
	for _, arg := range input.ScriptArgs {
		if strings.ContainsRune(arg, '\x00') {
			bad("脚本参数不能包含 NUL 字符")
			return
		}
	}
	req := map[string]any{"action": "inspect_script", "source": file.Text, "overrides": input.Overrides}
	var result struct {
		OK       bool `json:"ok"`
		Message  string
		Runnable bool
		Epochs   int
		Configs  []string
	}
	var raw json.RawMessage
	inspect := func() bool {
		result.OK = false
		raw, err = s.workerCall(ctx, req)
		if err != nil {
			writeError(w, 503, "worker_unavailable", err.Error())
			return false
		}
		if json.Unmarshal(raw, &result) != nil || !result.OK {
			if result.Message == "" {
				result.Message = "解析失败, 请检查源码或参数"
			}
			bad(result.Message)
			return false
		}
		return true
	}
	if !inspect() {
		return
	}
	var yamlSource, yamlHash string
	if len(result.Configs) == 1 && filepath.IsLocal(result.Configs[0]) && (strings.HasSuffix(result.Configs[0], ".yaml") || strings.HasSuffix(result.Configs[0], ".yml")) {
		config, e := s.projects.ReadFile(ctx, scope.ProjectID, result.Configs[0])
		if e == nil && config.Kind == "text" && !config.Truncated {
			yamlSource, yamlHash = config.Text, config.SHA256
			req["yaml_source"], req["yaml_overrides"] = yamlSource, input.YAMLOverrides
			if !inspect() {
				return
			}
		}
	}
	if !launch {
		writeJSON(w, 200, map[string]any{"analysis": raw, "trusted": trusted, "sha256": file.SHA256, "source": file.Text, "yaml_sha256": yamlHash})
		return
	}
	if !result.Runnable {
		bad("需要一个 Trainer.fit 调用")
		return
	}
	if input.YAMLDigest != yamlHash || (yamlHash == "" && len(input.YAMLOverrides) > 0) {
		writeError(w, 409, "config_changed", "配置已改变, 请重新解析")
		return
	}
	run, err := s.manager.SubmitScript(ctx, queue.ScriptRequest{ProjectID: scope.ProjectID, ExperimentID: scope.ExperimentID, Path: file.Path, Source: file.Text, Digest: file.SHA256, Epochs: result.Epochs, Accelerator: input.Accelerator, Devices: input.Devices, Overrides: input.Overrides, YAMLSource: yamlSource, YAMLDigest: yamlHash, YAMLOverrides: input.YAMLOverrides, ScriptArgs: input.ScriptArgs})
	if err != nil {
		bad(err.Error())
		return
	}
	writeJSON(w, 202, toRunResponse(run))
}

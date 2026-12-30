package workflow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// SemanticChecker 做 XDL 语义预检. 结构校验由本包完成, 语义校验必须来自
// Python compiler, Go 不复制节点目录和组件构建逻辑.
type SemanticChecker interface {
	Validate(ctx context.Context, snapshot []byte) ([]Issue, error)
}

// WorkerCaller 允许项目工作台调用同一个 Python worker 的导入/导出/脚本分析动作.
type WorkerCaller interface {
	Call(ctx context.Context, request map[string]any) (json.RawMessage, error)
}

// CompilerConfig 是调用 Python compiler 的配置.
type CompilerConfig struct {
	PythonExecutable string
	ProjectRoot      string
	DataRoot         string
	CatalogPath      string
	Module           string
	Timeout          time.Duration
}

// CompilerChecker 通过子进程调用 dashboard.worker.workflow_cli 做语义预检.
type CompilerChecker struct {
	cfg             CompilerConfig
	metadataMu      sync.Mutex
	metadata        map[string]json.RawMessage
	metadataErr     map[string]error
	retryMetadataAt map[string]time.Time
}

// NewCompilerChecker 构造一个 Python compiler 预检器.
func NewCompilerChecker(cfg CompilerConfig) *CompilerChecker {
	if cfg.Module == "" {
		cfg.Module = "dashboard.worker.workflow_cli"
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 60 * time.Second
	}
	return &CompilerChecker{
		cfg: cfg, metadata: map[string]json.RawMessage{},
		metadataErr: map[string]error{}, retryMetadataAt: map[string]time.Time{},
	}
}

type compileRequest struct {
	Action   string          `json:"action"`
	Snapshot json.RawMessage `json:"snapshot"`
	Options  compileOptions  `json:"options"`
}

type compileOptions struct {
	DataRoot      string `json:"data_root,omitempty"`
	ProjectRoot   string `json:"project_root,omitempty"`
	CheckRegistry bool   `json:"check_registry"`
	CatalogPath   string `json:"catalog_path,omitempty"`
}

type compileResponse struct {
	OK               bool            `json:"ok"`
	Action           string          `json:"action"`
	CompilerVersion  string          `json:"compiler_version"`
	ExecutionProfile string          `json:"execution_profile"`
	Issues           []Issue         `json:"issues"`
	Warnings         []Issue         `json:"warnings"`
	Components       json.RawMessage `json:"components"`
}

// Validate 调用 Python compiler 校验快照.
//
// 子进程不可用或超时都会返回 compiler_unavailable 错误问题, 而不是静默放行.
func (c *CompilerChecker) Validate(ctx context.Context, snapshot []byte) ([]Issue, error) {
	return c.ValidateForProject(ctx, c.cfg.ProjectRoot, snapshot)
}

// ValidateForProject 按项目根调用 Python compiler 校验快照, 让项目声明的
// python_paths 与 bootstrap_imports 参与自定义组件注册.
func (c *CompilerChecker) ValidateForProject(ctx context.Context, projectRoot string, snapshot []byte) ([]Issue, error) {
	if strings.TrimSpace(projectRoot) == "" {
		projectRoot = c.cfg.ProjectRoot
	}
	response, err := c.call(ctx, compileRequest{
		Action:   "validate",
		Snapshot: json.RawMessage(snapshot),
		Options: compileOptions{
			DataRoot:      c.cfg.DataRoot,
			ProjectRoot:   projectRoot,
			CheckRegistry: true,
			CatalogPath:   c.cfg.CatalogPath,
		},
	})
	if err != nil {
		return []Issue{ErrorIssue(CodeCompilerUnavailable, err.Error(), "")}, nil
	}
	issues := make([]Issue, 0, len(response.Issues)+len(response.Warnings))
	issues = append(issues, response.Issues...)
	issues = append(issues, response.Warnings...)
	if !response.OK && !HasErrors(issues) {
		issues = append(issues, ErrorIssue(
			CodeInvalidSnapshot,
			"workflow compiler 拒绝该快照但没有给出具体问题",
			"",
		))
	}
	return issues, nil
}

// DescribeComponents caches metadata for the lifetime of the Dashboard process.
func (c *CompilerChecker) DescribeComponents(ctx context.Context) (json.RawMessage, error) {
	return c.DescribeComponentsForProject(ctx, c.cfg.ProjectRoot)
}

// DescribeComponentsForProject 按项目根缓存组件元信息. 不同项目可声明不同的
// bootstrap_imports, 因此缓存不能跨项目共享.
func (c *CompilerChecker) DescribeComponentsForProject(ctx context.Context, projectRoot string) (json.RawMessage, error) {
	if strings.TrimSpace(projectRoot) == "" {
		projectRoot = c.cfg.ProjectRoot
	}
	c.metadataMu.Lock()
	defer c.metadataMu.Unlock()
	if c.metadata[projectRoot] != nil || time.Now().Before(c.retryMetadataAt[projectRoot]) {
		return c.metadata[projectRoot], c.metadataErr[projectRoot]
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	response, err := c.call(ctx, compileRequest{
		Action:  "describe_components",
		Options: compileOptions{CatalogPath: c.cfg.CatalogPath, ProjectRoot: projectRoot},
	})
	if err == nil && (!response.OK || len(response.Components) == 0 || response.Action != "describe_components" || response.Components[0] != '[') {
		err = errors.New("workflow compiler did not return component metadata")
	}
	if err != nil {
		if ctx.Err() == nil {
			c.retryMetadataAt[projectRoot] = time.Now().Add(10 * time.Second)
			c.metadataErr[projectRoot] = err
		}
		return nil, err
	}
	c.metadata[projectRoot], c.metadataErr[projectRoot] = response.Components, nil
	return c.metadata[projectRoot], nil
}

func (c *CompilerChecker) call(ctx context.Context, request compileRequest) (compileResponse, error) {
	payload, err := json.Marshal(request)
	if err != nil {
		return compileResponse{}, fmt.Errorf("encode compiler request: %w", err)
	}
	raw, err := c.run(ctx, payload)
	if err != nil {
		return compileResponse{}, err
	}
	var response compileResponse
	if err := json.Unmarshal(raw, &response); err != nil {
		return compileResponse{}, fmt.Errorf("workflow compiler 返回了不可解析的结果: %w", err)
	}
	return response, nil
}

// Call 发送一个自定义 worker 请求并返回原始 JSON 响应.
func (c *CompilerChecker) Call(ctx context.Context, request map[string]any) (json.RawMessage, error) {
	payload, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("encode worker request: %w", err)
	}
	return c.run(ctx, payload)
}

func (c *CompilerChecker) run(ctx context.Context, payload []byte) (json.RawMessage, error) {
	if strings.TrimSpace(c.cfg.PythonExecutable) == "" {
		return nil, errors.New("python_executable is not configured")
	}
	timeoutCtx, cancel := context.WithTimeout(ctx, c.cfg.Timeout)
	defer cancel()
	command := exec.CommandContext(timeoutCtx, c.cfg.PythonExecutable, "-m", c.cfg.Module)
	// 超时后即使子进程留下了持有管道的孙进程, 也要在有限时间内返回.
	command.WaitDelay = 2 * time.Second
	command.Dir = c.cfg.ProjectRoot
	command.Stdin = bytes.NewReader(payload)
	command.Env = append(os.Environ(),
		"PYTHONPATH="+prependPathList(c.cfg.ProjectRoot, os.Getenv("PYTHONPATH")),
		"PYTHONDONTWRITEBYTECODE=1",
	)
	var stdout, stderr bytes.Buffer
	command.Stdout = &stdout
	command.Stderr = &stderr
	if err := command.Run(); err != nil {
		message := strings.TrimSpace(stderr.String())
		if message == "" {
			message = err.Error()
		}
		return nil, fmt.Errorf("无法运行 workflow compiler: %s", message)
	}
	body := append([]byte(nil), stdout.Bytes()...)
	if !json.Valid(body) {
		return nil, fmt.Errorf("workflow compiler 返回了不可解析的结果")
	}
	return body, nil
}

func prependPathList(root, existing string) string {
	if existing == "" {
		return root
	}
	return root + string(os.PathListSeparator) + existing
}

// ResolvePythonExecutable 解析配置里的解释器路径.
func ResolvePythonExecutable(configured string) (string, error) {
	if configured == "" {
		return "", errors.New("python_executable is not configured")
	}
	if filepath.IsAbs(configured) {
		if _, err := os.Stat(configured); err != nil {
			return "", fmt.Errorf("python executable %q: %w", configured, err)
		}
		return configured, nil
	}
	if path, err := exec.LookPath(configured); err == nil {
		return path, nil
	}
	if configured == "python" {
		for _, candidate := range []string{"python3", "py"} {
			if path, err := exec.LookPath(candidate); err == nil {
				return path, nil
			}
		}
	}
	return "", fmt.Errorf("python executable %q was not found", configured)
}

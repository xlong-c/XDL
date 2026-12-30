package projects

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"gopkg.in/yaml.v3"
)

var moduleNamePattern = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$`)

// Runtime 是项目描述中声明的 Python 运行环境.
type Runtime struct {
	// PythonPaths 已解析为项目根内的绝对路径, 顺序与描述文件一致.
	PythonPaths      []string
	BootstrapImports []string
}

// ValidateRuntimeFields 校验项目描述里的 python_paths 与 bootstrap_imports.
func ValidateRuntimeFields(projectRoot string, pythonPaths, bootstrapImports []string) ([]string, error) {
	root, err := filepath.Abs(projectRoot)
	if err != nil {
		return nil, err
	}
	resolved := make([]string, 0, len(pythonPaths))
	for _, value := range pythonPaths {
		trimmed := strings.TrimSpace(value)
		if trimmed == "" || trimmed != value {
			return nil, fmt.Errorf("python_paths 含空路径或多余空白: %q", value)
		}
		if filepath.IsAbs(value) || filepath.VolumeName(value) != "" || !filepath.IsLocal(value) {
			return nil, fmt.Errorf("python_paths 必须是项目根内的相对路径: %q", value)
		}
		candidate := filepath.Join(root, filepath.FromSlash(value))
		if evaluated, evalErr := filepath.EvalSymlinks(candidate); evalErr == nil {
			candidate = evaluated
		}
		if !withinRoot(root, candidate) {
			return nil, fmt.Errorf("python_paths 必须是项目根内的相对路径: %q", value)
		}
		resolved = append(resolved, filepath.Clean(candidate))
	}
	for _, name := range bootstrapImports {
		if !moduleNamePattern.MatchString(name) {
			return nil, fmt.Errorf("bootstrap_imports 含无效 Python 模块名: %q", name)
		}
	}
	return resolved, nil
}

// ResolveRuntime 读取项目根的 xdl.project.yaml 并返回解析后的运行环境.
// 描述文件不存在时返回空运行环境; 字段无效或 YAML 无法解析时返回错误.
func ResolveRuntime(projectRoot string) (Runtime, error) {
	path := filepath.Join(projectRoot, DescriptorName)
	raw, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return Runtime{}, nil
		}
		return Runtime{}, fmt.Errorf("无法读取 %s: %w", DescriptorName, err)
	}
	var descriptor Descriptor
	if err := yaml.Unmarshal(raw, &descriptor); err != nil {
		return Runtime{}, fmt.Errorf("%s 无法解析: %w", DescriptorName, err)
	}
	pythonPaths, err := ValidateRuntimeFields(projectRoot, descriptor.PythonPaths, descriptor.BootstrapImports)
	if err != nil {
		return Runtime{}, fmt.Errorf("%s: %w", DescriptorName, err)
	}
	return Runtime{
		PythonPaths:      pythonPaths,
		BootstrapImports: append([]string(nil), descriptor.BootstrapImports...),
	}, nil
}

func withinRoot(root, candidate string) bool {
	relative, err := filepath.Rel(root, candidate)
	if err != nil {
		return false
	}
	return relative == "." || (relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator)) && !filepath.IsAbs(relative))
}

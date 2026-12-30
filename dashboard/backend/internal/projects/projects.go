// Package projects owns local project binding: root validation, the portable
// xdl.project.yaml descriptor, directory browsing and experiment file layout.
package projects

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/store"
	"gopkg.in/yaml.v3"
)

const (
	DescriptorName = "xdl.project.yaml"
	DefaultMinFree = 64 << 20
)

// Service 处理项目目录相关操作. 探测函数可注入, 用于确定性地模拟只读与磁盘不足.
type Service struct {
	cfg     config.Config
	store   *store.Store
	Now     func() time.Time
	NewID   func(prefix string) (string, error)
	Probe   func(dir string) error
	Free    func(path string) (uint64, error)
	MinFree uint64
}

func New(cfg config.Config, database *store.Store) *Service {
	return &Service{
		cfg: cfg, store: database, Now: func() time.Time { return time.Now().UTC() },
		NewID: newID, Probe: probeWritable, Free: freeBytes, MinFree: DefaultMinFree,
	}
}

// Error 带字段与稳定错误码, API 直接映射到 4xx.
type Error struct {
	Code    string `json:"code"`
	Field   string `json:"field,omitempty"`
	Message string `json:"message"`
	Status  int    `json:"-"`
}

func (e *Error) Error() string { return e.Message }

func fieldError(code, field, message string) *Error {
	return &Error{Code: code, Field: field, Message: message, Status: 400}
}

type PathCheck struct {
	Path      string   `json:"path"`
	Exists    bool     `json:"exists"`
	Directory bool     `json:"directory"`
	Writable  bool     `json:"writable"`
	FreeBytes uint64   `json:"free_bytes,omitempty"`
	Issues    []string `json:"issues,omitempty"`
}

type Conflict struct {
	Field   string `json:"field"`
	Code    string `json:"code"`
	Message string `json:"message"`
	Path    string `json:"path,omitempty"`
	Owner   string `json:"owner,omitempty"`
}

type PreflightResult struct {
	Valid       bool        `json:"valid"`
	ProjectRoot PathCheck   `json:"project_root"`
	OutputRoot  PathCheck   `json:"output_root"`
	Conflicts   []Conflict  `json:"conflicts,omitempty"`
	DataRoots   []PathCheck `json:"data_roots,omitempty"`
}

type CreateRequest struct {
	Name        string `json:"name"`
	ProjectRoot string `json:"project_root"`
	OutputRoot  string `json:"output_root"`
}

type UpdateRequest struct {
	Name       string `json:"name"`
	OutputRoot string `json:"output_root"`
}

type Initialization struct {
	ProjectRoot string   `json:"project_root"`
	OutputRoot  string   `json:"output_root"`
	Files       []string `json:"files"`
	Directories []string `json:"directories"`
}

type OpenRequest struct {
	ProjectRoot string `json:"project_root"`
	OutputRoot  string `json:"output_root"`
	Name        string `json:"name"`
	Initialize  bool   `json:"initialize"`
}

type OpenResult struct {
	Project        *store.Project  `json:"project,omitempty"`
	Initialization *Initialization `json:"initialization,omitempty"`
	NeedsConfirm   bool            `json:"needs_confirmation"`
}

type DirectoryEntry struct {
	Name       string `json:"name"`
	Path       string `json:"path"`
	IsDir      bool   `json:"is_dir"`
	Writable   bool   `json:"writable"`
	ProjectID  string `json:"project_id,omitempty"`
	MountPoint string `json:"mount_point,omitempty"`
}

type DirectoryListing struct {
	Path     string           `json:"path"`
	Parent   string           `json:"parent,omitempty"`
	Roots    []DirectoryEntry `json:"roots"`
	Entries  []DirectoryEntry `json:"entries"`
	Free     uint64           `json:"free_bytes,omitempty"`
	Writable bool             `json:"writable"`
	Error    string           `json:"error,omitempty"`
}

// Descriptor 是写入项目根的便携描述, 不包含本机绝对路径.
type Descriptor struct {
	Version          int               `yaml:"version"`
	ProjectID        string            `yaml:"project_id"`
	Name             string            `yaml:"name"`
	Environment      string            `yaml:"environment,omitempty"`
	Paths            map[string]string `yaml:"paths"`
	PythonPaths      []string          `yaml:"python_paths,omitempty"`
	BootstrapImports []string          `yaml:"bootstrap_imports,omitempty"`
}

func (s *Service) NowUTC() time.Time {
	if s.Now == nil {
		return time.Now().UTC()
	}
	return s.Now()
}

func (s *Service) newProjectID() (string, error) {
	if s.NewID == nil {
		return newID("proj-")
	}
	return s.NewID("proj-")
}

// AllowedRoots 返回后端可浏览的根. 配置为空时使用平台默认候选根:
// Windows 为本地固定/可移动磁盘根与用户 HOME, 其他平台保持 HOME, /mnt 与 /tmp.
func (s *Service) AllowedRoots() []string {
	candidates := append([]string(nil), s.cfg.AllowedRoots...)
	if len(candidates) == 0 {
		candidates = append(candidates, config.DefaultAllowedRoots()...)
	}
	seen := make(map[string]bool)
	result := make([]string, 0, len(candidates))
	for _, candidate := range candidates {
		path, err := filepath.Abs(candidate)
		if err != nil {
			continue
		}
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil {
			continue
		}
		if info, err := os.Stat(resolved); err != nil || !info.IsDir() {
			continue
		}
		if seen[resolved] {
			continue
		}
		seen[resolved] = true
		result = append(result, resolved)
	}
	sort.Strings(result)
	return result
}

func (s *Service) ProjectRoots(ctx context.Context) ([]DirectoryEntry, error) {
	projects, err := s.store.ListProjects(ctx)
	if err != nil {
		return nil, err
	}
	result := make([]DirectoryEntry, 0)
	for _, root := range s.AllowedRoots() {
		entry := DirectoryEntry{Name: labelForRoot(root), Path: root, IsDir: true, Writable: true, MountPoint: mountPointFor(root)}
		for _, project := range projects {
			if project.ProjectRoot == root || project.OutputRoot == root {
				entry.ProjectID = project.ID
			}
		}
		result = append(result, entry)
	}
	return result, nil
}

// ListDirectory 只列出允许根内的目录, 不跟随目录符号链接.
func (s *Service) ListDirectory(ctx context.Context, path string) (DirectoryListing, error) {
	listing := DirectoryListing{Roots: []DirectoryEntry{}, Entries: []DirectoryEntry{}}
	roots, err := s.ProjectRoots(ctx)
	if err != nil {
		return listing, err
	}
	listing.Roots = roots
	if strings.TrimSpace(path) == "" {
		return listing, nil
	}
	canonical, err := s.canonicalExisting(path)
	if err != nil {
		return listing, fieldError("path_not_found", "path", err.Error())
	}
	if !s.withinAllowed(canonical) {
		return listing, fieldError("path_not_allowed", "path", "目录不在允许浏览的根目录内")
	}
	info, err := os.Stat(canonical)
	if err != nil {
		return listing, fieldError("path_not_found", "path", err.Error())
	}
	if !info.IsDir() {
		return listing, fieldError("path_not_directory", "path", "选择的位置不是目录")
	}
	listing.Path = canonical
	if parent := filepath.Dir(canonical); parent != canonical && s.withinAllowed(parent) {
		listing.Parent = parent
	}
	listing.Writable = s.directoryWritable(canonical)
	if free, err := s.Free(canonical); err == nil {
		listing.Free = free
	}
	entries, err := os.ReadDir(canonical)
	if err != nil {
		return listing, fieldError("path_unreadable", "path", err.Error())
	}
	projects, _ := s.store.ListProjects(ctx)
	owners := make(map[string]string)
	for _, project := range projects {
		owners[project.ProjectRoot] = project.ID
		owners[project.OutputRoot] = project.ID
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		child := filepath.Join(canonical, entry.Name())
		item := DirectoryEntry{Name: entry.Name(), Path: child, IsDir: true, Writable: s.directoryWritable(child)}
		if owner, ok := owners[child]; ok {
			item.ProjectID = owner
		}
		listing.Entries = append(listing.Entries, item)
	}
	sort.Slice(listing.Entries, func(i, j int) bool {
		return strings.ToLower(listing.Entries[i].Name) < strings.ToLower(listing.Entries[j].Name)
	})
	return listing, nil
}

func (s *Service) CreateDirectory(ctx context.Context, parent, name string) (string, error) {
	canonical, err := s.canonicalExisting(parent)
	if err != nil {
		return "", fieldError("path_not_found", "path", err.Error())
	}
	if !s.withinAllowed(canonical) {
		return "", fieldError("path_not_allowed", "path", "目录不在允许浏览的根目录内")
	}
	trimmed := strings.TrimSpace(name)
	if trimmed == "" || trimmed == "." || trimmed == ".." || strings.ContainsAny(trimmed, `/\`) {
		return "", fieldError("invalid_name", "name", "新建目录名不能包含路径分隔符")
	}
	target := filepath.Join(canonical, trimmed)
	if err := os.Mkdir(target, 0o755); err != nil {
		return "", fieldError("mkdir_failed", "path", err.Error())
	}
	return target, nil
}

func (s *Service) Preflight(ctx context.Context, request CreateRequest, ignoreProjectID string) (PreflightResult, error) {
	result := PreflightResult{Conflicts: []Conflict{}, DataRoots: []PathCheck{}}
	projectRoot, projectErr := s.checkRoot(request.ProjectRoot, "project_root", true)
	result.ProjectRoot = projectRoot
	if projectErr != nil {
		result.Conflicts = append(result.Conflicts, *projectErr)
	}
	outputRoot, outputErr := s.checkRoot(request.OutputRoot, "output_root", false)
	result.OutputRoot = outputRoot
	if outputErr != nil {
		result.Conflicts = append(result.Conflicts, *outputErr)
	}
	if projectErr == nil && outputErr == nil {
		result.Conflicts = append(result.Conflicts, s.rootConflicts(result.ProjectRoot.Path, result.OutputRoot.Path, ignoreProjectID)...)
	}
	for _, root := range s.cfg.DataRoots {
		result.DataRoots = append(result.DataRoots, PathCheck{Path: root, Exists: true, Directory: true, Writable: false})
	}
	result.Valid = len(result.Conflicts) == 0
	return result, nil
}

func (s *Service) checkRoot(raw, field string, mustExist bool) (PathCheck, *Conflict) {
	check := PathCheck{Path: strings.TrimSpace(raw)}
	if check.Path == "" {
		return check, &Conflict{Field: field, Code: "path_required", Message: "必须选择目录"}
	}
	absolute, err := filepath.Abs(check.Path)
	if err != nil {
		return check, &Conflict{Field: field, Code: "path_invalid", Message: err.Error()}
	}
	canonical, err := s.canonicalMaybe(absolute)
	if err != nil {
		return check, &Conflict{Field: field, Code: "path_invalid", Message: err.Error()}
	}
	check.Path = canonical
	info, statErr := os.Stat(canonical)
	if statErr != nil {
		if !mustExist && errors.Is(statErr, os.ErrNotExist) {
			ancestor, ancestorErr := existingAncestor(filepath.Dir(canonical))
			if ancestorErr != nil {
				return check, &Conflict{Field: field, Code: "path_not_found", Message: "上级目录不存在"}
			}
			relative, relativeErr := filepath.Rel(ancestor, canonical)
			if relativeErr != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
				return check, &Conflict{Field: field, Code: "path_invalid", Message: "路径解析越界"}
			}
			check.Path = canonical
			check.Exists = false
			check.Directory = false
			if !s.withinAllowed(ancestor) {
				return check, &Conflict{Field: field, Code: "path_not_allowed", Message: "目录不在允许浏览的根目录内"}
			}
			check.Writable = s.directoryWritable(ancestor)
			if !check.Writable {
				return check, &Conflict{Field: field, Code: "path_not_writable", Message: "上级目录不可写"}
			}
			if free, freeErr := s.Free(ancestor); freeErr == nil {
				check.FreeBytes = free
			}
			return check, s.spaceConflict(field, check.FreeBytes)
		}
		return check, &Conflict{Field: field, Code: "path_not_found", Message: "目录不存在"}
	}
	if !info.IsDir() {
		return check, &Conflict{Field: field, Code: "path_not_directory", Message: "选择的位置不是目录"}
	}
	check.Exists = true
	check.Directory = true
	if !s.withinAllowed(canonical) {
		return check, &Conflict{Field: field, Code: "path_not_allowed", Message: "目录不在允许浏览的根目录内"}
	}
	check.Writable = s.directoryWritable(canonical)
	if !check.Writable {
		return check, &Conflict{Field: field, Code: "path_not_writable", Message: "目录不可写"}
	}
	if free, freeErr := s.Free(canonical); freeErr == nil {
		check.FreeBytes = free
	}
	return check, s.spaceConflict(field, check.FreeBytes)
}

func (s *Service) spaceConflict(field string, free uint64) *Conflict {
	minimum := s.MinFree
	if minimum == 0 {
		minimum = DefaultMinFree
	}
	if free > 0 && free < minimum {
		return &Conflict{Field: field, Code: "insufficient_space", Message: fmt.Sprintf("可用空间不足: 至少需要 %d MiB", minimum>>20)}
	}
	return nil
}

func (s *Service) rootConflicts(projectRoot, outputRoot, ignoreProjectID string) []Conflict {
	conflicts := make([]Conflict, 0)
	if projectRoot == outputRoot {
		conflicts = append(conflicts, Conflict{Field: "output_root", Code: "same_root", Message: "项目目录与产物目录不能相同", Path: projectRoot})
		return conflicts
	}
	if within(projectRoot, outputRoot) {
		conflicts = append(conflicts, Conflict{Field: "output_root", Code: "nested_root", Message: "产物目录不能位于项目目录内", Path: outputRoot})
	}
	if within(outputRoot, projectRoot) {
		conflicts = append(conflicts, Conflict{Field: "project_root", Code: "nested_root", Message: "项目目录不能位于产物目录内", Path: projectRoot})
	}
	projects, err := s.store.ListProjects(context.Background())
	if err != nil {
		return append(conflicts, Conflict{Field: "project_root", Code: "store_unavailable", Message: err.Error()})
	}
	for _, project := range projects {
		if project.ID == ignoreProjectID {
			continue
		}
		for _, existing := range []struct{ label, path string }{
			{"项目目录", project.ProjectRoot}, {"产物目录", project.OutputRoot},
		} {
			for _, candidate := range []struct{ field, path, label string }{
				{"project_root", projectRoot, "项目目录"}, {"output_root", outputRoot, "产物目录"},
			} {
				if overlap(existing.path, candidate.path) {
					conflicts = append(conflicts, Conflict{
						Field: candidate.field, Code: "root_in_use",
						Message: fmt.Sprintf("%s与项目 %s 的%s重叠", candidate.label, project.Name, existing.label),
						Path:    candidate.path, Owner: project.ID,
					})
				}
			}
		}
	}
	return conflicts
}

// Create 先在内存中完成全部检查, 再写描述与目录; 数据库失败时只清理本次新增内容.
func (s *Service) Create(ctx context.Context, request CreateRequest) (store.Project, error) {
	name := strings.TrimSpace(request.Name)
	if name == "" {
		name = filepath.Base(strings.TrimSpace(request.ProjectRoot))
	}
	if name == "" || name == "." || name == string(filepath.Separator) {
		return store.Project{}, fieldError("name_required", "name", "必须填写项目名称")
	}
	preflight, err := s.Preflight(ctx, request, "")
	if err != nil {
		return store.Project{}, err
	}
	if !preflight.Valid {
		return store.Project{}, &Error{Code: "preflight_failed", Message: "目录预检未通过", Status: 400}
	}
	id, err := s.newProjectID()
	if err != nil {
		return store.Project{}, err
	}
	created, err := s.initialize(ctx, id, name, preflight.ProjectRoot.Path, preflight.OutputRoot.Path)
	if err != nil {
		return store.Project{}, err
	}
	return created, nil
}

func (s *Service) initialize(ctx context.Context, id, name, projectRoot, outputRoot string) (store.Project, error) {
	createdProjectRoot := false
	if _, err := os.Stat(projectRoot); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(projectRoot, 0o755); err != nil {
			return store.Project{}, &Error{Code: "mkdir_failed", Field: "project_root", Message: err.Error(), Status: 500}
		}
		createdProjectRoot = true
	}
	createdDirs := make([]string, 0)
	for _, relative := range []string{"scripts", "models", "components", "configs", "workflows", "experiments", ".xdl"} {
		dir := filepath.Join(projectRoot, relative)
		if _, err := os.Stat(dir); errors.Is(err, os.ErrNotExist) {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				s.cleanup(createdProjectRoot, projectRoot, createdDirs)
				return store.Project{}, &Error{Code: "mkdir_failed", Field: "project_root", Message: err.Error(), Status: 500}
			}
			createdDirs = append(createdDirs, dir)
		}
	}
	createdOutputRoot := false
	if _, err := os.Stat(outputRoot); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(outputRoot, 0o755); err != nil {
			s.cleanup(createdProjectRoot, projectRoot, createdDirs)
			return store.Project{}, &Error{Code: "mkdir_failed", Field: "output_root", Message: err.Error(), Status: 500}
		}
		createdOutputRoot = true
	}
	descriptorPath := filepath.Join(projectRoot, DescriptorName)
	if _, err := os.Stat(descriptorPath); err == nil {
		s.cleanup(createdProjectRoot, projectRoot, createdDirs)
		if createdOutputRoot {
			_ = os.Remove(outputRoot)
		}
		return store.Project{}, &Error{Code: "descriptor_exists", Field: "project_root", Message: "目录已有 xdl.project.yaml, 请使用打开项目", Status: 409}
	}
	descriptor := Descriptor{
		Version: 1, ProjectID: id, Name: name,
		Paths: map[string]string{
			"scripts": "scripts", "models": "models", "components": "components",
			"configs": "configs", "workflows": "workflows", "experiments": "experiments",
		},
	}
	data, err := yaml.Marshal(descriptor)
	if err != nil {
		s.cleanup(createdProjectRoot, projectRoot, createdDirs)
		return store.Project{}, fmt.Errorf("encode project descriptor: %w", err)
	}
	if err := os.WriteFile(descriptorPath, data, 0o644); err != nil {
		s.cleanup(createdProjectRoot, projectRoot, createdDirs)
		return store.Project{}, &Error{Code: "write_failed", Field: "project_root", Message: err.Error(), Status: 500}
	}
	now := s.NowUTC()
	project := store.Project{
		ID: id, Name: name, ProjectRoot: projectRoot, OutputRoot: outputRoot,
		Environment: descriptor.Environment, CreatedAt: now, UpdatedAt: now,
	}
	if err := s.store.InsertProject(ctx, project); err != nil {
		s.cleanup(createdProjectRoot, projectRoot, createdDirs)
		if createdOutputRoot {
			_ = os.Remove(outputRoot)
		}
		_ = os.Remove(descriptorPath)
		return store.Project{}, err
	}
	return project, nil
}

func (s *Service) cleanup(createdProjectRoot bool, projectRoot string, createdDirs []string) {
	for i := len(createdDirs) - 1; i >= 0; i-- {
		_ = os.Remove(createdDirs[i])
	}
	if createdProjectRoot {
		_ = os.Remove(projectRoot)
	}
}

func (s *Service) Open(ctx context.Context, request OpenRequest) (OpenResult, error) {
	projectRoot, err := s.canonicalMaybe(strings.TrimSpace(request.ProjectRoot))
	if err != nil {
		return OpenResult{}, fieldError("path_invalid", "project_root", err.Error())
	}
	if !s.withinAllowed(projectRoot) {
		return OpenResult{}, fieldError("path_not_allowed", "project_root", "目录不在允许浏览的根目录内")
	}
	info, statErr := os.Stat(projectRoot)
	if statErr != nil || !info.IsDir() {
		return OpenResult{}, fieldError("path_not_found", "project_root", "项目目录不存在")
	}
	if existing, err := s.store.GetProjectByProjectRoot(ctx, projectRoot); err == nil {
		return OpenResult{Project: &existing}, nil
	} else if !errors.Is(err, store.ErrProjectNotFound) {
		return OpenResult{}, err
	}

	descriptorPath := filepath.Join(projectRoot, DescriptorName)
	if raw, err := os.ReadFile(descriptorPath); err == nil {
		var descriptor Descriptor
		if err := yaml.Unmarshal(raw, &descriptor); err != nil {
			return OpenResult{}, fieldError("descriptor_invalid", "project_root", "xdl.project.yaml 无法解析: "+err.Error())
		}
		if descriptor.ProjectID == "" || descriptor.Version != 1 {
			return OpenResult{}, fieldError("descriptor_invalid", "project_root", "xdl.project.yaml 缺少 version=1 或 project_id")
		}
		if _, err := ValidateRuntimeFields(projectRoot, descriptor.PythonPaths, descriptor.BootstrapImports); err != nil {
			return OpenResult{}, fieldError("descriptor_invalid", "project_root", "xdl.project.yaml: "+err.Error())
		}
		if bound, err := s.store.GetProject(ctx, descriptor.ProjectID); err == nil {
			if bound.ProjectRoot != projectRoot {
				return OpenResult{}, &Error{
					Code: "project_id_conflict", Field: "project_root", Status: 409,
					Message: fmt.Sprintf("项目 ID %s 已绑定到 %s; 请复制项目后新建 ID, 或重新绑定", descriptor.ProjectID, bound.ProjectRoot),
				}
			}
			return OpenResult{Project: &bound}, nil
		} else if !errors.Is(err, store.ErrProjectNotFound) {
			return OpenResult{}, err
		}
		if strings.TrimSpace(request.OutputRoot) == "" {
			return OpenResult{}, fieldError("output_required", "output_root", "首次打开项目需要指定产物目录")
		}
		name := strings.TrimSpace(descriptor.Name)
		if name == "" {
			name = filepath.Base(projectRoot)
		}
		preflight, err := s.Preflight(ctx, CreateRequest{Name: name, ProjectRoot: projectRoot, OutputRoot: request.OutputRoot}, "")
		if err != nil {
			return OpenResult{}, err
		}
		if !preflight.Valid {
			return OpenResult{}, &Error{Code: "preflight_failed", Message: "目录预检未通过", Status: 400}
		}
		now := s.NowUTC()
		project := store.Project{
			ID: descriptor.ProjectID, Name: name, ProjectRoot: projectRoot,
			OutputRoot: preflight.OutputRoot.Path, Environment: descriptor.Environment,
			CreatedAt: now, UpdatedAt: now,
		}
		if err := s.store.InsertProject(ctx, project); err != nil {
			return OpenResult{}, err
		}
		return OpenResult{Project: &project}, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return OpenResult{}, fieldError("descriptor_unreadable", "project_root", err.Error())
	}

	if !request.Initialize {
		initialization := s.initializationPreview(projectRoot, request.OutputRoot)
		return OpenResult{NeedsConfirm: true, Initialization: &initialization}, nil
	}
	if strings.TrimSpace(request.OutputRoot) == "" {
		return OpenResult{}, fieldError("output_required", "output_root", "初始化项目需要指定产物目录")
	}
	name := strings.TrimSpace(request.Name)
	if name == "" {
		name = filepath.Base(projectRoot)
	}
	preflight, err := s.Preflight(ctx, CreateRequest{Name: name, ProjectRoot: projectRoot, OutputRoot: request.OutputRoot}, "")
	if err != nil {
		return OpenResult{}, err
	}
	if !preflight.Valid {
		return OpenResult{}, &Error{Code: "preflight_failed", Message: "目录预检未通过", Status: 400}
	}
	id, err := s.newProjectID()
	if err != nil {
		return OpenResult{}, err
	}
	project, err := s.initialize(ctx, id, name, projectRoot, preflight.OutputRoot.Path)
	if err != nil {
		return OpenResult{}, err
	}
	return OpenResult{Project: &project}, nil
}

func (s *Service) initializationPreview(projectRoot, outputRoot string) Initialization {
	return Initialization{
		ProjectRoot: projectRoot,
		OutputRoot:  strings.TrimSpace(outputRoot),
		Files:       []string{DescriptorName},
		Directories: []string{"scripts", "models", "components", "configs", "workflows", "experiments", ".xdl"},
	}
}

// Update 修改项目名称或产物根; 旧 run 的绝对 output_dir 保持不变.
func (s *Service) Update(ctx context.Context, id string, request UpdateRequest) (store.Project, error) {
	project, err := s.store.GetProject(ctx, id)
	if err != nil {
		return store.Project{}, err
	}
	name := strings.TrimSpace(request.Name)
	if name != "" {
		project.Name = name
	}
	if request.OutputRoot != "" {
		preflight, err := s.Preflight(ctx, CreateRequest{
			Name: project.Name, ProjectRoot: project.ProjectRoot, OutputRoot: request.OutputRoot,
		}, project.ID)
		if err != nil {
			return store.Project{}, err
		}
		if !preflight.Valid {
			return store.Project{}, &Error{Code: "preflight_failed", Message: "目录预检未通过", Status: 400}
		}
		if !preflight.OutputRoot.Exists {
			if err := os.MkdirAll(preflight.OutputRoot.Path, 0o755); err != nil {
				return store.Project{}, &Error{Code: "mkdir_failed", Field: "output_root", Message: err.Error(), Status: 500}
			}
		}
		project.OutputRoot = preflight.OutputRoot.Path
	}
	project.UpdatedAt = s.NowUTC()
	if err := s.store.UpdateProject(ctx, project); err != nil {
		return store.Project{}, err
	}
	return s.store.GetProject(ctx, id)
}

func (s *Service) canonicalExisting(path string) (string, error) {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	return filepath.EvalSymlinks(absolute)
}

// existingAncestor 返回 path 自身或最近的已存在祖先, 用于允许在允许根内创建多级产物目录.
func existingAncestor(path string) (string, error) {
	current := filepath.Clean(path)
	for {
		if info, err := os.Stat(current); err == nil {
			if !info.IsDir() {
				return "", fmt.Errorf("%s is not a directory", current)
			}
			return filepath.EvalSymlinks(current)
		}
		parent := filepath.Dir(current)
		if parent == current {
			return "", os.ErrNotExist
		}
		current = parent
	}
}

func (s *Service) canonicalMaybe(path string) (string, error) {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(absolute)
	if err == nil {
		return resolved, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	parent, parentErr := filepath.EvalSymlinks(filepath.Dir(absolute))
	if parentErr != nil {
		return filepath.Clean(absolute), nil
	}
	return filepath.Join(parent, filepath.Base(absolute)), nil
}

func (s *Service) withinAllowed(path string) bool {
	for _, root := range s.AllowedRoots() {
		if within(root, path) {
			return true
		}
	}
	return false
}

func (s *Service) directoryWritable(path string) bool {
	if s.Probe == nil {
		return false
	}
	return s.Probe(path) == nil
}

func within(root, path string) bool {
	relative, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return relative == "." || (relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator)))
}

func overlap(first, second string) bool {
	return within(first, second) || within(second, first)
}

func probeWritable(dir string) error {
	file, err := os.CreateTemp(dir, ".xdl-write-check-*")
	if err != nil {
		return err
	}
	name := file.Name()
	if err := file.Close(); err != nil {
		_ = os.Remove(name)
		return err
	}
	return os.Remove(name)
}

func labelForRoot(path string) string {
	if path == "/mnt" {
		return "Windows drives"
	}
	if strings.HasPrefix(path, "/mnt/") && len(path) == len("/mnt/x") {
		return strings.ToUpper(strings.TrimPrefix(path, "/mnt/")) + ":"
	}
	if base := filepath.Base(path); base != "" && base != "/" {
		return base
	}
	return path
}

func mountPointFor(path string) string {
	return path
}

func newID(prefix string) (string, error) {
	var value [12]byte
	if _, err := rand.Read(value[:]); err != nil {
		return "", fmt.Errorf("generate id: %w", err)
	}
	return prefix + hex.EncodeToString(value[:]), nil
}

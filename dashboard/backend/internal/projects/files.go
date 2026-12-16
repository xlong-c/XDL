package projects

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"
)

const MaxTextFileBytes = 2 << 20

type FileEntry struct {
	Name string `json:"name"`
	Path string `json:"path"`
	Kind string `json:"kind"`
	Size int64  `json:"size,omitempty"`
}

type FileContent struct {
	Path      string `json:"path"`
	Kind      string `json:"kind"`
	Size      int64  `json:"size"`
	SHA256    string `json:"sha256"`
	Text      string `json:"text,omitempty"`
	Truncated bool   `json:"truncated,omitempty"`
	Language  string `json:"language,omitempty"`
}

// Tree 返回项目根内的扁平文件清单, 跳过 VCS 与缓存目录, 不跟随符号链接目录.
func (s *Service) Tree(ctx context.Context, projectID, relative string, depth int) ([]FileEntry, error) {
	project, err := s.store.GetProject(ctx, projectID)
	if err != nil {
		return nil, err
	}
	if depth <= 0 || depth > 6 {
		depth = 3
	}
	root, err := filepath.EvalSymlinks(project.ProjectRoot)
	if err != nil {
		return nil, fieldError("project_root_missing", "project_id", "项目目录不可用: "+err.Error())
	}
	target, err := safeRelative(root, relative)
	if err != nil {
		return nil, err
	}
	info, err := os.Lstat(target)
	if err != nil {
		return nil, fieldError("path_not_found", "path", "文件或目录不存在")
	}
	if !info.IsDir() {
		return []FileEntry{fileEntry(root, target, info)}, nil
	}
	entries := make([]FileEntry, 0, 64)
	baseDepth := strings.Count(target, string(filepath.Separator))
	err = filepath.WalkDir(target, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if path == target {
			return nil
		}
		if strings.Count(path, string(filepath.Separator))-baseDepth > depth {
			if entry.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		name := entry.Name()
		if entry.IsDir() && (name == ".git" || name == "__pycache__" || name == "node_modules" || name == ".xdl") {
			return filepath.SkipDir
		}
		if strings.HasPrefix(name, ".") && name != ".gitignore" {
			if entry.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if entry.Type()&os.ModeSymlink != 0 {
			return nil
		}
		info, infoErr := entry.Info()
		if infoErr != nil {
			return nil
		}
		entries = append(entries, fileEntry(root, path, info))
		if len(entries) >= 4000 {
			return filepath.SkipAll
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Slice(entries, func(i, j int) bool {
		firstDir := entries[i].Kind == "directory"
		secondDir := entries[j].Kind == "directory"
		if firstDir != secondDir {
			return firstDir
		}
		return strings.ToLower(entries[i].Path) < strings.ToLower(entries[j].Path)
	})
	return entries, nil
}

func (s *Service) ReadFile(ctx context.Context, projectID, relative string) (FileContent, error) {
	project, err := s.store.GetProject(ctx, projectID)
	if err != nil {
		return FileContent{}, err
	}
	root, err := filepath.EvalSymlinks(project.ProjectRoot)
	if err != nil {
		return FileContent{}, fieldError("project_root_missing", "project_id", "项目目录不可用: "+err.Error())
	}
	target, err := safeRelative(root, relative)
	if err != nil {
		return FileContent{}, err
	}
	resolved, err := filepath.EvalSymlinks(target)
	if err != nil {
		return FileContent{}, fieldError("path_not_found", "path", "文件不存在")
	}
	if !within(root, resolved) {
		return FileContent{}, fieldError("path_not_allowed", "path", "文件链接指向项目目录之外")
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return FileContent{}, fieldError("path_not_found", "path", "文件不存在")
	}
	if info.IsDir() {
		return FileContent{}, fieldError("path_is_directory", "path", "该路径是目录")
	}
	relativePath, _ := filepath.Rel(root, resolved)
	result := FileContent{
		Path: filepath.ToSlash(relativePath), Kind: "file", Size: info.Size(),
		Language: languageFor(resolved),
	}
	if isBinary(resolved, info.Size()) {
		result.Kind = "binary"
		result.SHA256 = digestFile(resolved)
		return result, nil
	}
	file, err := os.Open(resolved)
	if err != nil {
		return FileContent{}, fieldError("path_unreadable", "path", err.Error())
	}
	defer file.Close()
	limited := io.LimitReader(file, MaxTextFileBytes+1)
	data, err := io.ReadAll(limited)
	if err != nil {
		return FileContent{}, fieldError("path_unreadable", "path", err.Error())
	}
	if len(data) > MaxTextFileBytes {
		data = data[:MaxTextFileBytes]
		result.Truncated = true
		result.Kind = "text"
	} else if !utf8.Valid(data) {
		result.Kind = "binary"
		result.SHA256 = digestFile(resolved)
		return result, nil
	} else {
		result.Kind = "text"
	}
	sum := sha256.Sum256(data)
	result.SHA256 = hex.EncodeToString(sum[:])
	result.Text = string(data)
	return result, nil
}

func safeRelative(root, relative string) (string, error) {
	cleaned := filepath.Clean(filepath.FromSlash(strings.TrimSpace(relative)))
	if cleaned == "." {
		return root, nil
	}
	if filepath.IsAbs(cleaned) || cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) {
		return "", fieldError("path_not_allowed", "path", "路径必须位于项目目录内")
	}
	target := filepath.Join(root, cleaned)
	if !within(root, target) {
		return "", fieldError("path_not_allowed", "path", "路径必须位于项目目录内")
	}
	return target, nil
}

func fileEntry(root, path string, info os.FileInfo) FileEntry {
	relative, _ := filepath.Rel(root, path)
	kind := "file"
	if info.IsDir() {
		kind = "directory"
	}
	return FileEntry{Name: info.Name(), Path: filepath.ToSlash(relative), Kind: kind, Size: info.Size()}
}

func isBinary(path string, size int64) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx", ".npz", ".npy",
		".png", ".jpg", ".jpeg", ".webp", ".gif", ".zip", ".tar", ".gz", ".7z",
		".pyc", ".so", ".dll", ".exe", ".sqlite", ".db", ".pdf", ".mp4":
		return true
	}
	_ = size
	return false
}

func languageFor(path string) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".py":
		return "python"
	case ".yaml", ".yml":
		return "yaml"
	case ".json":
		return "json"
	case ".md":
		return "markdown"
	case ".sh":
		return "shell"
	case ".toml":
		return "toml"
	}
	return "text"
}

func digestFile(path string) string {
	file, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return ""
	}
	return hex.EncodeToString(hash.Sum(nil))
}

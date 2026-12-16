package projects

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func newFixture(t *testing.T) (*Service, *store.Store, string) {
	t.Helper()
	root := t.TempDir()
	database, err := store.Open(filepath.Join(root, "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = database.Close() })
	cfg := config.Default()
	cfg.ProjectRoot = root
	cfg.OutputRoot = filepath.Join(root, "runs")
	cfg.DataRoot = filepath.Join(root, "data")
	cfg.AllowedRoots = []string{root}
	service := New(cfg, database)
	service.MinFree = 1
	return service, database, root
}

func writeText(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func fileDigest(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// P02: 中文与空格的根, 未存在的产物子目录, 描述文件不含本机绝对路径.
func TestCreateProjectWithChineseAndSpaces(t *testing.T) {
	service, database, root := newFixture(t)
	projectRoot := filepath.Join(root, "code", "细胞 A")
	writeText(t, filepath.Join(projectRoot, "scripts", "train.py"), "print('keep')\n")
	outputRoot := filepath.Join(root, "out", "A")

	project, err := service.Create(context.Background(), CreateRequest{
		Name: "细胞实验", ProjectRoot: projectRoot, OutputRoot: outputRoot,
	})
	if err != nil {
		t.Fatal(err)
	}
	if project.ID == "" || project.ProjectRoot != projectRoot || project.OutputRoot != outputRoot {
		t.Fatalf("unexpected project: %+v", project)
	}
	if _, err := os.Stat(outputRoot); err != nil {
		t.Fatalf("output root must be created: %v", err)
	}
	descriptor, err := os.ReadFile(filepath.Join(projectRoot, DescriptorName))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(descriptor), root) {
		t.Fatalf("portable descriptor must not contain host absolute paths:\n%s", descriptor)
	}
	for _, relative := range []string{"experiments", ".xdl", "scripts", "models", "components", "configs", "workflows"} {
		if _, err := os.Stat(filepath.Join(projectRoot, relative)); err != nil {
			t.Fatalf("missing initialized directory %s: %v", relative, err)
		}
	}
	projects, err := database.ListProjects(context.Background())
	if err != nil || len(projects) != 1 {
		t.Fatalf("recent projects: %+v, %v", projects, err)
	}
}

// P03: 相同根, 嵌套, 别名链接, 已占用根与未授权路径都必须被拒.
func TestPreflightRejectsRootConflicts(t *testing.T) {
	service, database, root := newFixture(t)
	projectRoot := filepath.Join(root, "code", "A")
	writeText(t, filepath.Join(projectRoot, "train.py"), "print(1)\n")
	outputRoot := filepath.Join(root, "out", "A")
	if _, err := service.Create(context.Background(), CreateRequest{Name: "A", ProjectRoot: projectRoot, OutputRoot: outputRoot}); err != nil {
		t.Fatal(err)
	}
	for _, dir := range []string{filepath.Join(root, "code", "B"), filepath.Join(outputRoot, "code")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	alias := filepath.Join(root, "alias-A")
	if err := os.Symlink(projectRoot, alias); err != nil {
		t.Fatal(err)
	}
	outside := t.TempDir()
	for _, tc := range []struct {
		name, project, output, field, code string
	}{
		{"same root", projectRoot, projectRoot, "output_root", "same_root"},
		{"output inside project", projectRoot, filepath.Join(projectRoot, "artifacts"), "output_root", "nested_root"},
		{"project inside output", filepath.Join(outputRoot, "code"), outputRoot, "project_root", "nested_root"},
		{"symlink alias", projectRoot, alias, "output_root", "same_root"},
		{"output already used", filepath.Join(root, "code", "B"), outputRoot, "output_root", "root_in_use"},
		{"project already used", projectRoot, filepath.Join(root, "out", "B"), "project_root", "root_in_use"},
		{"unauthorized", outside, filepath.Join(outside, "out"), "project_root", "path_not_allowed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			preflight, err := service.Preflight(context.Background(), CreateRequest{
				Name: "B", ProjectRoot: tc.project, OutputRoot: tc.output,
			}, "")
			if err != nil {
				t.Fatal(err)
			}
			if preflight.Valid {
				t.Fatalf("preflight must fail: %+v", preflight)
			}
			found := false
			for _, conflict := range preflight.Conflicts {
				if conflict.Field == tc.field && conflict.Code == tc.code {
					found = true
				}
			}
			if !found {
				t.Fatalf("want %s/%s, got %+v", tc.field, tc.code, preflight.Conflicts)
			}
		})
	}
	before, err := database.ListProjects(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := service.Create(context.Background(), CreateRequest{
		Name: "A2", ProjectRoot: projectRoot, OutputRoot: filepath.Join(root, "out", "A2"),
	}); err == nil {
		t.Fatal("direct create must reject conflicts too")
	}
	after, err := database.ListProjects(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(before) != len(after) || len(after) != 1 {
		t.Fatalf("rejected request must not change projects: before=%d after=%d", len(before), len(after))
	}
	if _, err := os.Stat(filepath.Join(projectRoot, "train.py")); err != nil {
		t.Fatalf("existing project files must be preserved: %v", err)
	}
}

// P04: 打开已有代码目录先预览; 确认后脚本字节不变; 别名重开返回同一 ID; 拷贝描述文件冲突.
func TestOpenExistingDirectoryIsIdempotent(t *testing.T) {
	service, _, root := newFixture(t)
	code := filepath.Join(root, "existing")
	script := filepath.Join(code, "scripts", "train.py")
	writeText(t, script, "print('original')\n")
	before := fileDigest(t, script)

	preview, err := service.Open(context.Background(), OpenRequest{ProjectRoot: code, OutputRoot: filepath.Join(root, "out", "existing")})
	if err != nil {
		t.Fatal(err)
	}
	if !preview.NeedsConfirm || preview.Initialization == nil || preview.Project != nil {
		t.Fatalf("unexpected preview: %+v", preview)
	}
	if _, err := os.Stat(filepath.Join(code, DescriptorName)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("preview must not write descriptor: %v", err)
	}
	if digest := fileDigest(t, script); digest != before {
		t.Fatal("preview must not modify the script")
	}

	opened, err := service.Open(context.Background(), OpenRequest{
		ProjectRoot: code, OutputRoot: filepath.Join(root, "out", "existing"), Initialize: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if opened.Project == nil || opened.Project.ID == "" {
		t.Fatalf("confirmed open must return project: %+v", opened)
	}
	if digest := fileDigest(t, script); digest != before {
		t.Fatal("confirmed open must not modify the script")
	}

	alias := filepath.Join(root, "existing-alias")
	if err := os.Symlink(code, alias); err != nil {
		t.Fatal(err)
	}
	again, err := service.Open(context.Background(), OpenRequest{ProjectRoot: alias})
	if err != nil {
		t.Fatal(err)
	}
	if again.Project == nil || again.Project.ID != opened.Project.ID {
		t.Fatalf("alias must resolve to the same project: %+v", again)
	}

	copied := filepath.Join(root, "copied")
	writeText(t, filepath.Join(copied, DescriptorName), string(mustRead(t, filepath.Join(code, DescriptorName))))
	_, err = service.Open(context.Background(), OpenRequest{ProjectRoot: copied, OutputRoot: filepath.Join(root, "out", "copied")})
	var projectErr *Error
	if !errors.As(err, &projectErr) || projectErr.Code != "project_id_conflict" {
		t.Fatalf("copy must raise project_id_conflict, got %v", err)
	}
}

// P05: 目录只读与磁盘不足由注入探测确定性地模拟; 恢复后一次重试只写一条记录.
func TestPreflightFailureAndRetry(t *testing.T) {
	service, database, root := newFixture(t)
	projectRoot := filepath.Join(root, "code", "flaky")
	outputRoot := filepath.Join(root, "out", "flaky")
	writeText(t, filepath.Join(projectRoot, "train.py"), "print(1)\n")

	service.Probe = func(path string) error {
		if path == outputRoot || path == projectRoot {
			return errors.New("permission denied")
		}
		return nil
	}
	preflight, err := service.Preflight(context.Background(), CreateRequest{Name: "flaky", ProjectRoot: projectRoot, OutputRoot: outputRoot}, "")
	if err != nil {
		t.Fatal(err)
	}
	if preflight.Valid {
		t.Fatalf("read-only roots must fail preflight: %+v", preflight)
	}
	if _, err := service.Create(context.Background(), CreateRequest{Name: "flaky", ProjectRoot: projectRoot, OutputRoot: outputRoot}); err == nil {
		t.Fatal("create must reject read-only roots")
	}
	if items, _ := database.ListProjects(context.Background()); len(items) != 0 {
		t.Fatalf("failed create must not insert a project: %+v", items)
	}

	service.Probe = func(string) error { return nil }
	service.MinFree = 1 << 30
	service.Free = func(string) (uint64, error) { return 1024, nil }
	preflight, err = service.Preflight(context.Background(), CreateRequest{Name: "flaky", ProjectRoot: projectRoot, OutputRoot: outputRoot}, "")
	if err != nil {
		t.Fatal(err)
	}
	if preflight.Valid || preflight.Conflicts[0].Code != "insufficient_space" {
		t.Fatalf("insufficient space must fail preflight: %+v", preflight)
	}

	service.Free = func(string) (uint64, error) { return 1 << 40, nil }
	created, err := service.Create(context.Background(), CreateRequest{Name: "flaky", ProjectRoot: projectRoot, OutputRoot: outputRoot})
	if err != nil {
		t.Fatal(err)
	}
	items, err := database.ListProjects(context.Background())
	if err != nil || len(items) != 1 || items[0].ID != created.ID {
		t.Fatalf("retry must create exactly one project: %+v, %v", items, err)
	}
}

// P06: 修改产物根后绑定更新, 旧产物根仍被记录; 未挂载的允许根不出现在选择器.
func TestUpdateOutputRootKeepsOldBinding(t *testing.T) {
	service, database, root := newFixture(t)
	projectRoot := filepath.Join(root, "code", "A")
	first := filepath.Join(root, "out", "A1")
	writeText(t, filepath.Join(projectRoot, "train.py"), "print(1)\n")
	project, err := service.Create(context.Background(), CreateRequest{Name: "A", ProjectRoot: projectRoot, OutputRoot: first})
	if err != nil {
		t.Fatal(err)
	}
	second := filepath.Join(root, "out", "A2")
	updated, err := service.Update(context.Background(), project.ID, UpdateRequest{OutputRoot: second})
	if err != nil {
		t.Fatal(err)
	}
	if updated.OutputRoot != second {
		t.Fatalf("output root not updated: %+v", updated)
	}
	if _, err := os.Stat(first); err != nil {
		t.Fatalf("old output root must remain: %v", err)
	}
	stored, err := database.GetProject(context.Background(), project.ID)
	if err != nil || stored.OutputRoot != second {
		t.Fatalf("stored output root: %+v, %v", stored, err)
	}

	missing := filepath.Join(root, "mnt", "missing-drive")
	service.cfg.AllowedRoots = append(service.cfg.AllowedRoots, missing)
	for _, allowed := range service.AllowedRoots() {
		if allowed == missing {
			t.Fatalf("unmounted root must not be listed: %v", allowed)
		}
	}
}

// 目录浏览限制在允许根内, 支持新建子目录.
func TestListDirectoryAndCreateSubdir(t *testing.T) {
	service, _, root := newFixture(t)
	writeText(t, filepath.Join(root, "code", "a.py"), "print(1)")
	listing, err := service.ListDirectory(context.Background(), root)
	if err != nil {
		t.Fatal(err)
	}
	if len(listing.Roots) != 1 || listing.Roots[0].Path != root {
		t.Fatalf("roots: %+v", listing.Roots)
	}
	if len(listing.Entries) != 1 || listing.Entries[0].Name != "code" {
		t.Fatalf("entries: %+v", listing.Entries)
	}
	created, err := service.CreateDirectory(context.Background(), filepath.Join(root, "code"), "新项目")
	if err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(created); err != nil || !info.IsDir() {
		t.Fatalf("created dir: %v", err)
	}
	if _, err := service.ListDirectory(context.Background(), "/etc"); err == nil {
		t.Fatal("directory outside allowed roots must be rejected")
	}
}

func mustRead(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

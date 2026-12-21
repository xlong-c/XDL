package api

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

// V01-V07 的初步浏览器验收. 需要 Chromium 可执行文件与已构建的前端.
func TestProjectBrowser(t *testing.T) {
	if os.Getenv("XDL_DASHBOARD_VISUALIZATION_BROWSER") != "1" {
		t.Skip("set XDL_DASHBOARD_VISUALIZATION_BROWSER=1 to run the Chromium workbench fixture")
	}
	server, _, _ := newTestServer(t, nil)
	root, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	dist := filepath.Join(root, "dashboard", "frontend", "dist")
	if _, err := os.Stat(filepath.Join(dist, "index.html")); err != nil {
		t.Fatalf("frontend/dist is missing; run pnpm --dir dashboard/frontend run build: %v", err)
	}
	server.cfg.FrontendDir = dist
	server.frontend = http.FileServer(http.Dir(dist))
	catalogPath := filepath.Join(root, "xdl", "workflow", "node_catalog.json")
	nodes, err := workflow.LoadCatalog(catalogPath)
	if err != nil {
		t.Fatal(err)
	}
	server.workflows = nodes
	python := os.Getenv("XDL_DASHBOARD_E2E_PYTHON")
	if python == "" {
		python = "python3"
	}
	checker := workflow.NewCompilerChecker(workflow.CompilerConfig{
		PythonExecutable: python, ProjectRoot: root,
		CatalogPath: catalogPath, Timeout: 90 * time.Second,
	})
	server.checker = checker

	host := httptest.NewServer(server)
	defer host.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()
	command := exec.CommandContext(ctx, python, "-m", "dashboard.worker.test_fixtures.project_browser")
	command.Dir = root
	command.Env = append(os.Environ(),
		"XDL_VIS_URL="+host.URL,
		"XDL_VIS_ROOT="+t.TempDir(),
		"XDL_VIS_OUT="+filepath.Join(root, "artifacts", "project-workbench-visual"),
		"XDL_VIS_SNAPSHOT="+filepath.Join(root, "dashboard", "templates", "workflows", "synthetic-cpu-demo.json"),
		"PYTHONPATH="+root+string(os.PathListSeparator)+os.Getenv("PYTHONPATH"),
	)
	if output, err := command.CombinedOutput(); err != nil {
		t.Fatalf("project browser acceptance failed: %v\n%s", err, output)
	} else {
		t.Logf("%s", output)
	}
}

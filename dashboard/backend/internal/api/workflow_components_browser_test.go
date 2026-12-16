package api

import (
	"bytes"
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

func TestWorkflowComponentsBrowser(t *testing.T) {
	server, compiler := newWorkflowBrowserFixture(t, true)
	runWorkflowBrowserFixture(t, compiler, "workflow_components", server)
}

func newWorkflowBrowserFixture(t *testing.T, missingModel bool) (*Server, workflow.CompilerConfig) {
	t.Helper()
	if os.Getenv("XDL_DASHBOARD_VISUALIZATION_BROWSER") != "1" {
		t.Skip("set XDL_DASHBOARD_VISUALIZATION_BROWSER=1 to run the Chromium fixture")
	}
	server, db, cfg := newTestServer(t, nil)
	root, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	cfg.FrontendDir = filepath.Join(root, "dashboard/frontend/dist")
	raw, err := os.ReadFile(filepath.Join(root, "xdl/workflow/node_catalog.json"))
	if err != nil {
		t.Fatal(err)
	}
	// 用目录批准但未安装的组件验证选择器的不可用状态.
	catalogPath := filepath.Join(t.TempDir(), "catalog.json")
	if missingModel {
		raw = bytes.Replace(raw, []byte(`"registry:resnet34"`), []byte(`"registry:NotInstalled"`), 1)
	}
	writeFile(t, catalogPath, string(raw))
	server.workflows, err = workflow.LoadCatalog(catalogPath)
	if err != nil {
		t.Fatal(err)
	}
	python := os.Getenv("XDL_DASHBOARD_E2E_PYTHON")
	if python == "" {
		python = "python"
	}
	compiler := workflow.CompilerConfig{PythonExecutable: python, ProjectRoot: root, CatalogPath: catalogPath}
	checker := workflow.NewCompilerChecker(compiler)
	replaced, err := NewServer(cfg, db, server.manager, server.catalog, server.workflows, checker, server.hub)
	if err != nil {
		t.Fatal(err)
	}
	return replaced, compiler
}

func runWorkflowBrowserFixture(t *testing.T, compiler workflow.CompilerConfig, module string, handler http.Handler, args ...string) {
	t.Helper()
	host := httptest.NewServer(handler)
	defer host.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, compiler.PythonExecutable, append([]string{"-m", "dashboard.worker.test_fixtures." + module, host.URL}, args...)...)
	cmd.Dir = compiler.ProjectRoot
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("browser acceptance failed: %v\n%s", err, output)
	} else {
		t.Logf("%s", output)
	}
}

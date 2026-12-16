package api

import (
	"net/http/httptest"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

func TestWorkflowCallbacksBrowser(t *testing.T) {
	server, compiler := newWorkflowBrowserFixture(t, false)
	missingCompiler := compiler
	missingCompiler.Module = "dashboard.worker.test_fixtures.workflow_callbacks"
	// Share the saved snapshots, but use an isolated checker and metadata cache.
	missingServer, err := NewServer(server.cfg, server.database, server.manager,
		server.catalog, server.workflows, workflow.NewCompilerChecker(missingCompiler), server.hub)
	if err != nil {
		t.Fatal(err)
	}
	missing := httptest.NewServer(missingServer)
	defer missing.Close()
	runWorkflowBrowserFixture(t, compiler, "workflow_callbacks", server, missing.URL)
}

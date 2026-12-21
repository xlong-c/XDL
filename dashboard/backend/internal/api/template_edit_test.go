package api

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/templates"
)

type templateEditChecker struct {
	fakeChecker
	requests []map[string]any
	fail     bool
}

func (c *templateEditChecker) Call(_ context.Context, request map[string]any) (json.RawMessage, error) {
	c.requests = append(c.requests, request)
	if c.fail {
		return json.RawMessage(`{"ok":false,"message":"invalid worker schema"}`), nil
	}
	return json.RawMessage(`{"ok":true}`), nil
}

func TestTemplateEditHTTP(t *testing.T) {
	// This HTTP route needs a catalog and worker but no queue or database.
	root := t.TempDir()
	catalogFile := filepath.Join(root, "dashboard", "templates", "catalog.json")
	definition := filepath.Join(filepath.Dir(catalogFile), "demo.yaml")
	source := filepath.Join(root, "config", "demo.yaml")
	writeFile(t, catalogFile, testTemplateCatalog)
	writeFile(t, definition, testTemplateDefinition)
	writeFile(t, source, "config_version: 1\ntrainer:\n  max_epochs: 3\n")
	store, err := templates.Open(catalogFile, root, filepath.Join(root, "data"))
	if err != nil {
		t.Fatal(err)
	}
	checker := &templateEditChecker{}
	server := &Server{cfg: config.Default(), catalog: store, checker: checker}

	list := func() templateListItem {
		t.Helper()
		response := do(t, server, http.MethodGet, "/api/templates", nil)
		var payload struct{ Templates []templateListItem }
		if err := json.Unmarshal(response.Body.Bytes(), &payload); err != nil || len(payload.Templates) != 1 {
			t.Fatalf("template list: %s (%v)", response.Body.String(), err)
		}
		return payload.Templates[0]
	}
	original := list()
	post := func(method, path, rev, yaml, origin, remote string, extra bool) *httptest.ResponseRecorder {
		t.Helper()
		input := map[string]string{"revision": rev, "yaml": yaml}
		if extra {
			input["path"] = definition
		}
		body, _ := json.Marshal(input)
		request := httptest.NewRequest(method, "http://localhost:8765/api/templates/"+path, strings.NewReader(string(body)))
		request.RemoteAddr = remote
		request.Header.Set("Origin", origin)
		response := httptest.NewRecorder()
		server.ServeHTTP(response, request)
		return response
	}
	assertStatus := func(response *httptest.ResponseRecorder, status int, code string) {
		t.Helper()
		if response.Code != status || (code != "" && !strings.Contains(response.Body.String(), `"code":"`+code+`"`)) {
			t.Fatalf("expected %d %q; got %d %s", status, code, response.Code, response.Body.String())
		}
	}
	const origin, peer = "http://localhost:8765", "127.0.0.1:12345"
	const proposed = "trainer.max_epochs: 7\n"
	assertStatus(post(http.MethodPut, "demo", original.Revision, proposed, "http://localhost:8766", peer, false), 403, "loopback_origin_required")
	assertStatus(post(http.MethodPut, "demo", original.Revision, proposed, origin, "192.0.2.1:1", false), 403, "loopback_origin_required")
	assertStatus(post(http.MethodPut, "random.yaml", original.Revision, proposed, origin, peer, false), 404, "template_not_found")
	assertStatus(post(http.MethodPut, "demo", original.Revision, proposed, origin, peer, true), 400, "invalid_request")
	assertStatus(post(http.MethodPut, "demo", "stale", proposed, origin, peer, false), 409, "template_changed")
	assertStatus(post(http.MethodPut, "demo", original.Revision, "model.target: unauthorized", origin, peer, false), 400, "template_invalid")
	assertStatus(post(http.MethodPut, "demo", original.Revision, "trainer.max_epochs: [7]", origin, peer, false), 400, "template_invalid")
	assertStatus(post(http.MethodPut, "demo", original.Revision, "trainer.max_epochs: 9\ntrainer.max_epochs: 7", origin, peer, false), 400, "template_invalid")
	if len(checker.requests) != 0 {
		t.Fatal("forbidden edit reached worker")
	}

	response := post(http.MethodPost, "demo/validate", original.Revision, proposed, origin, peer, false)
	assertStatus(response, 200, "")
	var preview templates.EditResult
	if err := json.Unmarshal(response.Body.Bytes(), &preview); err != nil || preview.YAML != proposed || preview.Template.Revision != original.Revision {
		t.Fatalf("invalid preview: %s (%v)", response.Body.String(), err)
	}
	if data, _ := os.ReadFile(definition); string(data) != testTemplateDefinition || list().Revision != original.Revision {
		t.Fatal("validate-only modified definition or catalog revision")
	}
	if request := checker.requests[0]; request["action"] != "validate_template" || request["overrides"].(map[string]any)["trainer.max_epochs"] != 7 {
		t.Fatalf("worker was not asked to validate merged defaults: %#v", request)
	}
	checker.fail = true
	assertStatus(post(http.MethodPut, "demo", original.Revision, proposed, origin, peer, false), 400, "template_invalid")
	if data, _ := os.ReadFile(definition); string(data) != testTemplateDefinition {
		t.Fatal("rejected worker validation modified definition")
	}
	checker.fail = false
	assertStatus(post(http.MethodPut, "demo", original.Revision, proposed, origin, peer, false), 200, "")
	updated := list()
	if updated.Revision == original.Revision || updated.EditableDefaultsYAML != proposed {
		t.Fatalf("save did not publish immediately: %#v", updated)
	}
	if data, _ := os.ReadFile(definition); string(data) != strings.Replace(testTemplateDefinition, "default: 1", "default: 7", 1) {
		t.Fatalf("save did not only replace expected field: %q", data)
	}
	if data, _ := os.ReadFile(source); string(data) != "config_version: 1\ntrainer:\n  max_epochs: 3\n" {
		t.Fatalf("training source was overwritten: %s", data)
	}
	assertStatus(post(http.MethodPut, "demo", original.Revision, "trainer.max_epochs: 9", origin, peer, false), 409, "template_changed")
	if after := list(); after.Revision != updated.Revision || after.EditableDefaultsYAML != proposed {
		t.Fatal("stale save clobbered the new template")
	}
}

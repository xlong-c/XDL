package api

import (
	"encoding/json"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func jsonBody(t *testing.T, value any) []byte {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func createProject(t *testing.T, server *Server, name, projectRoot, outputRoot string) map[string]any {
	t.Helper()
	if err := os.MkdirAll(projectRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodPost, "/api/projects", jsonBody(t, map[string]any{
		"name": name, "project_root": projectRoot, "output_root": outputRoot,
	}))
	if response.Code != http.StatusCreated {
		t.Fatalf("create project %s: %d %s", name, response.Code, response.Body.String())
	}
	return decodeBody(t, response)
}

func createExperiment(t *testing.T, server *Server, projectID, name, purpose string, workflow []byte) map[string]any {
	t.Helper()
	payload := map[string]any{"name": name, "purpose": purpose}
	if workflow != nil {
		payload["workflow"] = json.RawMessage(workflow)
	}
	response := do(t, server, http.MethodPost, "/api/projects/"+projectID+"/experiments", jsonBody(t, payload))
	if response.Code != http.StatusCreated {
		t.Fatalf("create experiment %s: %d %s", name, response.Code, response.Body.String())
	}
	return decodeBody(t, response)
}

func TestProjectCreateAndDirectories(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	projectRoot := filepath.Join(root, "code", "细胞 A")
	outputRoot := filepath.Join(root, "out", "A")
	created := createProject(t, server, "细胞实验", projectRoot, outputRoot)
	if created["project_root"] != projectRoot || created["output_root"] != outputRoot {
		t.Fatalf("unexpected project response: %+v", created)
	}
	if _, err := os.Stat(filepath.Join(projectRoot, "xdl.project.yaml")); err != nil {
		t.Fatalf("descriptor missing: %v", err)
	}
	descriptor, err := os.ReadFile(filepath.Join(projectRoot, "xdl.project.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(descriptor), root) {
		t.Fatalf("descriptor must stay portable:\n%s", descriptor)
	}

	list := do(t, server, http.MethodGet, "/api/projects", nil)
	if list.Code != http.StatusOK {
		t.Fatalf("list projects: %d %s", list.Code, list.Body.String())
	}
	projects := decodeBody(t, list)["projects"].([]any)
	if len(projects) != 2 {
		t.Fatalf("expected default plus project A, got %+v", projects)
	}

	listing := do(t, server, http.MethodGet, "/api/directories?path="+url.QueryEscape(projectRoot), nil)
	if listing.Code != http.StatusOK {
		t.Fatalf("list directory: %d %s", listing.Code, listing.Body.String())
	}
	if _, ok := decodeBody(t, listing)["entries"].([]any); !ok {
		t.Fatalf("directory listing missing entries: %s", listing.Body.String())
	}
	mkdir := do(t, server, http.MethodPost, "/api/directories", jsonBody(t, map[string]string{"parent": projectRoot, "name": "新子目录"}))
	if mkdir.Code != http.StatusCreated {
		t.Fatalf("create subdirectory: %d %s", mkdir.Code, mkdir.Body.String())
	}
	if _, err := os.Stat(filepath.Join(projectRoot, "新子目录")); err != nil {
		t.Fatal(err)
	}
}

func TestProjectCreateRejectsConflicts(t *testing.T) {
	server, database, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	projectRoot := filepath.Join(root, "code", "A")
	outputRoot := filepath.Join(root, "out", "A")
	created := createProject(t, server, "A", projectRoot, outputRoot)
	if created["id"] == "" {
		t.Fatal("created project id is empty")
	}
	if err := os.MkdirAll(filepath.Join(root, "code", "B"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, project, output, field, code string
	}{
		{"same", projectRoot, projectRoot, "output_root", "same_root"},
		{"nested", projectRoot, filepath.Join(projectRoot, "out"), "output_root", "nested_root"},
		{"used", filepath.Join(root, "code", "B"), outputRoot, "output_root", "root_in_use"},
		{"outside", filepath.VolumeName(root) + string(os.PathSeparator), filepath.Join(root, "out", "B"), "project_root", "path_not_allowed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			request := map[string]any{"name": "B", "project_root": tc.project, "output_root": tc.output}
			response := do(t, server, http.MethodPost, "/api/projects", jsonBody(t, request))
			if response.Code != http.StatusBadRequest {
				t.Fatalf("status = %d; body = %s", response.Code, response.Body.String())
			}
			var body struct {
				Preflight struct {
					Conflicts []struct {
						Field string `json:"field"`
						Code  string `json:"code"`
					} `json:"conflicts"`
				} `json:"preflight"`
				Error map[string]string `json:"error"`
			}
			if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
				t.Fatal(err)
			}
			found := false
			for _, conflict := range body.Preflight.Conflicts {
				if conflict.Field == tc.field && conflict.Code == tc.code {
					found = true
				}
			}
			if !found {
				t.Fatalf("want %s/%s, got %s", tc.field, tc.code, response.Body.String())
			}
		})
	}
	projects, err := database.ListProjects(t.Context())
	if err != nil || len(projects) != 2 {
		t.Fatalf("rejected creates must not add projects: %+v, %v", projects, err)
	}
}

func TestProjectOpenPreviewAndIdConflict(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	code := filepath.Join(root, "existing")
	script := filepath.Join(code, "scripts", "train.py")
	writeFile(t, script, "print('original')\n")
	before := fileDigest(t, script)

	preview := do(t, server, http.MethodPost, "/api/projects/open", jsonBody(t, map[string]any{
		"project_root": code, "output_root": filepath.Join(root, "out", "existing"),
	}))
	if preview.Code != http.StatusOK {
		t.Fatalf("open preview: %d %s", preview.Code, preview.Body.String())
	}
	body := decodeBody(t, preview)
	if body["needs_confirmation"] != true || body["initialization"] == nil {
		t.Fatalf("unexpected preview: %+v", body)
	}
	if _, err := os.Stat(filepath.Join(code, "xdl.project.yaml")); !os.IsNotExist(err) {
		t.Fatal("preview must not initialize the directory")
	}

	confirmed := do(t, server, http.MethodPost, "/api/projects/open", jsonBody(t, map[string]any{
		"project_root": code, "output_root": filepath.Join(root, "out", "existing"), "initialize": true,
	}))
	if confirmed.Code != http.StatusOK {
		t.Fatalf("open initialize: %d %s", confirmed.Code, confirmed.Body.String())
	}
	project := decodeBody(t, confirmed)["project"].(map[string]any)
	if fileDigest(t, script) != before {
		t.Fatal("opening must not rewrite user scripts")
	}
	again := do(t, server, http.MethodPost, "/api/projects/open", jsonBody(t, map[string]any{"project_root": code}))
	if again.Code != http.StatusOK || decodeBody(t, again)["project"].(map[string]any)["id"] != project["id"] {
		t.Fatalf("reopen must return the same project: %s", again.Body.String())
	}

	copied := filepath.Join(root, "copied")
	writeFile(t, filepath.Join(copied, "xdl.project.yaml"), string(mustReadFile(t, filepath.Join(code, "xdl.project.yaml"))))
	conflict := do(t, server, http.MethodPost, "/api/projects/open", jsonBody(t, map[string]any{
		"project_root": copied, "output_root": filepath.Join(root, "out", "copied"),
	}))
	if conflict.Code != http.StatusConflict || !strings.Contains(conflict.Body.String(), "project_id_conflict") {
		t.Fatalf("copy must report id conflict: %d %s", conflict.Code, conflict.Body.String())
	}
}

func TestExperimentsSaveRevisionAndFiles(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	projectRoot := filepath.Join(root, "code", "A")
	project := createProject(t, server, "A", projectRoot, filepath.Join(root, "out", "A"))
	projectID := project["id"].(string)
	experiment := createExperiment(t, server, projectID, "Baseline", "compare lr", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	experimentID := experiment["id"].(string)
	if experiment["revision"] != float64(1) || experiment["workflow_id"] == "" {
		t.Fatalf("unexpected experiment: %+v", experiment)
	}
	directory := filepath.Join(projectRoot, "experiments", experimentID)
	for _, name := range []string{"experiment.yaml", "notes.md", "workflow.json"} {
		if _, err := os.Stat(filepath.Join(directory, name)); err != nil {
			t.Fatalf("%s missing: %v", name, err)
		}
	}

	updated := do(t, server, http.MethodPut, "/api/experiments/"+experimentID+"?project_id="+projectID,
		jsonBody(t, map[string]any{"expected_revision": 1, "notes": "lr 0.01 -> 0.001", "purpose": "tune lr"}))
	if updated.Code != http.StatusOK {
		t.Fatalf("update experiment: %d %s", updated.Code, updated.Body.String())
	}
	saved := decodeBody(t, updated)
	if saved["revision"] != float64(2) || saved["notes"] != "lr 0.01 -> 0.001" {
		t.Fatalf("unexpected saved experiment: %+v", saved)
	}
	notes, err := os.ReadFile(filepath.Join(directory, "notes.md"))
	if err != nil || string(notes) != "lr 0.01 -> 0.001" {
		t.Fatalf("notes.md = %q, %v", notes, err)
	}

	conflict := do(t, server, http.MethodPut, "/api/experiments/"+experimentID+"?project_id="+projectID,
		jsonBody(t, map[string]any{"expected_revision": 1, "notes": "stale"}))
	if conflict.Code != http.StatusConflict {
		t.Fatalf("stale update: %d %s", conflict.Code, conflict.Body.String())
	}
	if current := decodeBody(t, conflict)["experiment"].(map[string]any); current["revision"] != float64(2) || current["notes"] != "lr 0.01 -> 0.001" {
		t.Fatalf("conflict must return current experiment: %+v", current)
	}

	reopened, err := NewServer(server.cfg, server.database, server.manager, server.catalog, server.workflows, server.checker, server.hub)
	if err != nil {
		t.Fatal(err)
	}
	loaded := do(t, reopened, http.MethodGet, "/api/experiments/"+experimentID+"?project_id="+projectID, nil)
	if loaded.Code != http.StatusOK {
		t.Fatalf("reload experiment: %d %s", loaded.Code, loaded.Body.String())
	}
	payload := decodeBody(t, loaded)
	if payload["review"] != nil {
		t.Fatalf("unexpected field: %+v", payload)
	}
	if payload["notes"] != "lr 0.01 -> 0.001" || payload["workflow"] == nil {
		t.Fatalf("experiment not persisted: %+v", payload)
	}
}

func TestProjectScopeIsolation(t *testing.T) {
	server, database, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	a := createProject(t, server, "A", filepath.Join(root, "code", "A"), filepath.Join(root, "out", "A"))
	b := createProject(t, server, "B", filepath.Join(root, "code", "B"), filepath.Join(root, "out", "B"))
	aID, bID := a["id"].(string), b["id"].(string)
	experiment := createExperiment(t, server, aID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	experimentID := experiment["id"].(string)
	other := createExperiment(t, server, bID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	otherID := other["id"].(string)

	workflowA := experiment["workflow_id"].(string)
	fetched := do(t, server, http.MethodGet, "/api/workflows/"+workflowA+"?project_id="+aID, nil)
	if fetched.Code != http.StatusOK {
		t.Fatalf("project A must read its workflow: %d %s", fetched.Code, fetched.Body.String())
	}
	denied := do(t, server, http.MethodGet, "/api/workflows/"+workflowA+"?project_id="+bID, nil)
	if denied.Code != http.StatusNotFound {
		t.Fatalf("project B must not read A workflow: %d %s", denied.Code, denied.Body.String())
	}

	queued := do(t, server, http.MethodPost, "/api/experiments/"+experimentID+"/runs?project_id="+aID, []byte(`{}`))
	if queued.Code != http.StatusAccepted {
		t.Fatalf("queue experiment run: %d %s", queued.Code, queued.Body.String())
	}
	run := decodeBody(t, queued)
	runID := run["id"].(string)
	projectOut := filepath.Join(root, "out", "A", experimentID, runID)
	if run["output_dir"] != projectOut {
		t.Fatalf("run output_dir = %v, want %s", run["output_dir"], projectOut)
	}
	runConfig := run["config"].(map[string]any)
	if runConfig["project_id"] != aID || runConfig["experiment_id"] != experimentID {
		t.Fatalf("run config missing scope: %+v", runConfig)
	}
	if _, err := os.Stat(filepath.Join(projectOut, "workflow.json")); err != nil {
		t.Fatalf("frozen workflow missing: %v", err)
	}
	stored, err := database.GetRun(t.Context(), runID)
	if err != nil || stored.ProjectID != aID || stored.ExperimentID != experimentID {
		t.Fatalf("stored run scope: %+v, %v", stored, err)
	}

	for _, path := range []string{
		"/api/runs/" + runID,
		"/api/runs/" + runID + "/stream",
		"/api/runs/" + runID + "/metrics",
		"/api/runs/" + runID + "/artifacts",
		"/api/runs/" + runID + "/events",
	} {
		separator := "?"
		if strings.Contains(path, "?") {
			separator = "&"
		}
		if response := do(t, server, http.MethodGet, path+separator+"project_id="+bID, nil); response.Code != http.StatusNotFound {
			t.Fatalf("%s must be hidden from B: %d %s", path, response.Code, response.Body.String())
		}
		if response := do(t, server, http.MethodGet, path, nil); response.Code != http.StatusNotFound {
			t.Fatalf("%s must not leak into the default project: %d %s", path, response.Code, response.Body.String())
		}
	}
	if response := do(t, server, http.MethodGet, "/api/runs/"+runID+"?project_id="+aID, nil); response.Code != http.StatusOK {
		t.Fatalf("project A must read its run: %d %s", response.Code, response.Body.String())
	}

	experimentsA := do(t, server, http.MethodGet, "/api/projects/"+aID+"/experiments", nil)
	if !strings.Contains(experimentsA.Body.String(), "Baseline") || strings.Contains(experimentsA.Body.String(), otherID) {
		t.Fatalf("experiment list must be project-scoped: %s", experimentsA.Body.String())
	}
	if response := do(t, server, http.MethodGet, "/api/experiments/"+experimentID+"?project_id="+bID, nil); response.Code != http.StatusNotFound {
		t.Fatalf("B must not read A experiment: %d", response.Code)
	}
	if response := do(t, server, http.MethodGet, "/api/runs?project_id="+bID, nil); strings.Contains(response.Body.String(), runID) {
		t.Fatalf("B run list leaked A run: %s", response.Body.String())
	}
}

// E05: 文本视图, 二进制只返回元数据, 长路径可读, 越界路径被拒.
func TestProjectFileViews(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	projectRoot := filepath.Join(root, "code", "A")
	project := createProject(t, server, "A", projectRoot, filepath.Join(root, "out", "A"))
	projectID := project["id"].(string)
	writeFile(t, filepath.Join(projectRoot, "scripts", "train.py"), "from xdl.config import setup_from_yaml\n")
	writeFile(t, filepath.Join(projectRoot, "configs", "base.yaml"), "trainer:\n  max_epochs: 1\n")
	writeFile(t, filepath.Join(projectRoot, "configs", "graph.json"), `{"version":1}`)
	longRelative := filepath.Join("scripts", strings.Repeat("very-long-", 12)+"module.py")
	writeFile(t, filepath.Join(projectRoot, longRelative), "print('long')\n")
	weights := filepath.Join(projectRoot, "weights", "model.pt")
	writeFile(t, weights, "\x00\x01binary")

	tree := do(t, server, http.MethodGet, "/api/projects/"+projectID+"/files", nil)
	if tree.Code != http.StatusOK || !strings.Contains(tree.Body.String(), "scripts/train.py") {
		t.Fatalf("file tree: %d %s", tree.Code, tree.Body.String())
	}
	for _, tc := range []struct{ path, kind, content string }{
		{"scripts/train.py", "text", "setup_from_yaml"},
		{"configs/base.yaml", "text", "max_epochs"},
		{"configs/graph.json", "text", "version"},
		{filepath.ToSlash(longRelative), "text", "long"},
		{"weights/model.pt", "binary", ""},
	} {
		response := do(t, server, http.MethodGet, "/api/projects/"+projectID+"/files?content=1&path="+url.QueryEscape(tc.path), nil)
		if response.Code != http.StatusOK {
			t.Fatalf("%s: %d %s", tc.path, response.Code, response.Body.String())
		}
		payload := decodeBody(t, response)
		if payload["kind"] != tc.kind {
			t.Fatalf("%s kind = %v", tc.path, payload["kind"])
		}
		if tc.kind == "binary" {
			if _, exists := payload["text"]; exists {
				t.Fatalf("binary file must not be read as text: %+v", payload)
			}
			if payload["size"] == float64(0) {
				t.Fatalf("binary metadata missing size: %+v", payload)
			}
		} else if !strings.Contains(payload["text"].(string), tc.content) {
			t.Fatalf("%s text = %v", tc.path, payload["text"])
		}
	}
	traversal := do(t, server, http.MethodGet, "/api/projects/"+projectID+"/files?content=1&path=../../etc/passwd", nil)
	if traversal.Code != http.StatusBadRequest {
		t.Fatalf("path traversal must be rejected: %d %s", traversal.Code, traversal.Body.String())
	}
}

// E03/复制: 新实验不继承运行归属, 工作流快照独立.
func TestCopyExperimentDoesNotInheritRuns(t *testing.T) {
	server, database, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	project := createProject(t, server, "A", filepath.Join(root, "code", "A"), filepath.Join(root, "out", "A"))
	projectID := project["id"].(string)
	experiment := createExperiment(t, server, projectID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	experimentID := experiment["id"].(string)
	queued := do(t, server, http.MethodPost, "/api/experiments/"+experimentID+"/runs?project_id="+projectID, []byte(`{}`))
	if queued.Code != http.StatusAccepted {
		t.Fatalf("queue: %d %s", queued.Code, queued.Body.String())
	}

	copied := do(t, server, http.MethodPost, "/api/experiments/"+experimentID+"/copy?project_id="+projectID, []byte(`{"name":"Baseline v2"}`))
	if copied.Code != http.StatusCreated {
		t.Fatalf("copy experiment: %d %s", copied.Code, copied.Body.String())
	}
	payload := decodeBody(t, copied)
	if payload["id"] == experimentID || payload["workflow_id"] == experiment["workflow_id"] || payload["revision"] != float64(1) {
		t.Fatalf("unexpected copy: %+v", payload)
	}
	runs, err := database.ListRunsByProject(t.Context(), projectID, payload["id"].(string), 10)
	if err != nil || len(runs) != 0 {
		t.Fatalf("copy must not inherit runs: %+v, %v", runs, err)
	}
	if _, err := os.Stat(filepath.Join(root, "code", "A", "experiments", payload["id"].(string), "workflow.json")); err != nil {
		t.Fatalf("copy workflow file missing: %v", err)
	}
}

func fileDigest(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func mustReadFile(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

var _ = store.DefaultProjectID

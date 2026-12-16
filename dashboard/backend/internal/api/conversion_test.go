package api

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

const v2SingleOptimizer = `{
  "version": 1,
  "node_graph_version": 2,
  "name": "diff target",
  "execution_profile": "schema-v1",
  "nodes": [{
    "id": "optimizer",
    "type": "optim.construct",
    "version": 1,
    "implementation": {"kind": "builtin", "target": "torch.optim:Adam"},
    "fields": {"lr": {"source": "literal", "value": 0.01}},
    "mode": "active"
  }],
  "edges": [],
  "settings": {"launcher": "none", "devices": [], "runtime": {"seed": 42}}
}`

func TestApplyChangesRequiresMatchingSourceAndBeforeValues(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	// 使用真实节点目录, 让 atomic 节点通过结构校验.
	repoRoot, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	nodes, err := workflow.LoadCatalog(filepath.Join(repoRoot, "xdl", "workflow", "node_catalog.json"))
	if err != nil {
		t.Skipf("real workflow catalog unavailable: %v", err)
	}
	server.workflows = nodes
	project := createProject(t, server, "A", filepath.Join(root, "code", "A"), filepath.Join(root, "out", "A"))
	projectID := project["id"].(string)
	experiment := createExperiment(t, server, projectID, "Baseline", "", []byte(v2SingleOptimizer))
	experimentID := experiment["id"].(string)
	source := filepath.Join(root, "code", "A", "generated", "train.py")
	writeFile(t, source, "opt = Adam(model.parameters(), lr=0.01)\n")
	sum := sha256.Sum256([]byte("opt = Adam(model.parameters(), lr=0.01)\n"))
	sourceHash := hex.EncodeToString(sum[:])

	apply := func(expected int, before, after any, sha string) *httptestResponse {
		body, _ := json.Marshal(map[string]any{
			"expected_revision": expected,
			"source_path":       "generated/train.py",
			"source_sha256":     sha,
			"changes": []map[string]any{{
				"node_id": "optimizer", "field": "lr", "before": before, "after": after,
			}},
		})
		response := do(t, server, http.MethodPost, "/api/experiments/"+experimentID+"/apply-changes?project_id="+projectID, body)
		return &httptestResponse{code: response.Code, body: response.Body.Bytes()}
	}

	staleSource := apply(1, 0.01, 0.001, "deadbeef")
	if staleSource.code != http.StatusConflict {
		t.Fatalf("external source change must conflict: %d %s", staleSource.code, staleSource.body)
	}
	applied := apply(1, 0.01, 0.001, sourceHash)
	if applied.code != http.StatusOK {
		t.Fatalf("apply changes: %d %s", applied.code, applied.body)
	}
	loaded := decodeBody(t, do(t, server, http.MethodGet, "/api/experiments/"+experimentID+"?project_id="+projectID, nil))
	if loaded["revision"] != float64(2) {
		t.Fatalf("revision = %v", loaded["revision"])
	}
	snapshot := loaded["workflow"].(map[string]any)
	node := snapshot["nodes"].([]any)[0].(map[string]any)
	fields := node["fields"].(map[string]any)
	if fields["lr"].(map[string]any)["value"] != 0.001 {
		t.Fatalf("lr not applied: %+v", fields)
	}

	staleField := apply(2, 0.01, 0.002, sourceHash)
	if staleField.code != http.StatusConflict {
		t.Fatalf("stale before value must conflict: %d %s", staleField.code, staleField.body)
	}
	if loaded := decodeBody(t, do(t, server, http.MethodGet, "/api/experiments/"+experimentID+"?project_id="+projectID, nil)); loaded["revision"] != float64(2) {
		t.Fatalf("conflict changed revision: %v", loaded["revision"])
	}
}

type httptestResponse struct {
	code int
	body []byte
}

// 项目内的符号链接不能成为读取项目外文件的跳板.
func TestProjectFileSymlinkEscapeRejected(t *testing.T) {
	server, _, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	repoRoot, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	nodes, err := workflow.LoadCatalog(filepath.Join(repoRoot, "xdl", "workflow", "node_catalog.json"))
	if err != nil {
		t.Fatal(err)
	}
	server.workflows = nodes
	projectRoot := filepath.Join(root, "code", "A")
	project := createProject(t, server, "A", projectRoot, filepath.Join(root, "out", "A"))
	projectID := project["id"].(string)
	experiment := createExperiment(t, server, projectID, "Baseline", "", []byte(v2SingleOptimizer))
	experimentID := experiment["id"].(string)

	externalDir := t.TempDir()
	externalScript := filepath.Join(externalDir, "evil.py")
	writeFile(t, externalScript, "from torch.optim import Adam\nopt = Adam([], lr=0.5)\n")
	if err := os.MkdirAll(filepath.Join(projectRoot, "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(projectRoot, "generated"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(externalScript, filepath.Join(projectRoot, "scripts", "evil.py")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(externalScript, filepath.Join(projectRoot, "generated", "train.py")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(externalDir, filepath.Join(projectRoot, "linked-dir")); err != nil {
		t.Fatal(err)
	}

	for _, path := range []string{"scripts/evil.py", "linked-dir/evil.py"} {
		response := do(t, server, http.MethodPost, "/api/scripts/analyze?project_id="+projectID, jsonBody(t, map[string]any{"path": path}))
		if response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), "path_not_allowed") {
			t.Fatalf("%s must be rejected before the worker: %d %s", path, response.Code, response.Body.String())
		}
	}

	externalData, err := os.ReadFile(externalScript)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(externalData)
	body := jsonBody(t, map[string]any{
		"expected_revision": 1,
		"source_path":       "generated/train.py",
		"source_sha256":     hex.EncodeToString(sum[:]),
		"changes": []map[string]any{{
			"node_id": "optimizer", "field": "lr", "before": 0.01, "after": 0.001,
		}},
	})
	response := do(t, server, http.MethodPost, "/api/experiments/"+experimentID+"/apply-changes?project_id="+projectID, body)
	if response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), "path_not_allowed") {
		t.Fatalf("apply-changes must reject external symlink: %d %s", response.Code, response.Body.String())
	}
	loaded := decodeBody(t, do(t, server, http.MethodGet, "/api/experiments/"+experimentID+"?project_id="+projectID, nil))
	if loaded["revision"] != float64(1) || loaded["workflow_id"] != experiment["workflow_id"] {
		t.Fatalf("rejected diff must not modify the experiment: %+v", loaded)
	}
}

package api

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunReportsDiscoveryAndRead(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "reports")
	root := run.OutputDir
	writeFile(t, filepath.Join(root, "reports", "evaluation.md"), "# Evaluation\n\naccuracy 0.9\n")
	writeFile(t, filepath.Join(root, "reports", "METRICS.JSON"), `{"accuracy":0.9}`)
	writeFile(t, filepath.Join(root, "reports", "notes.txt"), "skip")
	writeFile(t, filepath.Join(root, "reports", "empty.md"), "")
	writeFile(t, filepath.Join(root, "reports", "nested", "deep.md"), "# nested")
	writeFile(t, filepath.Join(root, "train.log"), "log")
	writeFile(t, filepath.Join(root, "eval.md"), "# outside")

	response := do(t, server, http.MethodGet, "/api/runs/reports/artifacts", nil)
	if response.Code != http.StatusOK {
		t.Fatalf("artifacts: %d %s", response.Code, response.Body.String())
	}
	var listed struct{ Artifacts []artifactResponse }
	if err := json.Unmarshal(response.Body.Bytes(), &listed); err != nil {
		t.Fatal(err)
	}
	if len(listed.Artifacts) != 2 {
		t.Fatalf("expected md and json reports: %+v", listed.Artifacts)
	}
	for _, item := range listed.Artifacts {
		switch item.Path {
		case "reports/evaluation.md":
			if item.Kind != "report" || item.Metadata["format"] != "markdown" || item.URL != "/api/runs/reports/report/reports/evaluation.md" || item.SizeBytes == nil || *item.SizeBytes == 0 {
				t.Fatalf("invalid markdown artifact: %+v", item)
			}
		case "reports/METRICS.JSON":
			if item.Kind != "report" || item.Metadata["format"] != "json" || item.URL != "/api/runs/reports/report/reports/METRICS.JSON" {
				t.Fatalf("invalid json artifact: %+v", item)
			}
		default:
			t.Fatalf("unexpected artifact: %+v", item)
		}
	}
	for _, name := range []string{"tests/notes.txt", "tests/dot.log", "tests/missing.md", "tests/deep.md"} {
		relative := strings.TrimPrefix(name, "tests/")
		if response := do(t, server, http.MethodGet, "/api/runs/reports/report/reports/"+relative, nil); response.Code != http.StatusNotFound && response.Code != http.StatusForbidden {
			t.Fatalf("unexpected status for %q: %d %s", relative, response.Code, response.Body.String())
		}
	}

	read := do(t, server, http.MethodGet, "/api/runs/reports/report/reports/evaluation.md", nil)
	if read.Code != http.StatusOK {
		t.Fatalf("read report: %d %s", read.Code, read.Body.String())
	}
	var payload reportResponse
	if err := json.Unmarshal(read.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if payload.Path != "reports/evaluation.md" || payload.Format != "markdown" || payload.Content != "# Evaluation\n\naccuracy 0.9\n" || payload.SizeBytes != int64(len(payload.Content)) || payload.ModifiedAt == "" {
		t.Fatalf("invalid report payload: %+v", payload)
	}
	readJSON := do(t, server, http.MethodGet, "/api/runs/reports/report/reports/METRICS.JSON", nil)
	if readJSON.Code != http.StatusOK || !strings.Contains(readJSON.Body.String(), `"format":"json"`) {
		t.Fatalf("read json report: %d %s", readJSON.Code, readJSON.Body.String())
	}
}

func TestRunReportRejectsUnsupportedAndUnsafeFiles(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "reports-bad")
	other := fixtureRun(t, db, "reports-neighbor")
	writeFile(t, filepath.Join(run.OutputDir, "reports", "notes.txt"), "not a report")
	writeFile(t, filepath.Join(run.OutputDir, "reports", "empty.md"), "")
	writeFile(t, filepath.Join(run.OutputDir, "reports", "deep", "nested.md"), "# nested")
	writeFile(t, filepath.Join(run.OutputDir, "reports", "too-big.md"), strings.Repeat("a", (1<<20)+1))
	writeFile(t, filepath.Join(run.OutputDir, "reports", "invalid.md"), string([]byte{0xff, 0xfe}))
	writeFile(t, filepath.Join(other.OutputDir, "reports", "foreign.md"), "# foreign")
	if err := os.Symlink(filepath.Join(other.OutputDir, "reports"), filepath.Join(run.OutputDir, "reports", "linked")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(other.OutputDir, "reports", "foreign.md"), filepath.Join(run.OutputDir, "reports", "linked.md")); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		path string
		code int
		err  string
	}{
		{"/api/runs/reports-bad/report/reports/notes.txt", http.StatusForbidden, "report_type_denied"},
		{"/api/runs/reports-bad/report/reports/empty.md", http.StatusForbidden, "report_type_denied"},
		{"/api/runs/reports-bad/report/reports/linked.md", http.StatusForbidden, "report_type_denied"},
		{"/api/runs/reports-bad/report/reports/deep/nested.md", http.StatusBadRequest, "invalid_report_path"},
		{"/api/runs/reports-bad/report/reports/../../reports-neighbor/reports/foreign.md", http.StatusBadRequest, "invalid_report_path"},
		{"/api/runs/reports-bad/report/reports/%2e%2e/%2e%2e/reports-neighbor/reports/foreign.md", http.StatusBadRequest, "invalid_report_path"},
		{"/api/runs/reports-bad/report/reports/too-big.md", http.StatusRequestEntityTooLarge, "report_too_large"},
		{"/api/runs/reports-bad/report/reports/invalid.md", http.StatusUnprocessableEntity, "report_not_utf8"},
		{"/api/runs/reports-bad/report/reports/missing.md", http.StatusNotFound, "report_not_found"},
		{"/api/runs/reports-bad/report/reports/linked/foreign.md", http.StatusBadRequest, "invalid_report_path"},
	} {
		response := do(t, server, http.MethodGet, tc.path, nil)
		if response.Code != tc.code || !strings.Contains(response.Body.String(), tc.err) {
			t.Fatalf("%s: got %d %s, want %d %s", tc.path, response.Code, response.Body.String(), tc.code, tc.err)
		}
	}
	if items := do(t, server, http.MethodGet, "/api/runs/reports-bad/artifacts", nil); strings.Contains(items.Body.String(), "foreign") {
		t.Fatalf("invalid report indexed: %s", items.Body.String())
	}
}

func TestRunReportsProjectScope(t *testing.T) {
	server, database, cfg := newTestServer(t, &fakeChecker{})
	root := filepath.Dir(cfg.ProjectRoot)
	a := createProject(t, server, "A", filepath.Join(root, "code", "A"), filepath.Join(root, "out", "A"))
	b := createProject(t, server, "B", filepath.Join(root, "code", "B"), filepath.Join(root, "out", "B"))
	aID, bID := a["id"].(string), b["id"].(string)
	expA := createExperiment(t, server, aID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	expB := createExperiment(t, server, bID, "Baseline", "", fixtureSnapshot(t, "synthetic-cpu-demo.json"))
	queued := do(t, server, http.MethodPost, "/api/experiments/"+expA["id"].(string)+"/runs?project_id="+aID, []byte(`{}`))
	if queued.Code != http.StatusAccepted {
		t.Fatalf("queue: %d %s", queued.Code, queued.Body.String())
	}
	aRun := decodeBody(t, queued)["id"].(string)
	_ = expB
	stored, err := database.GetRun(t.Context(), aRun)
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(stored.OutputDir, "reports", "eval.md"), "# A")
	ok := do(t, server, http.MethodGet, "/api/runs/"+aRun+"/report/reports/eval.md?project_id="+aID, nil)
	if ok.Code != http.StatusOK {
		t.Fatalf("own project: %d %s", ok.Code, ok.Body.String())
	}
	denied := do(t, server, http.MethodGet, "/api/runs/"+aRun+"/report/reports/eval.md?project_id="+bID, nil)
	if denied.Code != http.StatusNotFound {
		t.Fatalf("foreign project read allowed: %d %s", denied.Code, denied.Body.String())
	}
}

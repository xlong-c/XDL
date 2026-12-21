package api

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestRunArtifactReady(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "preview")
	list := func() []artifactResponse {
		t.Helper()
		response := do(t, server, http.MethodGet, "/api/runs/preview/artifacts", nil)
		var result struct{ Artifacts []artifactResponse }
		if response.Code != 200 || json.Unmarshal(response.Body.Bytes(), &result) != nil {
			t.Fatalf("artifact list: %d %s", response.Code, response.Body.String())
		}
		return result.Artifacts
	}
	path := filepath.Join(run.OutputDir, "previews", "sample.png")
	writeFile(t, path+".tmp", "fixture bytes")
	if items := list(); len(items) != 0 {
		t.Fatalf("temporary file indexed: %+v", items)
	}
	if err := os.Rename(path+".tmp", path); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := db.RecordArtifact(t.Context(), store.Artifact{RunID: run.ID, Kind: "preview", RelativePath: "previews/sample.png", CreatedAt: time.Now(), Metadata: map[string]any{"sample_id": "sample", "global_step": 32, "epoch": 1}}); err != nil {
			t.Fatal(err)
		}
	}
	writeFile(t, filepath.Join(run.OutputDir, "checkpoints", "epoch_1", "checkpoint.pt"), "legacy checkpoint")
	writeFile(t, filepath.Join(run.OutputDir, "old.webp"), "legacy image")
	items := list()
	if len(items) != 3 {
		t.Fatalf("expected one preview, one checkpoint, and one legacy image: %+v", items)
	}
	for _, item := range items {
		switch item.Path {
		case "previews/sample.png":
			if item.Kind != "preview" || item.Metadata["sample_id"] != "sample" || item.Metadata["global_step"] != float64(32) || item.Metadata["epoch"] != float64(1) || item.SizeBytes == nil || *item.SizeBytes == 0 {
				t.Fatalf("scan removed event metadata: %+v", item)
			}
		case "old.webp":
			if item.Kind != "image" || item.Metadata["global_step"] != nil || item.URL == "" {
				t.Fatalf("invalid legacy fallback: %+v", item)
			}
		case "checkpoints/epoch_1":
			if item.Kind != "checkpoint" || item.URL != "" || item.SizeBytes == nil || *item.SizeBytes == 0 {
				t.Fatalf("invalid checkpoint: %+v", item)
			}
		default:
			t.Fatalf("unexpected artifact: %+v", item)
		}
	}
}

func TestRunArtifactPreviewScope(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "scoped")
	other := fixtureRun(t, db, "neighbor")
	writeFile(t, filepath.Join(run.OutputDir, "with space.png"), "local image")
	writeFile(t, filepath.Join(other.OutputDir, "foreign.png"), "foreign image")
	writeFile(t, filepath.Join(run.OutputDir, "train.log"), "log")
	if err := os.Symlink(other.OutputDir, filepath.Join(run.OutputDir, "other")); err != nil {
		t.Fatal(err)
	}
	accepted := do(t, server, http.MethodGet, artifactURL(run.ID, "with space.png"), nil)
	if accepted.Code != 200 || accepted.Body.String() != "local image" || accepted.Header().Get("Content-Type") != "image/png" {
		t.Fatalf("read local file: %d %s", accepted.Code, accepted.Body.String())
	}
	for _, name := range []string{"foreign.png", "other/foreign.png", "train.log", "with%20space.png.tmp"} {
		if response := do(t, server, http.MethodGet, "/api/runs/scoped/artifact/"+name, nil); response.Code < 400 {
			t.Fatalf("invalid image was served: %q %d", name, response.Code)
		}
	}
}

func TestArtifactRefreshPreservesRecordedCheckpoint(t *testing.T) {
	for _, tc := range []struct {
		name, relative string
		images         int
	}{
		{"image_limit", "checkpoints/epoch_1", 1001},
		{"custom_directory", "saved-models/epoch_1", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server, db, _ := newTestServer(t, nil)
			run := fixtureRun(t, db, "recorded-checkpoint")
			checkpoint := filepath.Join(run.OutputDir, filepath.FromSlash(tc.relative))
			writeFile(t, filepath.Join(checkpoint, "checkpoint.pt"), "checkpoint contents")
			writeFile(t, filepath.Join(checkpoint, "training-progress.json"), `{"global_step":4,"total_train_steps":8}`)
			seedPreviewImages(t, run.OutputDir, tc.images)
			if err := db.SetCheckpointPath(t.Context(), run.ID, checkpoint); err != nil {
				t.Fatal(err)
			}
			for range 2 {
				items := assertRecordedCheckpoint(t, server, run.ID, checkpoint, tc.relative)
				if got, want := len(items), min(tc.images, 1000)+1; got != want {
					t.Fatalf("artifact count = %d, want %d", got, want)
				}
			}
		})
	}
}

func TestArtifactRefreshRetainsNewerWorkerPath(t *testing.T) {
	_, db, _ := newTestServer(t, nil)
	stale := fixtureRun(t, db, "worker-update")
	fallback := filepath.Join(stale.OutputDir, "checkpoints", "epoch_1")
	checkpoint := filepath.Join(stale.OutputDir, "custom", "paused")
	writeFile(t, filepath.Join(fallback, "checkpoint.pt"), "older checkpoint")
	writeFile(t, filepath.Join(checkpoint, "checkpoint.pt"), "worker checkpoint")
	if err := db.SetCheckpointPath(t.Context(), stale.ID, checkpoint); err != nil {
		t.Fatal(err)
	}
	if err := indexRunArtifacts(t.Context(), db, stale); err != nil {
		t.Fatal(err)
	}
	run, err := db.GetRun(t.Context(), stale.ID)
	if err != nil || run.CheckpointPath != checkpoint {
		t.Fatalf("refresh overwrote worker checkpoint: %q, %v", run.CheckpointPath, err)
	}
}

func TestArtifactRefreshIgnoresCheckpointOutsideRun(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "checkpoint-scope")
	outside := t.TempDir()
	writeFile(t, filepath.Join(outside, "epoch_1", "checkpoint.pt"), "foreign checkpoint")
	linked := filepath.Join(run.OutputDir, "checkpoints")
	if err := os.Symlink(outside, linked); err != nil {
		t.Fatal(err)
	}
	if err := db.SetCheckpointPath(t.Context(), run.ID, filepath.Join(linked, "epoch_1")); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodGet, "/api/runs/"+run.ID+"/artifacts", nil)
	var indexed struct {
		Artifacts      []artifactResponse `json:"artifacts"`
		CheckpointPath string             `json:"checkpoint_path"`
	}
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &indexed) != nil || indexed.CheckpointPath != "" || len(indexed.Artifacts) != 0 {
		t.Fatalf("checkpoint outside run was not ignored: %d %s", response.Code, response.Body.String())
	}
}

func seedPreviewImages(t *testing.T, root string, count int) {
	t.Helper()
	for i := range count {
		writeFile(t, filepath.Join(root, fmt.Sprintf("a%04d.png", i)), "preview bytes")
	}
}

func assertRecordedCheckpoint(t *testing.T, server *Server, runID, checkpoint, relative string) []artifactResponse {
	t.Helper()
	runPath := "/api/runs/" + runID
	response := do(t, server, http.MethodGet, runPath+"/artifacts", nil)
	var indexed struct {
		Artifacts      []artifactResponse `json:"artifacts"`
		CheckpointPath string             `json:"checkpoint_path"`
	}
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &indexed) != nil {
		t.Fatalf("read artifacts: %d %s", response.Code, response.Body.String())
	}
	if indexed.CheckpointPath != checkpoint {
		t.Fatalf("artifact checkpoint_path = %q, want %q", indexed.CheckpointPath, checkpoint)
	}
	run := decodeBody(t, do(t, server, http.MethodGet, runPath, nil))
	if run["checkpoint_path"] != checkpoint {
		t.Fatalf("run checkpoint_path = %v, want %q", run["checkpoint_path"], checkpoint)
	}
	for _, item := range indexed.Artifacts {
		if item.Path == relative && item.Kind == "checkpoint" && item.ResumeAllowed != nil && *item.ResumeAllowed && item.SizeBytes != nil && *item.SizeBytes > 0 {
			return indexed.Artifacts
		}
	}
	t.Fatalf("missing resumable checkpoint %q in %d artifacts", relative, len(indexed.Artifacts))
	return nil
}

package api

import (
	"encoding/json"
	"errors"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func checkpointDeleteRequest(target string) *http.Request {
	request := httptest.NewRequest(http.MethodDelete, "http://localhost:8765"+target, nil)
	request.RemoteAddr = "127.0.0.1:12345"
	request.Header.Set("Origin", "http://localhost:8765")
	return request
}

func TestCheckpointDeleteOrigin(t *testing.T) {
	for _, tc := range []struct {
		name, listen, remote, host, origin string
		allow                              bool
	}{
		{"valid", "127.0.0.1:8765", "127.0.0.1:1", "localhost:8765", "http://localhost:8765", true},
		{"ipv6", "[::1]:8765", "[::1]:1", "[::1]:8765", "http://[::1]:8765", true},
		{"forwarded-local-port", "127.0.0.1:8765", "127.0.0.1:1", "localhost:9000", "http://localhost:9000", true},
		{"non-loopback-listen", "0.0.0.0:8765", "127.0.0.1:1", "localhost:8765", "http://localhost:8765", false},
		{"non-loopback-peer", "127.0.0.1:8765", "192.0.2.1:1", "localhost:8765", "http://localhost:8765", false},
		{"dns-rebind", "127.0.0.1:8765", "127.0.0.1:1", "example.test:8765", "http://example.test:8765", false},
		{"cross-port", "127.0.0.1:8765", "127.0.0.1:1", "localhost:8765", "http://localhost:9000", false},
		{"cross-scheme", "127.0.0.1:8765", "127.0.0.1:1", "localhost:8765", "https://localhost:8765", false},
		{"cross-loopback-name", "127.0.0.1:8765", "127.0.0.1:1", "localhost:8765", "http://127.0.0.1:8765", false},
		{"header-missing", "127.0.0.1:8765", "127.0.0.1:1", "localhost:8765", "", false},
		{"url-with-path", "127.0.0.1:8765", "127.0.0.1:1", "localhost:8765", "http://localhost:8765/", false},
		{"userinfo", "127.0.0.1:8765", "127.0.0.1:1", "localhost:8765", "http://x@localhost:8765", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			request := checkpointDeleteRequest("/")
			request.RemoteAddr, request.Host = tc.remote, tc.host
			request.Header.Del("Origin")
			if tc.origin != "" {
				request.Header.Set("Origin", tc.origin)
			}
			if got := allowCheckpointDelete(request, tc.listen); got != tc.allow {
				t.Fatalf("accepted = %t, want %t", got, tc.allow)
			}
		})
	}
	request := checkpointDeleteRequest("/")
	request.Header.Add("Origin", "http://localhost:8765")
	if allowCheckpointDelete(request, "127.0.0.1:8765") {
		t.Fatal("accepted duplicate Origin headers")
	}
}

func TestCheckpointDeleteFilesystem(t *testing.T) {
	work := t.TempDir()
	root, err := openPlainRoot(work)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	for _, invalid := range []string{"", "../file", "path/../file", "./file", "path//file", "path/file/", "/file", `path\file`, "file:stream", "checkpoints/.dashboard-checkpoint-delete-abc/artifact"} {
		if validCheckpointDeletePath(invalid) {
			t.Errorf("accepted invalid path %q", invalid)
		}
	}
	for _, tc := range []struct {
		name  string
		files []string
		allow bool
	}{
		{"pt", []string{"checkpoint.pt", "training-progress.json"}, true},
		{"safetensors", []string{"model.safetensors", "meta.pt"}, true},
		{"accelerator", []string{"model.safetensors", "optimizer.bin"}, false},
		{"unknown", []string{"checkpoint.pt", "notes.txt"}, false},
		{"nested", []string{"checkpoint.pt", "extra/file"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, name := range tc.files {
				writeFile(t, filepath.Join(work, tc.name, filepath.FromSlash(name)), name)
			}
			info, files, err := planCheckpointFiles(root, tc.name)
			if !tc.allow {
				if !errors.Is(err, errDeleteLayout) {
					t.Fatalf("plan without supported layout: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			staged := tc.name + "-staged"
			if err := root.Rename(tc.name, staged); err != nil {
				t.Fatal(err)
			}
			if err := purgeStagedCheckpoint(root, staged, info, files); err != nil {
				t.Fatal(err)
			}
			if _, err := root.Lstat(staged); !errors.Is(err, fs.ErrNotExist) {
				t.Fatalf("staged checkpoint still exists: %v", err)
			}
		})
	}
	foreign := t.TempDir()
	writeFile(t, filepath.Join(foreign, "checkpoint.pt"), "keep")
	if err := os.Symlink(foreign, filepath.Join(work, "outside")); err != nil {
		t.Logf("symlink test unavailable: %v", err)
		return
	}
	if _, err := checkpointParent(root, "outside/checkpoint.pt"); !errors.Is(err, errDeleteLayout) {
		t.Fatalf("linked path was not rejected: %v", err)
	}
	if _, err := openPlainRoot(filepath.Join(work, "outside")); !errors.Is(err, errDeleteLayout) {
		t.Fatalf("linked output root was not rejected: %v", err)
	}
}

func TestCheckpointDeleteAuditAndQueueProtection(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	parent := fixtureRun(t, db, "delete-parent")
	relative := "checkpoints/epoch 1"
	file := filepath.Join(parent.OutputDir, filepath.FromSlash(relative), "checkpoint.pt")
	writeFile(t, file, "weights")
	writeFile(t, filepath.Join(parent.OutputDir, "checkpoints", "epoch_2", "checkpoint.pt"), "other weights")
	if err := db.SetCheckpointPath(t.Context(), parent.ID, filepath.Dir(file)); err != nil {
		t.Fatal(err)
	}
	target := artifactURL(parent.ID, relative)
	remove := func(status int) *httptest.ResponseRecorder {
		t.Helper()
		response := httptest.NewRecorder()
		server.ServeHTTP(response, checkpointDeleteRequest(target))
		if response.Code != status {
			t.Fatalf("DELETE %s status=%d, want %d: %s", target, response.Code, status, response.Body.String())
		}
		if status >= 400 && decodeBody(t, response)["issues"] == nil {
			t.Fatalf("missing deletion issues: %s", response.Body.String())
		}
		return response
	}
	remove(http.StatusConflict)
	if err := db.UpdateRunStatus(t.Context(), parent.ID, store.StatusStopped, ""); err != nil {
		t.Fatal(err)
	}
	remove(http.StatusNotFound)
	if response := do(t, server, http.MethodGet, "/api/runs/"+parent.ID+"/artifacts", nil); response.Code != http.StatusOK {
		t.Fatal(response.Body.String())
	}
	child := store.Run{ID: "delete-child", ParentRunID: parent.ID, Status: store.StatusQueued, OutputDir: t.TempDir(),
		CheckpointPath: filepath.Dir(file), ConfigJSON: map[string]any{"resume_checkpoint": filepath.Dir(file)}, SubmittedAt: time.Now(), UpdatedAt: time.Now()}
	if err := db.InsertRun(t.Context(), child); err != nil {
		t.Fatal(err)
	}
	for _, state := range []string{store.StatusQueued, store.StatusValidating, store.StatusStarting, store.StatusRunning} {
		if err := db.UpdateRunStatus(t.Context(), child.ID, state, ""); err != nil {
			t.Fatal(err)
		}
		remove(http.StatusConflict)
		if _, err := os.Stat(file); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.UpdateRunStatus(t.Context(), child.ID, store.StatusFailed, ""); err != nil {
		t.Fatal(err)
	}
	if payload := decodeBody(t, remove(http.StatusOK)); payload["disk_cleanup_complete"] != true {
		t.Fatalf("deletion did not complete: %v", payload)
	}
	if _, err := os.Stat(file); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("checkpoint still exists: %v", err)
	}
	logged, err := db.ListEvents(t.Context(), parent.ID, 0, 100)
	if err != nil || len(logged) != 1 || logged[0].Type != "artifact_deleted" || !logged[0].Reliable || logged[0].Payload["path"] != relative {
		t.Fatalf("audit events = %+v, error: %v", logged, err)
	}
	response := do(t, server, http.MethodGet, "/api/runs/"+parent.ID+"/artifacts", nil)
	var list struct {
		Artifacts []artifactResponse `json:"artifacts"`
		Total     int                `json:"total_size_bytes"`
		Selected  string             `json:"checkpoint_path"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &list); err != nil || len(list.Artifacts) != 1 || list.Artifacts[0].Path != "checkpoints/epoch_2" || list.Total != len("other weights") || list.Selected == "" {
		t.Fatalf("refresh: %d %s; %v", response.Code, response.Body.String(), err)
	}
}

func TestCheckpointDeleteUnknownSize(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "unknown-size")
	writeFile(t, filepath.Join(run.OutputDir, "legacy-weights"), "abc")
	if err := db.RecordArtifact(t.Context(), store.Artifact{RunID: run.ID, Kind: "checkpoint", RelativePath: "legacy-weights", CreatedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodGet, "/api/runs/"+run.ID+"/artifacts", nil)
	payload := decodeBody(t, response)
	if response.Code != http.StatusOK || payload["total_size_bytes"] != float64(0) || payload["unknown_size_count"] != float64(1) {
		t.Fatalf("bad unknown size response: %d %v", response.Code, payload)
	}
	item := payload["artifacts"].([]any)[0].(map[string]any)
	if size, exists := item["size_bytes"]; !exists || size != nil {
		t.Fatalf("unknown size not serialized as null: %v", item)
	}
}

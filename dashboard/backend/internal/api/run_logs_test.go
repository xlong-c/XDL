package api

import (
	"context"
	"encoding/json"
	"fmt"
	"mime"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type logFlushRecorder struct {
	*httptest.ResponseRecorder
	onFlush func()
}

func (w logFlushRecorder) Flush() {
	w.ResponseRecorder.Flush()
	w.onFlush()
}

func TestWorkerLogRawScopedStreamingSnapshot(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	ctx := t.Context()
	project := store.Project{ID: "log-project", Name: "Logs", ProjectRoot: t.TempDir(), OutputRoot: t.TempDir()}
	if err := db.InsertProject(ctx, project); err != nil {
		t.Fatal(err)
	}
	for _, run := range []store.Run{{ID: "worker", ProjectID: project.ID}, {ID: "other"}, {ID: "empty", ProjectID: project.ID}} {
		if err := db.InsertRun(ctx, run); err != nil {
			t.Fatal(err)
		}
	}
	var want strings.Builder
	batch := make([]store.Event, 0, 600)
	for i := 0; i < 560; i++ {
		text := fmt.Sprintf("%03d 训练 🚀\t<example>", i)
		if i == 2 {
			text = "multiline\n\x1b[31m原样\x1b[0m"
		}
		fmt.Fprintln(&want, text)
		batch = append(batch, store.Event{RunID: "worker", Type: "log", CreatedAt: time.Unix(int64(560-i), 0), Payload: map[string]any{"message": text}})
		if i%40 == 0 {
			batch = append(batch, store.Event{RunID: "worker", Type: "worker_exit", Payload: map[string]any{"message": "omit non-log"}},
				store.Event{RunID: "other", Type: "log", Payload: map[string]any{"message": "omit other run"}})
		}
	}
	if _, err := db.RecordEventsBatch(ctx, batch, nil); err != nil {
		t.Fatal(err)
	}
	for _, suffix := range []string{"/logs/raw", "/logs/history"} {
		if got := do(t, server, http.MethodGet, "/api/runs/worker"+suffix, nil); got.Code != http.StatusNotFound {
			t.Fatalf("scope failure for %s: %d", suffix, got.Code)
		}
	}
	response := httptest.NewRecorder()
	flushed := 0
	server.ServeHTTP(logFlushRecorder{response, func() {
		flushed++
		if flushed != 1 {
			return
		}
		if got := strings.Count(response.Body.String(), "\n"); got > rawLogBatchSize+1 || got < 1 {
			t.Fatalf("first flush should expose only one batch, got %d lines", got)
		}
		writeCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
		defer cancel()
		if _, err := db.RecordEvent(writeCtx, store.Event{RunID: "worker", Type: "log", Payload: map[string]any{"message": "after watermark"}}); err != nil {
			t.Fatalf("download held the only DB connection across a socket flush: %v", err)
		}
	}}, httptest.NewRequest(http.MethodGet, "/api/runs/worker/logs/raw?project_id="+project.ID, nil))
	if response.Code != http.StatusOK || flushed < 2 || !utf8.Valid(response.Body.Bytes()) || response.Body.String() != want.String() {
		t.Fatalf("unexpected export: code=%d flushes=%d bytes=%d, wanted %d", response.Code, flushed, response.Body.Len(), want.Len())
	}
	if got := response.Header().Get("Content-Type"); got != "text/plain; charset=utf-8" {
		t.Fatalf("content type: %s", got)
	}
	if disposition, params, err := mime.ParseMediaType(response.Header().Get("Content-Disposition")); err != nil || disposition != "attachment" || params["filename"] != "worker-worker.log" {
		t.Fatalf("attachment: %q, %v, %v", disposition, params, err)
	}
	if empty := do(t, server, http.MethodGet, "/api/runs/empty/logs/raw?project_id="+project.ID, nil); empty.Code != http.StatusOK || empty.Body.Len() != 0 {
		t.Fatalf("empty raw log: %d %q", empty.Code, empty.Body.String())
	}
	assertWorkerLogPages(t, server, project.ID)
}

func assertWorkerLogPages(t *testing.T, server *Server, projectID string) {
	t.Helper()
	var previousID int64
	path := "/api/runs/worker/logs/history?project_id=" + projectID
	for i, count := range []int{logHistoryPageSize, 561 - logHistoryPageSize} {
		requestPath := path
		if previousID > 0 {
			requestPath += fmt.Sprintf("&before=%d", previousID)
		}
		got := do(t, server, http.MethodGet, requestPath, nil)
		var response struct {
			Events []eventResponse `json:"events"`
			Before int64           `json:"next_before"`
		}
		if err := json.Unmarshal(got.Body.Bytes(), &response); err != nil || got.Code != http.StatusOK || len(response.Events) != count {
			t.Fatalf("history page %d: code=%d count=%d error=%v", i, got.Code, len(response.Events), err)
		}
		for _, event := range response.Events {
			if event.Type != "log" || event.RunID != "worker" || (previousID > 0 && event.ID >= previousID) {
				t.Fatalf("history page %d: unexpected event %+v after %d", i, event, previousID)
			}
			previousID = event.ID
		}
		if i == 0 && response.Before != previousID || i == 1 && response.Before != 0 {
			t.Fatalf("history page %d: unexpected cursor %d", i, response.Before)
		}
	}
	for _, before := range []string{"0", "-1", "nope", "9223372036854775808"} {
		if got := do(t, server, http.MethodGet, path+"&before="+before, nil); got.Code != http.StatusBadRequest {
			t.Fatalf("invalid cursor %q: %d", before, got.Code)
		}
	}
	if got := do(t, server, http.MethodGet, "/api/runs/worker/events?tail=logs&project_id="+projectID, nil); got.Code != http.StatusOK || len(decodeBody(t, got)["events"].([]any)) != 250 {
		t.Fatalf("tail endpoint changed: %d", got.Code)
	}
}

func TestWorkerLogByteBudgetContinuesAfterOversizedEntry(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	ctx := t.Context()
	const runID = "large-log"
	if err := db.InsertRun(ctx, store.Run{ID: runID}); err != nil {
		t.Fatal(err)
	}
	// This line is small enough for the worker scanner but its JSON payload is
	// over the batch byte budget because control characters require escaping.
	large := strings.Repeat("\x01", 800_000)
	if _, err := db.RecordEventsBatch(ctx, []store.Event{
		{RunID: runID, Type: "log", Payload: map[string]any{"message": "before"}},
		{RunID: runID, Type: "log", Payload: map[string]any{"message": large}},
		{RunID: runID, Type: "log", Payload: map[string]any{"message": "after"}},
	}, nil); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodGet, "/api/runs/large-log/logs/raw", nil)
	if response.Code != http.StatusOK || response.Body.String() != "before\n"+large+"\nafter\n" {
		t.Fatalf("raw oversized entry lost: code=%d bytes=%d", response.Code, response.Body.Len())
	}
	var before int64
	for i, want := range []string{"after", large, "before"} {
		page, more, err := db.RunLogHistory(ctx, runID, before, logHistoryPageSize)
		if err != nil || len(page) != 1 || page[0].Payload["message"] != want || more != (i < 2) {
			t.Fatalf("oversized history page %d: count=%d more=%v err=%v", i, len(page), more, err)
		}
		before = page[0].ID
	}
}

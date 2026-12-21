package api

import (
	"net/http"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestListRunsExposesActualQueuePositionsWithoutChangingListOrder(t *testing.T) {
	server, db, _ := newTestServer(t, &fakeChecker{})
	now := time.Now().UTC()
	for i, status := range []string{store.StatusQueued, store.StatusQueued, store.StatusSucceeded} {
		id := []string{"older", "newer", "done"}[i]
		at := now.Add(time.Duration(i) * time.Minute)
		if err := db.InsertRun(t.Context(), store.Run{ID: id, Status: status, SubmittedAt: at, UpdatedAt: at}); err != nil {
			t.Fatal(err)
		}
	}
	if err := server.manager.Recover(t.Context()); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodGet, "/api/runs?limit=2", nil)
	if response.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", response.Code, response.Body)
	}
	items := decodeBody(t, response)["runs"].([]any)
	if len(items) != 2 {
		t.Fatalf("unexpected list: %v", items)
	}
	done, newer := items[0].(map[string]any), items[1].(map[string]any)
	if done["id"] != "done" || done["queue_position"] != nil || done["estimated_start"] != nil {
		t.Fatalf("terminal run should not carry queue metadata: %v", done)
	}
	if newer["id"] != "newer" || newer["queue_position"] != float64(2) || newer["estimated_start"] != nil {
		t.Fatalf("position must include older run outside the limit and omit unsupported ETA: %v", newer)
	}
}

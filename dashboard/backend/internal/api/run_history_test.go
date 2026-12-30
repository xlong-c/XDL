package api

import (
	"fmt"
	"net/http"
	"net/url"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestRunHistoryFindsOlderRunsAndPagesTimestampTies(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	at := time.Date(2026, 1, 1, 0, 0, 0, 123, time.UTC)
	for i := range 102 {
		run := store.Run{ID: fmt.Sprintf("history-%03d", i), Status: store.StatusSucceeded,
			TemplateID: "demo", SubmittedAt: at, UpdatedAt: at}
		if i == 0 {
			run.ConfigJSON = map[string]any{"name": "First baseline"}
		}
		if err := db.InsertRun(t.Context(), run); err != nil {
			t.Fatal(err)
		}
	}
	const path = "/api/runs/history"
	get := func(query string) map[string]any {
		t.Helper()
		r := do(t, server, http.MethodGet, path+query, nil)
		if r.Code != http.StatusOK {
			t.Fatalf("history: %d %s", r.Code, r.Body.String())
		}
		return decodeBody(t, r)
	}
	first := get("?limit=100")
	if got := len(first["runs"].([]any)); got != 100 {
		t.Fatalf("first page length = %d", got)
	}
	cursor := first["next"].(map[string]any)
	query := url.Values{"before_time": {cursor["submitted_at"].(string)}, "before_id": {cursor["id"].(string)}}
	second := get("?" + query.Encode())
	rows := second["runs"].([]any)
	if len(rows) != 2 || rows[0].(map[string]any)["id"] != "history-001" || rows[1].(map[string]any)["id"] != "history-000" || second["next"] != nil {
		t.Fatalf("unexpected second page: %+v", second)
	}
	found := get("?q=FIRST+baseline&status=succeeded&template_id=demo")["runs"].([]any)
	if len(found) != 1 || found[0].(map[string]any)["id"] != "history-000" {
		t.Fatalf("old run not found: %+v", found)
	}
}

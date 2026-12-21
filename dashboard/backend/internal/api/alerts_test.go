package api

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/alerts"
	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestHealthAlertHistoryAndLiveSSEAcrossConnections(t *testing.T) {
	server, db, cfg := newTestServer(t, nil)
	project := store.Project{ID: "alert-project", Name: "Alerts", ProjectRoot: t.TempDir(), OutputRoot: t.TempDir()}
	if err := db.InsertProject(t.Context(), project); err != nil {
		t.Fatal(err)
	}
	other := fixtureRun(t, db, "other-project-run")
	if err := db.InsertRun(t.Context(), store.Run{ID: "alert-run", ProjectID: project.ID}); err != nil {
		t.Fatal(err)
	}
	openDB := func() *store.Store {
		t.Helper()
		database, err := store.Open(filepath.Join(cfg.ProjectRoot, "dashboard.sqlite"))
		if err != nil {
			t.Fatal(err)
		}
		return database
	}
	source := func(run string) store.Event {
		return store.Event{RunID: run, Type: "metrics", CreatedAt: time.Now().UTC(), Payload: map[string]any{
			"global_step": 3, "metrics": map[string]any{"accuracy": 0.75}, "non_finite_metrics": map[string]any{"train_loss": "NaN"},
		}}
	}
	commit := func(writer *store.Store, event store.Event) []store.Event {
		t.Helper()
		finding, ok := alerts.Candidate(config.Alerts{}, event)
		if !ok {
			t.Fatal("synthetic metric did not trigger alert")
		}
		_, findings, err := writer.RecordEventBatchWithAlerts(t.Context(), []store.Event{event}, nil, []store.Event{finding})
		if err != nil {
			t.Fatal(err)
		}
		return findings
	}
	host := httptest.NewServer(server)
	defer host.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, host.URL+"/api/alerts/stream?project_id="+project.ID, nil)
	if err != nil {
		t.Fatal(err)
	}
	response, err := host.Client().Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("SSE status: %d", response.StatusCode)
	}
	writer := openDB()
	defer writer.Close()
	commit(writer, source(other.ID))
	findings := commit(writer, source("alert-run"))
	if len(findings) != 1 || len(commit(writer, source("alert-run"))) != 0 {
		t.Fatalf("expected one deduplicated alert: %+v", findings)
	}
	reader := bufio.NewScanner(response.Body)
	for reader.Scan() && !strings.HasPrefix(reader.Text(), "id: ") {
	}
	if reader.Text() != fmt.Sprintf("id: %d", findings[0].ID) || !reader.Scan() || reader.Text() != "event: alert" {
		t.Fatalf("cross-connection SSE: %q (%v)", reader.Text(), reader.Err())
	}
	history := do(t, server, http.MethodGet, "/api/alerts?project_id="+project.ID, nil)
	var page struct{ Alerts []eventResponse }
	if err := json.Unmarshal(history.Body.Bytes(), &page); history.Code != http.StatusOK || err != nil || len(page.Alerts) != 1 || page.Alerts[0].ID != findings[0].ID {
		t.Fatalf("project history: %d %s", history.Code, history.Body.String())
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := openDB()
	defer reopened.Close()
	persisted, err := reopened.ListAlerts(t.Context(), project.ID, "", 0, false, 10)
	if err != nil || len(persisted) != 1 || persisted[0].ID != findings[0].ID {
		t.Fatalf("persisted history: %+v %v", persisted, err)
	}
	metrics, err := reopened.ListMetrics(t.Context(), "alert-run", 10)
	if err != nil || len(metrics) != 1 || metrics[0].Metrics["accuracy"] != 0.75 || len(metrics[0].Metrics) != 1 {
		t.Fatalf("finite sibling metrics: %+v %v", metrics, err)
	}
}

package api

import (
	"bufio"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestRunStreamReplayFromSnapshot(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	run := fixtureRun(t, db, "stream")
	other := fixtureRun(t, db, "other")
	putMetrics(t, db, run.ID, "metrics", 1, 1, nil)
	initial := metricSnapshot(t, server, run.ID, "view=recent").EventID
	putMetrics(t, db, other.ID, "metrics", 200, 1, nil)
	first := putMetrics(t, db, run.ID, "metrics", 2, 1, nil)
	host := httptest.NewServer(server)
	defer host.Close()
	read := func(after, last int64, expected ...string) {
		t.Helper()
		ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
		defer cancel()
		request, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("%s/api/runs/%s/stream?after=%d", host.URL, run.ID, after), nil)
		if err != nil {
			t.Fatal(err)
		}
		if last > 0 {
			request.Header.Set("Last-Event-ID", fmt.Sprint(last))
		}
		response, err := host.Client().Do(request)
		if err != nil {
			t.Fatal(err)
		}
		defer response.Body.Close()
		scanner := bufio.NewScanner(response.Body)
		for _, want := range expected {
			found := false
			for scanner.Scan() {
				line := scanner.Text()
				if strings.HasPrefix(line, "id: ") || strings.HasPrefix(line, "event: ") {
					if line != want {
						t.Fatalf("expected %q, got %q", want, line)
					}
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("no %q: %v", want, scanner.Err())
			}
		}
	}
	read(initial, 0, fmt.Sprintf("id: %d", first), "event: metrics")
	second := putMetrics(t, db, run.ID, "train_epoch_end", 2, 1, nil)
	read(initial, first, fmt.Sprintf("id: %d", second), "event: train_epoch_end")
	for i := range 1000 {
		putMetrics(t, db, run.ID, "metrics", i+3, 2, nil)
	}
	read(initial, second, fmt.Sprintf("id: %d", second+1), "event: metrics")
	for i := 1000; i < 1100; i++ {
		putMetrics(t, db, run.ID, "metrics", i+3, 2, nil)
	}
	read(initial, second, "event: resync_required")
	recovered := metricSnapshot(t, server, run.ID, "view=recent")
	if recovered.ToStep == nil || *recovered.ToStep != 1102 {
		t.Fatalf("recovered snapshot: %+v", recovered.ToStep)
	}
	after := putMetrics(t, db, run.ID, "validation_epoch_end", 1102, 2, nil)
	read(recovered.EventID, 0, fmt.Sprintf("id: %d", after), "event: validation_epoch_end")
}

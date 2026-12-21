package runner

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func TestHealthAlertFromWorkerEvent(t *testing.T) {
	database, err := store.Open(filepath.Join(t.TempDir(), "dashboard.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	if err := database.InsertRun(t.Context(), store.Run{ID: "worker-health"}); err != nil {
		t.Fatal(err)
	}
	hub := events.NewHub(10)
	sub := hub.Subscribe(0, 10)
	defer sub.Close()
	worker := New(config.Default(), database, hub)
	const wire = "XDL_EVENT\t" + `{"type":"metrics","payload":{"global_step":1,"metrics":{"accuracy":0.75},"non_finite_metrics":{"train_loss":"NaN"}},"reliable":false,"ts":0}` + "\n"
	worker.readOutput("worker-health", strings.NewReader(wire), "stdout")
	timeout := time.After(5 * time.Second)
	for {
		select {
		case event := <-sub.C:
			if event.Type != "alert" {
				continue
			}
			if event.RunID != "worker-health" || event.Payload["rule"] != "non_finite_loss" || !event.Reliable {
				t.Fatalf("unexpected alert: %+v", event)
			}
			return
		case <-timeout:
			t.Fatal("worker alert did not arrive within five seconds")
		}
	}
}

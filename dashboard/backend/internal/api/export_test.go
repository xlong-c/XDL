package api

import (
	"context"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/tbreader"
)

func TestExportTfeventsRoundTrip(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	ctx := context.Background()
	if err := db.InsertRun(ctx, store.Run{ID: "exp-run"}); err != nil {
		t.Fatal(err)
	}
	events := make([]store.Event, 0, 100)
	for step := 0; step < 100; step++ {
		events = append(events, store.Event{
			RunID: "exp-run", Type: "metrics", CreatedAt: time.Unix(int64(1700000000+step), 0).UTC(),
			Payload: map[string]any{"global_step": step, "epoch": 0, "metrics": map[string]float64{"train_loss": float64(step) / 100}},
		})
	}
	if _, err := db.RecordEventsBatch(ctx, events, nil); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodGet, "/api/runs/exp-run/export/tfevents", nil)
	if response.Code != http.StatusOK {
		t.Fatalf("export: %d %s", response.Code, response.Body.String())
	}
	root := t.TempDir()
	runDir := filepath.Join(root, "exp-run")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runDir, "events.out.tfevents.1.host"), response.Body.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	runs, err := tbreader.ReadDir(root, 800)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	if len(runs) != 1 || len(runs[0].Series) != 1 || runs[0].Series[0].Name != "train_loss" {
		t.Fatalf("round trip runs: %+v", runs)
	}
	points := runs[0].Series[0].Points
	if len(points) != 100 {
		t.Fatalf("round trip points = %d", len(points))
	}
	for i, point := range points {
		if point.Step != int64(i) || math.Abs(point.Value-float64(i)/100) > 1e-6 {
			t.Fatalf("point %d mismatch: %+v", i, point)
		}
		if math.Abs(point.WallTime-float64(1700000000+i)) > 1e-3 {
			t.Fatalf("point %d wall mismatch: %f", i, point.WallTime)
		}
	}
	// 尾部不完整帧被容忍 (活写 tfevents 的最后一帧可能只写了一半).
	blob := response.Body.Bytes()
	if err := os.WriteFile(filepath.Join(runDir, "events.out.tfevents.1.host"), blob[:len(blob)-1], 0o644); err != nil {
		t.Fatal(err)
	}
	partial, err := tbreader.ReadDir(root, 800)
	if err != nil || len(partial) != 1 || len(partial[0].Series[0].Points) != 99 {
		t.Fatalf("truncated tail: %v %+v", err, partial)
	}
	// 中部 CRC 损坏必须报错, 不能静默丢数据.
	corrupt := append([]byte{}, blob...)
	corrupt[len(corrupt)/2] ^= 0xff
	if err := os.WriteFile(filepath.Join(runDir, "events.out.tfevents.1.host"), corrupt, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := tbreader.ReadDir(root, 800); err == nil {
		t.Fatal("mid-stream corruption not detected")
	}
}

func TestRecordSourceContract(t *testing.T) {
	server, db, _ := newTestServer(t, nil)
	ctx := context.Background()
	if err := db.InsertRun(ctx, store.Run{ID: "src-run"}); err != nil {
		t.Fatal(err)
	}
	events := make([]store.Event, 0, 64)
	for step := 0; step < 64; step++ {
		events = append(events, store.Event{
			RunID: "src-run", Type: "metrics", CreatedAt: time.Unix(int64(1700000000+step), 0).UTC(),
			Payload: map[string]any{"global_step": step, "epoch": 0, "metrics": map[string]float64{"train_loss": 0.25}},
		})
	}
	if _, err := db.RecordEventsBatch(ctx, events, nil); err != nil {
		t.Fatal(err)
	}
	native := nativeSource{db: db, runID: "src-run"}
	keys, err := native.Series(ctx)
	if err != nil || len(keys) == 0 {
		t.Fatalf("native series: %v %v", keys, err)
	}
	trends, err := native.Trends(ctx, []string{"train_step:train_loss"}, 0, 63, 800)
	if err != nil || len(trends) != 1 || len(trends[0].Points) == 0 {
		t.Fatalf("native trends: %+v %v", trends, err)
	}
	if trends[0].Points[0].Value != 0.25 {
		t.Fatalf("native value: %+v", trends[0].Points[0])
	}

	root := t.TempDir()
	server.cfg.TBRoots = []string{root}
	runDir := filepath.Join(root, "tb-run")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	var blob []byte
	for step := int64(0); step < 64; step++ {
		blob = append(blob, tbFrame(tbEvent(step, "loss", 0.25))...)
	}
	if err := os.WriteFile(filepath.Join(runDir, "events.out.tfevents.1.host"), blob, 0o644); err != nil {
		t.Fatal(err)
	}
	tb := tbSource{server: server, dir: root, run: "tb-run"}
	tbKeys, err := tb.Series(ctx)
	if err != nil || len(tbKeys) != 1 || tbKeys[0] != "loss" {
		t.Fatalf("tb series: %v %v", tbKeys, err)
	}
	tbTrends, err := tb.Trends(ctx, []string{"loss"}, 0, 63, 8)
	if err != nil || len(tbTrends) != 1 || len(tbTrends[0].Points) > 9 {
		t.Fatalf("tb trends: %+v %v", tbTrends, err)
	}
	if tbTrends[0].Points[0].Value != 0.25 {
		t.Fatalf("tb value: %+v", tbTrends[0].Points[0])
	}
}

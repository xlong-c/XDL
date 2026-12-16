package store

import (
	"context"
	"math"
	"path/filepath"
	"testing"
	"time"
)

func rollupTestEvent(runID string, step int, value float64) Event {
	return Event{
		RunID: runID, Type: "metrics", CreatedAt: time.Unix(int64(1700000000+step), 0).UTC(),
		Payload: map[string]any{"global_step": step, "epoch": step / 100, "metrics": map[string]float64{"train_loss": value}},
	}
}

func TestRollupLevelSelection(t *testing.T) {
	cases := []struct{ span, level int }{
		{2000, 1}, {100000, 1}, {102400, 2}, {1600000, 2}, {1638400, 3}, {50000000, 3},
	}
	for _, c := range cases {
		if got := rollupLevelFor(c.span); got != c.level {
			t.Fatalf("span %d: level %d, want %d", c.span, got, c.level)
		}
	}
}

func TestRollupAggregatesMatchRaw(t *testing.T) {
	ctx := context.Background()
	s := rollupStore(t)
	if err := s.InsertRun(ctx, Run{ID: "rollup-run"}); err != nil {
		t.Fatal(err)
	}
	events := make([]Event, 0, 5000)
	for step := 0; step < 5000; step++ {
		events = append(events, rollupTestEvent("rollup-run", step, float64(step%97)/10.0))
	}
	if _, err := s.RecordEventsBatch(ctx, events, nil); err != nil {
		t.Fatal(err)
	}
	// level 1 桶宽 64: 逐桶核对 count/sum/min/max/last.
	for bucket := 0; bucket < 5000/64; bucket++ {
		var count int
		var sum, min, max, value float64
		var step int
		err := s.db.QueryRowContext(ctx, `SELECT count, sum, min, max, value, step FROM metric_rollup
			WHERE run_id = 'rollup-run' AND sample_kind = 'train_step' AND name = 'train_loss' AND level = 1 AND bucket = ?`, bucket).
			Scan(&count, &sum, &min, &max, &value, &step)
		if err != nil {
			t.Fatal(err)
		}
		wantCount, wantSum, wantMin, wantMax := 0, 0.0, math.Inf(1), math.Inf(-1)
		for i := bucket * 64; i < (bucket+1)*64 && i < 5000; i++ {
			v := float64(i%97) / 10.0
			wantCount++
			wantSum += v
			wantMin = math.Min(wantMin, v)
			wantMax = math.Max(wantMax, v)
		}
		if count != wantCount || math.Abs(sum-wantSum) > 1e-9 || min != wantMin || max != wantMax {
			t.Fatalf("bucket %d aggregates mismatch: got (%d,%f,%f,%f) want (%d,%f,%f,%f)", bucket, count, sum, min, max, wantCount, wantSum, wantMin, wantMax)
		}
		if step != (bucket+1)*64-1 || value != float64(((bucket+1)*64-1)%97)/10.0 {
			t.Fatalf("bucket %d last point mismatch", bucket)
		}
	}
	snapshot, err := s.MetricSnapshot(ctx, "rollup-run", MetricQuery{Overview: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Trends) != 1 || len(snapshot.Trends[0].Points) == 0 {
		t.Fatalf("overview trends missing: %+v", snapshot.Trends)
	}
	if len(snapshot.Trends[0].Points) > OverviewPointLimit+8 {
		t.Fatalf("overview not downsampled: %d points", len(snapshot.Trends[0].Points))
	}
}

func TestRollupBackfillLegacyRun(t *testing.T) {
	ctx := context.Background()
	s := rollupStore(t)
	if err := s.InsertRun(ctx, Run{ID: "legacy-run"}); err != nil {
		t.Fatal(err)
	}
	// 绕过写路径直接插 raw, 模拟预聚合上线前的旧库.
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	for step := 0; step < 3000; step++ {
		_, err := tx.ExecContext(ctx, `INSERT INTO metric_samples
			(run_id, created_at, global_step, epoch, metrics_json, sample_kind, source_event_id)
			VALUES ('legacy-run', ?, ?, ?, '{"train_loss": 0.5}', 'train_step', NULL)`,
			time.Unix(int64(1700000000+step), 0).UTC().Format(time.RFC3339Nano), step, step/100)
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := tx.Commit(); err != nil {
		t.Fatal(err)
	}
	snapshot, err := s.MetricSnapshot(ctx, "legacy-run", MetricQuery{Overview: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Trends) != 1 || len(snapshot.Trends[0].Points) == 0 {
		t.Fatalf("backfill overview empty: %+v", snapshot.Trends)
	}
	var buckets int
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM metric_rollup WHERE run_id = 'legacy-run' AND level = 1`).Scan(&buckets); err != nil {
		t.Fatal(err)
	}
	if buckets != (3000+63)/64 {
		t.Fatalf("backfill buckets = %d", buckets)
	}
}

func BenchmarkOverviewReadLargeHistory(b *testing.B) {
	ctx := context.Background()
	s := rollupStore(b)
	if err := s.InsertRun(ctx, Run{ID: "big-run"}); err != nil {
		b.Fatal(err)
	}
	const total = 300000
	for start := 0; start < total; start += 512 {
		events := make([]Event, 0, 512)
		for step := start; step < start+512 && step < total; step++ {
			events = append(events, rollupTestEvent("big-run", step, float64(step%97)/10.0))
		}
		if _, err := s.RecordEventsBatch(ctx, events, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		snapshot, err := s.MetricSnapshot(ctx, "big-run", MetricQuery{Overview: true})
		if err != nil {
			b.Fatal(err)
		}
		if len(snapshot.Trends) == 0 {
			b.Fatal("no trends")
		}
	}
}

func rollupStore(tb testing.TB) *Store {
	tb.Helper()
	s, err := Open(filepath.Join(tb.TempDir(), "dashboard.sqlite"))
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() { s.Close() })
	return s
}
func BenchmarkRecordBatchWithRollup(b *testing.B) {
	ctx := context.Background()
	s := rollupStore(b)
	if err := s.InsertRun(ctx, Run{ID: "write-run"}); err != nil {
		b.Fatal(err)
	}
	events := make([]Event, 64)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j := range events {
			events[j] = rollupTestEvent("write-run", i*64+j, float64(j%97)/10.0)
		}
		if _, err := s.RecordEventsBatch(ctx, events, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*64), "ns/event")
}

func BenchmarkRecordBatch256WithRollup(b *testing.B) {
	ctx := context.Background()
	s := rollupStore(b)
	if err := s.InsertRun(ctx, Run{ID: "write256-run"}); err != nil {
		b.Fatal(err)
	}
	events := make([]Event, 256)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j := range events {
			events[j] = rollupTestEvent("write256-run", i*256+j, float64(j%97)/10.0)
		}
		if _, err := s.RecordEventsBatch(ctx, events, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*256), "ns/event")
}

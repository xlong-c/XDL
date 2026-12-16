package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"slices"
	"time"
)

const (
	TrainStep           = "train_step"
	TrainEpoch          = "train_epoch"
	ValidationEpoch     = "validation_epoch"
	LegacySample        = "legacy"
	RecentMetricSteps   = 2000
	OverviewPointLimit  = 800
	OverviewSeriesLimit = 8
)

func MetricKind(eventType string) string {
	switch eventType {
	case "metrics":
		return TrainStep
	case "train_epoch_end":
		return TrainEpoch
	case "validation_epoch_end":
		return ValidationEpoch
	default:
		return ""
	}
}

type MetricSample struct {
	ID            int64              `json:"id"`
	SourceEventID *int64             `json:"source_event_id"`
	Kind          string             `json:"sample_kind"`
	CreatedAt     time.Time          `json:"created_at"`
	GlobalStep    int                `json:"global_step"`
	Epoch         int                `json:"epoch"`
	Metrics       map[string]float64 `json:"metrics"`
}

type MetricSeries struct {
	Kind string `json:"sample_kind"`
	Name string `json:"name"`
}

type MetricPoint struct {
	GlobalStep int       `json:"global_step"`
	Epoch      int       `json:"epoch"`
	Value      *float64  `json:"value"`
	CreatedAt  time.Time `json:"created_at"`
}

type MetricTrend struct {
	MetricSeries
	Points []MetricPoint `json:"points"`
}

type ValidationValues struct {
	Latest     MetricPoint `json:"latest"`
	Best       MetricPoint `json:"best"`
	LatestKind string      `json:"latest_kind"`
	BestKind   string      `json:"best_kind"`
}

type MetricQuery struct {
	Overview bool
	FromStep *int
	ToStep   *int
	Series   []MetricSeries
}

type MetricSnapshot struct {
	EventID              int64                       `json:"snapshot_event_id"`
	ValidationConfigured *bool                       `json:"validation_configured"`
	LastValidation       *MetricSample               `json:"last_validation"`
	Validation           map[string]ValidationValues `json:"validation"`
	FromStep             *int                        `json:"from_step"`
	ToStep               *int                        `json:"to_step"`
	Metrics              []MetricSample              `json:"metrics"`
	Series               []MetricSeries              `json:"available_series"`
	Trends               []MetricTrend               `json:"trends"`
}

const sampleInsertSQL = `INSERT INTO metric_samples
	(run_id, created_at, global_step, epoch, metrics_json, sample_kind, source_event_id)
	VALUES (?, ?, ?, ?, ?, ?, ?)`

func insertMetricEvent(ctx context.Context, writer interface {
	ExecContext(context.Context, string, ...any) (sql.Result, error)
}, event Event, kind string, id int64) (map[string]float64, error) {
	value := event.Payload["metrics"]
	if value == nil {
		value = map[string]float64{}
	}
	metrics, err := json.Marshal(value)
	if err != nil {
		return nil, fmt.Errorf("encode metric event: %w", err)
	}
	if _, err := decodeMetrics(metrics); err != nil {
		return nil, err
	}
	step, epoch := event.Payload["global_step"], event.Payload["epoch"]
	if step == nil {
		step = 0
	}
	if epoch == nil {
		epoch = 0
	}
	_, err = writer.ExecContext(ctx, sampleInsertSQL, event.RunID, event.CreatedAt.UTC().Format(time.RFC3339Nano), step, epoch, string(metrics), kind, id)
	if err != nil {
		return nil, fmt.Errorf("insert %s sample for run %s: %w", kind, event.RunID, err)
	}
	return decodeMetrics(metrics)
}

// rollupDelta 是批内 Go 侧聚合增量: 每 (kind,name,level,bucket) 一条,
// 把 modernc 下昂贵的逐事件 UPSERT 降为每批个位数次.
type rollupDelta struct {
	runID                       string
	kind, name                  string
	level, bucket               int
	step, epoch                 int
	minStep, maxStep            int
	value, count, sum, min, max float64
	created                     time.Time
}

func collectRollup(deltas map[[5]any]*rollupDelta, runID, kind string, metrics map[string]float64, step, epoch int, created time.Time) {
	for name, value := range metrics {
		for level, width := range rollupWidths {
			key := [5]any{runID, kind, name, level + 1, step / width}
			d := deltas[key]
			if d == nil {
				d = &rollupDelta{runID: runID, kind: kind, name: name, level: level + 1, bucket: step / width,
					step: step, epoch: epoch, value: value, min: value, max: value,
					minStep: step, maxStep: step, created: created}
				deltas[key] = d
			}
			if step >= d.step {
				d.step, d.epoch, d.value, d.created = step, epoch, value, created
			}
			d.count++
			d.sum += value
			if value < d.min {
				d.min, d.minStep = value, step
			}
			if value > d.max {
				d.max, d.maxStep = value, step
			}
		}
	}
}

// payloadInt 兼容 JSON 解码的 float64 与 Go 侧整型.
func payloadInt(value any) int {
	switch v := value.(type) {
	case int:
		return v
	case int64:
		return int(v)
	case float64:
		return int(v)
	case json.Number:
		n, _ := v.Int64()
		return int(n)
	}
	return 0
}

// rollupWidths 是三级固定桶宽. 读取时选最小满足 桶数<=1600 的级.
var rollupWidths = [3]int{64, 1024, 16384}

// ensureRollup 为预聚合上线前的旧 run 一次性回填三级桶.
// 与活写并发安全: 冲突时仅当回填行 step 更新才覆盖, 活写的新桶保持自己的增量.
func (s *Store) ensureRollup(ctx context.Context, runID string) error {
	var exists int
	if err := s.db.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM metric_rollup WHERE run_id = ?)`, runID).Scan(&exists); err != nil {
		return err
	}
	if exists == 1 {
		return nil
	}
	var raw int
	if err := s.db.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM metric_samples WHERE run_id = ?)`, runID).Scan(&raw); err != nil {
		return err
	}
	if raw == 0 {
		return nil
	}
	rows, err := s.db.QueryContext(ctx, `SELECT created_at, global_step, epoch, metrics_json, sample_kind
		FROM metric_samples WHERE run_id = ? ORDER BY global_step, id`, runID)
	if err != nil {
		return err
	}
	defer rows.Close()
	type bucketKey struct {
		kind, name    string
		level, bucket int
	}
	type bucketAgg struct {
		step, epoch, minStep, maxStep int
		value, count, sum, min, max   float64
		created                       time.Time
	}
	aggs := map[bucketKey]*bucketAgg{}
	for rows.Next() {
		var created string
		var step, epoch int
		var payload, kind string
		if err := rows.Scan(&created, &step, &epoch, &payload, &kind); err != nil {
			return err
		}
		createdAt, err := time.Parse(time.RFC3339Nano, created)
		if err != nil {
			return err
		}
		metrics, err := decodeMetrics([]byte(payload))
		if err != nil {
			return err
		}
		for name, value := range metrics {
			for level, width := range rollupWidths {
				key := bucketKey{kind, name, level + 1, step / width}
				agg := aggs[key]
				if agg == nil {
					agg = &bucketAgg{step: step, epoch: epoch, value: value, min: value, max: value,
						minStep: step, maxStep: step, created: createdAt}
					aggs[key] = agg
				}
				agg.step, agg.epoch, agg.value, agg.created = step, epoch, value, createdAt
				agg.count++
				agg.sum += value
				if value < agg.min {
					agg.min, agg.minStep = value, step
				}
				if value > agg.max {
					agg.max, agg.maxStep = value, step
				}
			}
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for key, agg := range aggs {
		_, err := tx.ExecContext(ctx, `INSERT INTO metric_rollup
			(run_id, sample_kind, name, level, bucket, step, epoch, value, count, sum, min, max, min_step, max_step, created_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(run_id, sample_kind, name, level, bucket) DO UPDATE SET
				step = excluded.step, epoch = excluded.epoch, value = excluded.value,
				count = max(metric_rollup.count, excluded.count), sum = max(metric_rollup.sum, excluded.sum),
				min_step = CASE WHEN excluded.min < metric_rollup.min THEN excluded.min_step ELSE metric_rollup.min_step END,
				max_step = CASE WHEN excluded.max > metric_rollup.max THEN excluded.max_step ELSE metric_rollup.max_step END,
				min = min(metric_rollup.min, excluded.min), max = max(metric_rollup.max, excluded.max),
				created_at = excluded.created_at
			WHERE excluded.step >= metric_rollup.step`,
			runID, key.kind, key.name, key.level, key.bucket, agg.step, agg.epoch, agg.value,
			agg.count, agg.sum, agg.min, agg.max, agg.minStep, agg.maxStep, agg.created.UTC().Format(time.RFC3339Nano))
		if err != nil {
			return fmt.Errorf("backfill rollup: %w", err)
		}
	}
	return tx.Commit()
}

const rollupBucketLimit = 1600

func rollupLevelFor(span int) int {
	for i, width := range rollupWidths {
		if span/width+1 <= rollupBucketLimit {
			return i + 1
		}
	}
	return len(rollupWidths)
}

// 热路径不用 UPSERT: modernc 纯 Go 实现里 UPSERT 的 prepare 约毫秒级,
// 改为 SELECT + INSERT/UPDATE 三条简单语句, prepare 成本回到微秒级.
const rollupSelectSQL = `SELECT count, sum, min, max, step FROM metric_rollup
	WHERE run_id = ? AND sample_kind = ? AND name = ? AND level = ? AND bucket = ?`

const rollupInsertSQL = `INSERT INTO metric_rollup
	(run_id, sample_kind, name, level, bucket, step, epoch, value, count, sum, min, max, min_step, max_step, created_at)
	VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`

const rollupUpdateSQL = `UPDATE metric_rollup SET
	step = CASE WHEN ? >= step THEN ? ELSE step END,
	epoch = CASE WHEN ? >= step THEN ? ELSE epoch END,
	value = CASE WHEN ? >= step THEN ? ELSE value END,
	count = count + ?, sum = sum + ?,
	min_step = CASE WHEN ? < min THEN ? ELSE min_step END,
	max_step = CASE WHEN ? > max THEN ? ELSE max_step END,
	min = min(min, ?), max = max(max, ?),
	created_at = CASE WHEN ? >= step THEN ? ELSE created_at END
	WHERE run_id = ? AND sample_kind = ? AND name = ? AND level = ? AND bucket = ?`

func flushRollup(ctx context.Context, tx *sql.Tx, deltas map[[5]any]*rollupDelta, sel, ins, upd *sql.Stmt) error {
	selStmt, insStmt, updStmt := tx.StmtContext(ctx, sel), tx.StmtContext(ctx, ins), tx.StmtContext(ctx, upd)
	for _, d := range deltas {
		createdText := d.created.UTC().Format(time.RFC3339Nano)
		var count int
		var sum, min, max float64
		var step int
		err := selStmt.QueryRowContext(ctx, d.runID, d.kind, d.name, d.level, d.bucket).Scan(&count, &sum, &min, &max, &step)
		switch {
		case err == sql.ErrNoRows:
			_, err = insStmt.ExecContext(ctx, d.runID, d.kind, d.name, d.level, d.bucket, d.step, d.epoch,
				d.value, d.count, d.sum, d.min, d.max, d.minStep, d.maxStep, createdText)
		case err != nil:
			return fmt.Errorf("select rollup %s/%s level %d: %w", d.kind, d.name, d.level, err)
		default:
			_, err = updStmt.ExecContext(ctx, d.step, d.step, d.step, d.epoch, d.step, d.value, d.count, d.sum,
				d.min, d.minStep, d.max, d.maxStep, d.min, d.max, d.step, createdText,
				d.runID, d.kind, d.name, d.level, d.bucket)
		}
		if err != nil {
			return fmt.Errorf("write rollup %s/%s level %d: %w", d.kind, d.name, d.level, err)
		}
	}
	return nil
}

func decodeMetrics(payload []byte) (map[string]float64, error) {
	var values map[string]*float64
	if err := json.Unmarshal(payload, &values); err != nil {
		return nil, fmt.Errorf("decode metric values: %w", err)
	}
	metrics := make(map[string]float64, len(values))
	for name, value := range values {
		if value != nil {
			metrics[name] = *value
		}
	}
	return metrics, nil
}

const sampleColumns = `id, created_at, global_step, epoch, metrics_json, sample_kind, source_event_id`

func scanSample(rows *sql.Rows) (MetricSample, error) {
	var sample MetricSample
	var created, payload string
	if err := rows.Scan(&sample.ID, &created, &sample.GlobalStep, &sample.Epoch, &payload, &sample.Kind, &sample.SourceEventID); err != nil {
		return sample, fmt.Errorf("scan metric sample: %w", err)
	}
	var err error
	sample.CreatedAt, err = time.Parse(time.RFC3339Nano, created)
	if err != nil {
		return sample, err
	}
	sample.Metrics, err = decodeMetrics([]byte(payload))
	return sample, err
}

// ListMetrics reconstructs the merged compatibility view, limiting coordinates rather than rows.
func (s *Store) ListMetrics(ctx context.Context, runID string, limit int) ([]MetricSample, error) {
	if limit <= 0 || limit > 100000 {
		limit = 10000
	}
	rows, err := s.db.QueryContext(ctx, `WITH coordinates AS (
		SELECT global_step, epoch FROM metric_samples WHERE run_id = ? AND metrics_json NOT IN ('{}', 'null')
		GROUP BY global_step, epoch ORDER BY global_step, epoch LIMIT ?
	) SELECT `+sampleColumns+` FROM metric_samples
		WHERE run_id = ? AND (global_step, epoch) IN (SELECT global_step, epoch FROM coordinates)
		AND metrics_json NOT IN ('{}', 'null') ORDER BY global_step, epoch, id`, runID, limit, runID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := make([]MetricSample, 0)
	for rows.Next() {
		sample, err := scanSample(rows)
		if err != nil {
			return nil, err
		}
		if i := len(result) - 1; i >= 0 && result[i].GlobalStep == sample.GlobalStep && result[i].Epoch == sample.Epoch {
			for name, value := range sample.Metrics {
				result[i].Metrics[name] = value
			}
			result[i].CreatedAt = sample.CreatedAt
		} else {
			result = append(result, sample)
		}
	}
	return result, rows.Err()
}

func (s *Store) MetricSnapshot(ctx context.Context, runID string, query MetricQuery) (MetricSnapshot, error) {
	result := MetricSnapshot{
		Metrics: []MetricSample{}, Series: []MetricSeries{}, Trends: []MetricTrend{}, Validation: map[string]ValidationValues{},
	}
	if query.Overview {
		if err := s.ensureRollup(ctx, runID); err != nil {
			return result, err
		}
	}
	tx, err := s.db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return result, err
	}
	defer tx.Rollback()
	if err := tx.QueryRowContext(ctx, `SELECT validation_configured,
		COALESCE((SELECT MAX(id) FROM events WHERE run_id = runs.id), 0),
		(SELECT MIN(global_step) FROM metric_samples WHERE run_id = runs.id),
		(SELECT MAX(global_step) FROM metric_samples WHERE run_id = runs.id)
		FROM runs WHERE id = ?`, runID).Scan(&result.ValidationConfigured, &result.EventID, &result.FromStep, &result.ToStep); err != nil {
		return result, err
	}
	if err := readValidation(ctx, tx, runID, &result); err != nil {
		return result, err
	}
	if result.ToStep != nil || (query.Overview && query.FromStep != nil && query.ToStep != nil) {
		if query.Overview {
			if query.FromStep != nil {
				result.FromStep = query.FromStep
			}
			if query.ToStep != nil {
				result.ToStep = query.ToStep
			}
		} else {
			from := max(*result.FromStep, *result.ToStep-RecentMetricSteps+1)
			result.FromStep = &from
		}
		if *result.FromStep <= *result.ToStep {
			if err := readMetricRange(ctx, tx, runID, query, &result); err != nil {
				return result, err
			}
		}
	}
	return result, tx.Commit()
}

func readValidation(ctx context.Context, tx *sql.Tx, runID string, result *MetricSnapshot) error {
	rows, err := tx.QueryContext(ctx, `SELECT `+sampleColumns+` FROM metric_samples
		WHERE run_id = ? AND sample_kind IN ('validation_epoch', 'legacy') ORDER BY epoch, global_step, id`, runID)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		sample, err := scanSample(rows)
		if err != nil {
			return err
		}
		loss, hasLoss := sample.Metrics["val_loss"]
		accuracy, hasAccuracy := sample.Metrics["val_accuracy"]
		if sample.Kind == LegacySample && !hasLoss && !hasAccuracy {
			continue
		}
		result.LastValidation = &sample
		if hasLoss {
			updateValidation(result, sample, "val_loss", loss, false)
		}
		if hasAccuracy {
			updateValidation(result, sample, "val_accuracy", accuracy, true)
		}
	}
	return rows.Err()
}

func updateValidation(result *MetricSnapshot, sample MetricSample, name string, value float64, maximize bool) {
	point := MetricPoint{GlobalStep: sample.GlobalStep, Epoch: sample.Epoch, Value: &value, CreatedAt: sample.CreatedAt}
	values := result.Validation[name]
	values.Latest, values.LatestKind = point, sample.Kind
	if values.Best.Value == nil || (maximize && value > *values.Best.Value) || (!maximize && value < *values.Best.Value) {
		values.Best, values.BestKind = point, sample.Kind
	}
	result.Validation[name] = values
}

var defaultMetricSeries = []MetricSeries{
	{TrainStep, "train_loss"}, {ValidationEpoch, "val_loss"}, {ValidationEpoch, "val_accuracy"},
	{TrainEpoch, "train_loss"}, {LegacySample, "train_loss"}, {LegacySample, "val_loss"}, {LegacySample, "val_accuracy"},
}

func readMetricRange(ctx context.Context, tx *sql.Tx, runID string, query MetricQuery, result *MetricSnapshot) error {
	from, to := *result.FromStep, *result.ToStep
	selected := query.Series
	if query.Overview && len(selected) == 0 {
		selected = defaultMetricSeries
	}
	if query.Overview && to-from > RecentMetricSteps {
		return readRollupRange(ctx, tx, runID, selected, from, to, query, result)
	}
	rows, err := tx.QueryContext(ctx, `SELECT `+sampleColumns+` FROM metric_samples
		WHERE run_id = ? AND global_step BETWEEN ? AND ? ORDER BY global_step, epoch, id`, runID, from, to)
	if err != nil {
		return err
	}
	defer rows.Close()
	trends := make([]metricEnvelope, len(selected))
	available := map[MetricSeries]bool{}
	// Reserve two endpoints plus one gap and two extrema per bucket.
	width := (to-from)/((OverviewPointLimit-2)/3) + 1
	for rows.Next() {
		sample, err := scanSample(rows)
		if err != nil {
			return err
		}
		for name := range sample.Metrics {
			available[MetricSeries{sample.Kind, name}] = true
		}
		if !query.Overview {
			result.Metrics = append(result.Metrics, sample)
			continue
		}
		for i, key := range selected {
			if key.Kind != sample.Kind {
				continue
			}
			point := MetricPoint{GlobalStep: sample.GlobalStep, Epoch: sample.Epoch, CreatedAt: sample.CreatedAt}
			if value, ok := sample.Metrics[key.Name]; ok {
				point.Value = &value
			}
			trends[i].add(point, (sample.GlobalStep-from)/width)
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	appendTrends(selected, available, trends, query, result)
	return nil
}

// readEdgePoint 取区间内某序列的首/末原始样本点, 保证 overview 端点精确.
func readEdgePoint(ctx context.Context, tx *sql.Tx, runID string, key MetricSeries, from, to int, order string) (MetricPoint, bool) {
	rows, err := tx.QueryContext(ctx, `SELECT `+sampleColumns+` FROM metric_samples
		WHERE run_id = ? AND sample_kind = ? AND global_step BETWEEN ? AND ?
		ORDER BY global_step `+order+`, id `+order+` LIMIT 1`, runID, key.Kind, from, to)
	if err != nil {
		return MetricPoint{}, false
	}
	defer rows.Close()
	if !rows.Next() {
		return MetricPoint{}, false
	}
	sample, err := scanSample(rows)
	if err != nil {
		return MetricPoint{}, false
	}
	value, ok := sample.Metrics[key.Name]
	if !ok {
		return MetricPoint{}, false
	}
	return MetricPoint{GlobalStep: sample.GlobalStep, Epoch: sample.Epoch, CreatedAt: sample.CreatedAt, Value: &value}, true
}

func appendTrends(selected []MetricSeries, available map[MetricSeries]bool, trends []metricEnvelope, query MetricQuery, result *MetricSnapshot) {
	for key := range available {
		result.Series = append(result.Series, key)
	}
	slices.SortFunc(result.Series, func(a, b MetricSeries) int {
		if a.Kind == b.Kind {
			if a.Name < b.Name {
				return -1
			}
			if a.Name > b.Name {
				return 1
			}
			return 0
		}
		if a.Kind < b.Kind {
			return -1
		}
		return 1
	})
	for i, key := range selected {
		if len(query.Series) != 0 || available[key] {
			result.Trends = append(result.Trends, MetricTrend{key, trends[i].points()})
		}
	}
}

// readRollupRange 用预聚合桶回答 overview: 扫描量 <=1600 桶/序列, 与原始历史无关.
// 每桶发出 last/min/max 三点进入与 raw 路径相同的包络, 保持端点+极值语义.
func readRollupRange(ctx context.Context, tx *sql.Tx, runID string, selected []MetricSeries, from, to int, query MetricQuery, result *MetricSnapshot) error {
	level := rollupLevelFor(to - from)
	width := rollupWidths[level-1]
	envWidth := (to-from)/((OverviewPointLimit-2)/3) + 1
	available := map[MetricSeries]bool{}
	rows, err := tx.QueryContext(ctx, `SELECT DISTINCT sample_kind, name FROM metric_rollup WHERE run_id = ?`, runID)
	if err != nil {
		return err
	}
	for rows.Next() {
		var kind, name string
		if err := rows.Scan(&kind, &name); err != nil {
			rows.Close()
			return err
		}
		available[MetricSeries{kind, name}] = true
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return err
	}
	trends := make([]metricEnvelope, len(selected))
	for i, key := range selected {
		// 真端点取原始首末样本 (索引 LIMIT 1), 桶内 last 不代表区间端点.
		for _, edge := range []struct {
			order string
			want  int
		}{{"ASC", from}, {"DESC", to}} {
			point, ok := readEdgePoint(ctx, tx, runID, key, from, to, edge.order)
			if ok {
				trends[i].add(point, (point.GlobalStep-from)/envWidth)
			}
		}
		buckets, err := tx.QueryContext(ctx, `SELECT bucket, step, epoch, value, min, max, min_step, max_step, created_at
			FROM metric_rollup WHERE run_id = ? AND sample_kind = ? AND name = ? AND level = ?
			AND bucket BETWEEN ? AND ? ORDER BY bucket`, runID, key.Kind, key.Name, level, from/width, to/width)
		if err != nil {
			return err
		}
		for buckets.Next() {
			var bucket, step, epoch, minStep, maxStep int
			var value, low, high float64
			var created string
			if err := buckets.Scan(&bucket, &step, &epoch, &value, &low, &high, &minStep, &maxStep, &created); err != nil {
				buckets.Close()
				return err
			}
			createdAt, err := time.Parse(time.RFC3339Nano, created)
			if err != nil {
				buckets.Close()
				return err
			}
			idx := (bucket*width - from) / envWidth
			last := MetricPoint{GlobalStep: step, Epoch: epoch, CreatedAt: createdAt, Value: &value}
			trends[i].add(last, idx)
			if low != value {
				lowPoint := MetricPoint{GlobalStep: minStep, Epoch: epoch, CreatedAt: createdAt, Value: &low}
				trends[i].add(lowPoint, (minStep-from)/envWidth)
			}
			if high != value && high != low {
				highPoint := MetricPoint{GlobalStep: maxStep, Epoch: epoch, CreatedAt: createdAt, Value: &high}
				trends[i].add(highPoint, (maxStep-from)/envWidth)
			}
		}
		buckets.Close()
		if err := buckets.Err(); err != nil {
			return err
		}
	}
	appendTrends(selected, available, trends, query, result)
	return nil
}

type metricEnvelope struct {
	count, bucket               int
	first, last, low, high, gap *MetricPoint
	chosen                      []MetricPoint
}

func (e *metricEnvelope) add(point MetricPoint, bucket int) {
	if e.count == 0 {
		e.first = &point
	} else if bucket != e.bucket {
		e.flush()
	}
	e.count++
	e.last, e.bucket = &point, bucket
	if point.Value == nil {
		if e.gap == nil {
			e.gap = &point
		}
		return
	}
	if e.low == nil || *point.Value < *e.low.Value {
		e.low = &point
	}
	if e.high == nil || *point.Value > *e.high.Value {
		e.high = &point
	}
}

func (e *metricEnvelope) flush() {
	for _, point := range []*MetricPoint{e.low, e.high, e.gap} {
		if point != nil {
			e.chosen = append(e.chosen, *point)
		}
	}
	e.low, e.high, e.gap = nil, nil, nil
}

func (e *metricEnvelope) points() []MetricPoint {
	if e.count == 0 {
		return []MetricPoint{}
	}
	e.flush()
	points := append(e.chosen, *e.first, *e.last)
	slices.SortStableFunc(points, func(a, b MetricPoint) int {
		if a.GlobalStep == b.GlobalStep {
			return a.Epoch - b.Epoch
		}
		return a.GlobalStep - b.GlobalStep
	})
	return slices.CompactFunc(points, func(a, b MetricPoint) bool {
		if a.GlobalStep != b.GlobalStep || a.Epoch != b.Epoch {
			return false
		}
		if a.Value == nil || b.Value == nil {
			return a.Value == b.Value
		}
		return *a.Value == *b.Value
	})
}

// StreamMetricSamples 按 step 序流式遍历 run 的全部标量样本, 供导出等全量消费,
// 内存占用与历史长度无关.
func (s *Store) StreamMetricSamples(ctx context.Context, runID string, visit func(MetricSample) error) error {
	rows, err := s.db.QueryContext(ctx, `SELECT `+sampleColumns+` FROM metric_samples
		WHERE run_id = ? ORDER BY global_step, epoch, id`, runID)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		sample, err := scanSample(rows)
		if err != nil {
			return err
		}
		if err := visit(sample); err != nil {
			return err
		}
	}
	return rows.Err()
}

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
	GlobalStep int      `json:"global_step"`
	Epoch      int      `json:"epoch"`
	Value      *float64 `json:"value"`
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

func insertMetricEvent(ctx context.Context, tx *sql.Tx, event Event, kind string, id int64) error {
	value := event.Payload["metrics"]
	if value == nil {
		value = map[string]float64{}
	}
	metrics, err := json.Marshal(value)
	if err != nil {
		return fmt.Errorf("encode metric event: %w", err)
	}
	if _, err := decodeMetrics(metrics); err != nil {
		return err
	}
	step, epoch := event.Payload["global_step"], event.Payload["epoch"]
	if step == nil {
		step = 0
	}
	if epoch == nil {
		epoch = 0
	}
	_, err = tx.ExecContext(ctx, `INSERT INTO metric_samples
		(run_id, created_at, global_step, epoch, metrics_json, sample_kind, source_event_id)
		VALUES (?, ?, ?, ?, ?, ?, ?)`, event.RunID, event.CreatedAt.UTC().Format(time.RFC3339Nano), step, epoch, string(metrics), kind, id)
	if err != nil {
		return fmt.Errorf("insert %s sample for run %s: %w", kind, event.RunID, err)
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
	point := MetricPoint{GlobalStep: sample.GlobalStep, Epoch: sample.Epoch, Value: &value}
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
	rows, err := tx.QueryContext(ctx, `SELECT `+sampleColumns+` FROM metric_samples
		WHERE run_id = ? AND global_step BETWEEN ? AND ? ORDER BY global_step, epoch, id`, runID, from, to)
	if err != nil {
		return err
	}
	defer rows.Close()
	selected := query.Series
	if query.Overview && len(selected) == 0 {
		selected = defaultMetricSeries
	}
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
			point := MetricPoint{GlobalStep: sample.GlobalStep, Epoch: sample.Epoch}
			if value, ok := sample.Metrics[key.Name]; ok {
				point.Value = &value
			}
			trends[i].add(point, (sample.GlobalStep-from)/width)
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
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

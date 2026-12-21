package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// RecordRunningAlerts persists telemetry findings only while their runs are still running.
func (s *Store) RecordRunningAlerts(ctx context.Context, candidates []Event) ([]Event, error) {
	if len(candidates) == 0 {
		return nil, nil
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	result, err := insertAlerts(ctx, tx, candidates, true)
	if err != nil {
		return nil, err
	}
	if err := tx.Commit(); err != nil {
		return nil, err
	}
	return result, nil
}

func insertAlerts(ctx context.Context, tx *sql.Tx, candidates []Event, runningOnly bool) ([]Event, error) {
	var result []Event
	for _, alert := range candidates {
		payload, err := json.Marshal(alert.Payload)
		if err != nil {
			return nil, err
		}
		// Serialize deduplication with insertion, including across supervisor processes.
		err = tx.QueryRowContext(ctx, `INSERT INTO events(run_id, event_type, created_at, payload_json, reliable)
			SELECT ?1, 'alert', ?2, ?3, 1
			WHERE (?4 = 0 OR EXISTS (SELECT 1 FROM runs WHERE id = ?1 AND status = ?5
				AND (json_extract(?3, '$.rule') != 'stall' OR last_step = json_extract(?3, '$.global_step'))))
			AND NOT EXISTS (SELECT 1 FROM events WHERE run_id = ?1 AND event_type = 'alert'
				AND json_extract(payload_json, '$.rule') = json_extract(?3, '$.rule')
				AND json_extract(payload_json, '$.gpu_index') IS json_extract(?3, '$.gpu_index'))
			RETURNING id`, alert.RunID, alert.CreatedAt.UTC().Format(time.RFC3339Nano), string(payload), runningOnly, StatusRunning).Scan(&alert.ID)
		if errors.Is(err, sql.ErrNoRows) {
			continue
		}
		if err != nil {
			return nil, fmt.Errorf("record health alert: %w", err)
		}
		result = append(result, alert)
	}
	return result, nil
}

type AlertRun struct {
	ID      string
	Step    int
	Devices []int
}

func (s *Store) RunningAlertRuns(ctx context.Context) ([]AlertRun, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT id, last_step, devices_json FROM runs WHERE status = ?`, StatusRunning)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var result []AlertRun
	for rows.Next() {
		var run AlertRun
		var devices string
		if err := rows.Scan(&run.ID, &run.Step, &devices); err != nil {
			return nil, err
		}
		if err := json.Unmarshal([]byte(devices), &run.Devices); err != nil {
			return nil, err
		}
		result = append(result, run)
	}
	return result, rows.Err()
}

// ListAlerts returns either latest history (descending) or replay after a cursor (ascending).
func (s *Store) ListAlerts(ctx context.Context, projectID, experimentID string, cursor int64, replay bool, limit int) ([]Event, error) {
	query := `SELECT events.id, events.run_id, events.created_at, events.payload_json FROM events
		JOIN runs ON runs.id = events.run_id WHERE events.event_type = 'alert' AND runs.project_id = ?`
	args := []any{projectID}
	if experimentID != "" {
		query += ` AND runs.experiment_id = ?`
		args = append(args, experimentID)
	}
	if replay {
		query += ` AND events.id > ? ORDER BY events.id ASC`
		args = append(args, cursor)
	} else {
		if cursor > 0 {
			query += ` AND events.id < ?`
			args = append(args, cursor)
		}
		query += ` ORDER BY events.id DESC`
	}
	rows, err := s.db.QueryContext(ctx, query+` LIMIT ?`, append(args, limit)...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := make([]Event, 0)
	for rows.Next() {
		event := Event{Type: "alert", Reliable: true}
		var created, payload string
		if err := rows.Scan(&event.ID, &event.RunID, &created, &payload); err != nil {
			return nil, err
		}
		if event.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
			return nil, err
		}
		if err := json.Unmarshal([]byte(payload), &event.Payload); err != nil {
			return nil, err
		}
		result = append(result, event)
	}
	return result, rows.Err()
}

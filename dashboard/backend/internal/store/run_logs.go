package store

import (
	"context"
	"encoding/json"
	"fmt"
	"time"
)

const maxRunLogBatchBytes = 4 << 20

const selectRunLogs = `SELECT id, created_at, payload_json, reliable
	FROM events WHERE run_id = ? AND event_type = 'log'`

// RunLogHistory returns the newest log events first. A zero cursor starts at the tail.
func (s *Store) RunLogHistory(ctx context.Context, runID string, before int64, limit int) ([]Event, bool, error) {
	if before == 0 {
		return s.readRunLogBatch(ctx, runID, limit, selectRunLogs+` ORDER BY id DESC LIMIT ?`, runID, limit+1)
	}
	return s.readRunLogBatch(ctx, runID, limit, selectRunLogs+` AND id < ? ORDER BY id DESC LIMIT ?`, runID, before, limit+1)
}

// RunLogWatermark bounds a raw export even while the run keeps writing logs.
func (s *Store) RunLogWatermark(ctx context.Context, runID string) (int64, error) {
	var last int64
	err := s.db.QueryRowContext(ctx, `SELECT COALESCE(MAX(id), 0) FROM events
		WHERE run_id = ? AND event_type = 'log'`, runID).Scan(&last)
	if err != nil {
		return 0, fmt.Errorf("get log watermark: %w", err)
	}
	return last, nil
}

// RunLogsThrough reads a bounded batch in export order and closes the SQLite rows
// before the caller writes to the (potentially slow) client socket.
func (s *Store) RunLogsThrough(ctx context.Context, runID string, after, through int64, limit int) ([]Event, bool, error) {
	return s.readRunLogBatch(ctx, runID, limit, selectRunLogs+` AND id > ? AND id <= ? ORDER BY id LIMIT ?`, runID, after, through, limit+1)
}

func (s *Store) readRunLogBatch(ctx context.Context, runID string, limit int, query string, args ...any) ([]Event, bool, error) {
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, false, fmt.Errorf("list worker logs: %w", err)
	}
	defer rows.Close()
	result := make([]Event, 0, limit)
	var payloadBytes int
	for rows.Next() {
		if len(result) == limit {
			return result, true, nil
		}
		event := Event{RunID: runID, Type: "log"}
		var created, payload string
		var reliable int
		if err := rows.Scan(&event.ID, &created, &payload, &reliable); err != nil {
			return nil, false, fmt.Errorf("scan worker log: %w", err)
		}
		// Allow one oversized event so a long persisted line never stalls the cursor.
		if len(result) > 0 && payloadBytes+len(payload) > maxRunLogBatchBytes {
			return result, true, nil
		}
		payloadBytes += len(payload)
		if event.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
			return nil, false, fmt.Errorf("parse worker log time: %w", err)
		}
		if err := json.Unmarshal([]byte(payload), &event.Payload); err != nil {
			return nil, false, fmt.Errorf("decode worker log: %w", err)
		}
		event.Reliable = reliable != 0
		result = append(result, event)
	}
	return result, false, rows.Err()
}

package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
)

type FailureDigest struct {
	ExceptionType string         `json:"exception_type"`
	StderrTail    string         `json:"stderr_tail"`
	LastBatch     map[string]int `json:"last_batch,omitempty"`
}

// RunFailureDigest is a detail-only lookup. List polling never loads traceback text.
func (s *Store) RunFailureDigest(ctx context.Context, runID string) (*FailureDigest, error) {
	var raw string
	err := s.db.QueryRowContext(ctx, `SELECT json_extract(payload_json, '$.failure_digest')
		FROM events WHERE run_id = ? AND event_type = 'run_state'
		AND json_extract(payload_json, '$.state') = 'failed'
		AND json_type(payload_json, '$.failure_digest') = 'object' ORDER BY id DESC LIMIT 1`, runID).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var digest FailureDigest
	if err := json.Unmarshal([]byte(raw), &digest); err != nil {
		return nil, err
	}
	return &digest, nil
}

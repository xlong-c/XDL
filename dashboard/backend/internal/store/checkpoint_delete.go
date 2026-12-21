package store

import (
	"context"
	"database/sql"
	"errors"
)

var ErrCheckpointNotIndexed = errors.New("only an indexed checkpoint can be deleted")
var ErrCheckpointInUse = errors.New("an unfinished resume may still need the checkpoint")
var ErrCheckpointRunActive = errors.New("only a finished run can delete checkpoints")

const terminalCheckpointStates = `('checkpoint_paused','succeeded','failed','stopped','killed','interrupted')`

func CheckpointTerminal(status string) bool {
	switch status {
	case StatusCheckpointPaused, StatusSucceeded, StatusFailed, StatusStopped, StatusKilled, StatusInterrupted:
		return true
	}
	return false
}

// DeleteCheckpoint records the audit and index change together. stage must be
// reversible; the caller rolls it back on error or purges it after commit.
func (s *Store) DeleteCheckpoint(ctx context.Context, audit Event, relative, selected string, references func(string) bool, stage func() error) (int64, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()
	var terminal bool
	err = tx.QueryRowContext(ctx, `SELECT
		status IN `+terminalCheckpointStates+` AND NOT EXISTS (SELECT 1 FROM run_supervisors WHERE run_id = runs.id AND released = 0)
		FROM runs WHERE id = ?`, audit.RunID).Scan(&terminal)
	if err != nil {
		return 0, err
	}
	if !terminal {
		return 0, ErrCheckpointRunActive
	}
	rows, err := tx.QueryContext(ctx, `SELECT COALESCE(NULLIF(json_extract(child.config_json, '$.resume_checkpoint'), ''), child.checkpoint_path, '')
		FROM runs child WHERE child.parent_run_id = ? AND
		(child.status NOT IN `+terminalCheckpointStates+` OR EXISTS (SELECT 1 FROM run_supervisors WHERE run_id = child.id AND released = 0))`, audit.RunID)
	if err != nil {
		return 0, err
	}
	for rows.Next() {
		var checkpoint string
		if err := rows.Scan(&checkpoint); err != nil {
			rows.Close()
			return 0, err
		}
		if references(checkpoint) {
			rows.Close()
			return 0, ErrCheckpointInUse
		}
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return 0, err
	}
	if err := rows.Close(); err != nil {
		return 0, err
	}
	result, err := tx.ExecContext(ctx, `DELETE FROM artifacts WHERE run_id = ? AND relative_path = ? AND kind = 'checkpoint'`, audit.RunID, relative)
	if err != nil {
		return 0, err
	}
	if count, err := result.RowsAffected(); err != nil || count != 1 {
		if err != nil {
			return 0, err
		}
		return 0, ErrCheckpointNotIndexed
	}
	if selected != "" {
		if _, err := tx.ExecContext(ctx, `UPDATE runs SET checkpoint_path = NULL, updated_at = ? WHERE id = ? AND checkpoint_path = ?`, nowText(), audit.RunID, selected); err != nil {
			return 0, err
		}
	}
	id, err := insertEvent(ctx, tx, audit)
	if err != nil {
		return 0, err
	}
	if err := stage(); err != nil {
		return 0, err
	}
	if err := tx.Commit(); err != nil {
		return 0, err
	}
	return id, nil
}

func (s *Store) ArtifactCheckpointIndexed(ctx context.Context, id, relative string) (bool, error) {
	var indexed int
	err := s.db.QueryRowContext(ctx, `SELECT 1 FROM artifacts WHERE run_id = ? AND relative_path = ? AND kind = 'checkpoint'`, id, relative).Scan(&indexed)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	return indexed == 1, err
}

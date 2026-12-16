package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"time"
)

const activeStatuses = `('starting','validating','running','paused','pause_requested','stopping','checkpoint_pausing')`

type ProcessIdentity struct {
	PID   int    `json:"pid"`
	Start string `json:"start"`
}

type RunSupervisor struct {
	Version            int
	Generation, BootID string
	Supervisor, Worker ProcessIdentity
	PGID               int
	Released           bool
}

type ScheduledRun struct {
	Run
	Supervisor RunSupervisor
}

func (s *Store) ClaimRun(ctx context.Context, id string, lease RunSupervisor) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	result, err := tx.ExecContext(ctx, `UPDATE runs SET status = 'starting', updated_at = ? WHERE id = ? AND status = 'queued'`, nowText(), id)
	if err := requireMatch(result, err); err != nil {
		return fmt.Errorf("claim run %s: %w", id, err)
	}
	if _, err := tx.ExecContext(ctx, `INSERT INTO run_supervisors(run_id, version, generation, boot_id) VALUES (?, ?, ?, ?)`, id, lease.Version, lease.Generation, lease.BootID); err != nil {
		return err
	}
	return tx.Commit()
}

func (s *Store) SetSupervisor(ctx context.Context, id, generation string, process ProcessIdentity) error {
	return requireMatch(s.db.ExecContext(ctx, `UPDATE run_supervisors SET supervisor_pid = ?, supervisor_start = ? WHERE run_id = ? AND generation = ? AND released = 0 AND supervisor_pid = 0`, process.PID, process.Start, id, generation))
}

func (s *Store) SetManagedWorker(ctx context.Context, id, generation string, process ProcessIdentity) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := requireMatch(tx.ExecContext(ctx, `UPDATE run_supervisors SET worker_pid = ?, worker_start = ?, pgid = ? WHERE run_id = ? AND generation = ? AND released = 0 AND worker_pid = 0 AND supervisor_pid > 0`, process.PID, process.Start, process.PID, id, generation)); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `UPDATE runs SET process_id = ? WHERE id = ?`, process.PID, id); err != nil {
		return err
	}
	return tx.Commit()
}

// FinishManagedRun commits the terminal event and releases the device reservation together.
func (s *Store) FinishManagedRun(ctx context.Context, id, generation, status, message string) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := requireMatch(tx.ExecContext(ctx, `UPDATE run_supervisors SET released = 1 WHERE run_id = ? AND generation = ? AND released = 0`, id, generation)); err != nil {
		return err
	}
	now := time.Now().UTC()
	if _, err := tx.ExecContext(ctx, `UPDATE runs SET status = ?, error_message = ?, updated_at = ?, finished_at = ? WHERE id = ?`, status, nullableString(message), now.Format(time.RFC3339Nano), now.Format(time.RFC3339Nano), id); err != nil {
		return err
	}
	if _, err := insertEvent(ctx, tx, Event{RunID: id, Type: "worker_exit", CreatedAt: now, Reliable: true, Payload: map[string]any{"status": status, "error": message}}); err != nil {
		return err
	}
	return tx.Commit()
}

func (s *Store) DiagnoseSupervisor(ctx context.Context, id, generation, message string) error {
	_, err := s.db.ExecContext(ctx, `UPDATE runs SET error_message = ?, updated_at = ? WHERE id = ? AND COALESCE(error_message, '') != ? AND EXISTS (SELECT 1 FROM run_supervisors WHERE run_id = ? AND generation = ? AND released = 0)`, message, nowText(), id, message, id, generation)
	return err
}

func (s *Store) GetSupervisor(ctx context.Context, id string) (RunSupervisor, error) {
	var m RunSupervisor
	err := s.db.QueryRowContext(ctx, `SELECT version,generation,boot_id,supervisor_pid,supervisor_start,worker_pid,worker_start,pgid,released FROM run_supervisors WHERE run_id = ?`, id).Scan(&m.Version, &m.Generation, &m.BootID, &m.Supervisor.PID, &m.Supervisor.Start, &m.Worker.PID, &m.Worker.Start, &m.PGID, &m.Released)
	return m, err
}

// SchedulingRuns reads reservations even if a worker has already reported a terminal status.
func (s *Store) SchedulingRuns(ctx context.Context) ([]ScheduledRun, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT id, status, submitted_at, devices_json, manifest_path, output_dir FROM runs WHERE status = 'queued' OR status IN `+activeStatuses+` OR id IN (SELECT run_id FROM run_supervisors WHERE released = 0) ORDER BY submitted_at, id`)
	if err != nil {
		return nil, err
	}
	var runs []ScheduledRun
	for rows.Next() {
		var run ScheduledRun
		var submitted, devices string
		if err := rows.Scan(&run.ID, &run.Status, &submitted, &devices, &run.ManifestPath, &run.OutputDir); err != nil {
			rows.Close()
			return nil, err
		}
		run.SubmittedAt, err = time.Parse(time.RFC3339Nano, submitted)
		if err != nil {
			rows.Close()
			return nil, err
		}
		if err := json.Unmarshal([]byte(devices), &run.Devices); err != nil {
			rows.Close()
			return nil, err
		}
		runs = append(runs, run)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return nil, err
	}
	for i := range runs {
		lease, err := s.GetSupervisor(ctx, runs[i].ID)
		if err != nil && err != sql.ErrNoRows {
			return nil, err
		}
		runs[i].Supervisor = lease
	}
	return runs, nil
}

func requireMatch(result sql.Result, err error) error {
	if err != nil {
		return err
	}
	n, err := result.RowsAffected()
	if err == nil && n != 1 {
		return sql.ErrNoRows
	}
	return err
}

func nowText() string { return time.Now().UTC().Format(time.RFC3339Nano) }

func (s *Store) TransitionControl(ctx context.Context, id, previous, next string) error {
	result, err := s.db.ExecContext(ctx, `UPDATE runs SET status = ?, updated_at = ? WHERE id = ? AND status = ?`, next, nowText(), id, previous)
	if err != nil {
		return err
	}
	if changed, err := result.RowsAffected(); err != nil || changed != 1 {
		return fmt.Errorf("run %s is no longer %s", id, previous)
	}
	return nil
}

func (s *Store) FailQueuedRun(ctx context.Context, id, message string) (bool, error) {
	now := nowText()
	result, err := s.db.ExecContext(ctx, `UPDATE runs SET status = 'failed', error_message = ?, finished_at = ?, updated_at = ? WHERE id = ? AND status = 'queued'`, message, now, now, id)
	if err != nil {
		return false, err
	}
	n, err := result.RowsAffected()
	return n == 1, err
}

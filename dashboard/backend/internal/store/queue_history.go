package store

import "context"

// QueueHistory returns recent successful runs that recorded training progress.
func (s *Store) QueueHistory(ctx context.Context) ([]Run, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT
		id, COALESCE(parent_run_id, ''), template_id, status, submitted_at,
		updated_at, started_at, finished_at, config_json, config_path,
		manifest_path, control_path, output_dir, COALESCE(checkpoint_path, ''),
		launcher, devices_json, COALESCE(process_id, 0), last_step, last_epoch, total_train_steps,
		COALESCE(error_message, ''), COALESCE(workflow_id, ''),
		COALESCE(workflow_snapshot_hash, ''), COALESCE(compiler_version, ''),
		COALESCE(project_id, 'default'), COALESCE(experiment_id, '')
		FROM runs WHERE status = ? AND started_at IS NOT NULL AND finished_at IS NOT NULL AND last_step > 0
		ORDER BY submitted_at DESC LIMIT 128`, StatusSucceeded)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var history []Run
	for rows.Next() {
		run, err := scanRun(rows)
		if err != nil {
			return nil, err
		}
		history = append(history, run)
	}
	return history, rows.Err()
}

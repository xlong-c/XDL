package store

import (
	"context"
	"database/sql"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	_ "github.com/mattn/go-sqlite3"
)

//go:embed schema.sql
var schemaFS embed.FS

const (
	StatusQueued            = "queued"
	StatusValidating        = "validating"
	StatusStarting          = "starting"
	StatusRunning           = "running"
	StatusPaused            = "paused"
	StatusPauseRequested    = "pause_requested"
	StatusStopping          = "stopping"
	StatusCheckpointPausing = "checkpoint_pausing"
	StatusCheckpointPaused  = "checkpoint_paused"
	StatusSucceeded         = "succeeded"
	StatusFailed            = "failed"
	StatusStopped           = "stopped"
	StatusKilled            = "killed"
	StatusInterrupted       = "interrupted"
)

type Run struct {
	ID              string
	ParentRunID     string
	ProjectID       string
	ExperimentID    string
	TemplateID      string
	Status          string
	SubmittedAt     time.Time
	UpdatedAt       time.Time
	StartedAt       *time.Time
	FinishedAt      *time.Time
	ConfigJSON      map[string]any
	ConfigPath      string
	ManifestPath    string
	ControlPath     string
	OutputDir       string
	CheckpointPath  string
	Launcher        string
	Devices         []int
	ProcessID       int
	LastStep        int
	LastEpoch       int
	TotalTrainSteps int
	ErrorMessage    string
	FailureDigest   *FailureDigest

	// workflow 关联字段; 模板 run 保持为空.
	WorkflowID           string
	WorkflowSnapshotHash string
	CompilerVersion      string
}

// Workflow 是一条不可变的 workflow 快照记录.
type Workflow struct {
	ID               string
	ProjectID        string
	ExperimentID     string
	Version          int
	Name             string
	ExecutionProfile string
	SnapshotJSON     string
	SnapshotHash     string
	CreatedAt        time.Time
	UpdatedAt        time.Time
}

type Event struct {
	ID        int64
	RunID     string
	Type      string
	CreatedAt time.Time
	Payload   map[string]any
	Reliable  bool
}

type Artifact struct {
	ID           int64
	RunID        string
	Kind         string
	RelativePath string
	CreatedAt    time.Time
	SizeBytes    *int64
	Metadata     map[string]any
}

type Store struct {
	db         *sql.DB
	rollupSel  *sql.Stmt
	rollupIns  *sql.Stmt
	rollupUpd  *sql.Stmt
	eventStmt  *sql.Stmt
	sampleStmt *sql.Stmt
}

// stmtWriter 让缓存的 prepared statement 复用 insertEvent 的 writer 接口.
type stmtWriter struct{ stmt *sql.Stmt }

func (w stmtWriter) ExecContext(ctx context.Context, _ string, args ...any) (sql.Result, error) {
	return w.stmt.ExecContext(ctx, args...)
}

func Open(path string) (*Store, error) {
	if path == "" {
		return nil, errors.New("database path cannot be empty")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("create database directory: %w", err)
	}
	db, err := sql.Open("sqlite3", path)
	if err != nil {
		return nil, fmt.Errorf("open sqlite database: %w", err)
	}
	db.SetMaxOpenConns(1)
	store := &Store{db: db}
	if err := store.migrate(context.Background()); err != nil {
		_ = db.Close()
		return nil, err
	}
	return store, nil
}

func (s *Store) Close() error {
	if s == nil || s.db == nil {
		return nil
	}
	for _, stmt := range []*sql.Stmt{s.rollupSel, s.rollupIns, s.rollupUpd, s.eventStmt, s.sampleStmt} {
		if stmt != nil {
			stmt.Close()
		}
	}
	return s.db.Close()
}

func (s *Store) migrate(ctx context.Context) error {
	schema, err := schemaFS.ReadFile("schema.sql")
	if err != nil {
		return fmt.Errorf("read sqlite schema: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, "PRAGMA journal_mode = WAL"); err != nil {
		return fmt.Errorf("enable sqlite WAL: %w", err)
	}
	// WAL + NORMAL: 应用崩溃不丢已提交事务, 仅 OS 崩溃可能丢最后一个事务;
	// 相比默认 FULL 省去每次 commit 的 fsync, 是记录链路的主要吞吐来源.
	if _, err := s.db.ExecContext(ctx, "PRAGMA synchronous = NORMAL"); err != nil {
		return fmt.Errorf("set sqlite synchronous: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, "PRAGMA cache_size = -65536"); err != nil {
		return fmt.Errorf("set sqlite cache size: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, "PRAGMA temp_store = MEMORY"); err != nil {
		return fmt.Errorf("set sqlite temp store: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, "PRAGMA journal_size_limit = 67108864"); err != nil {
		return fmt.Errorf("set sqlite journal size limit: %w", err)
	}
	// rollup 使 WAL 增长变快, 默认 1000 页自动 checkpoint 会让每次批提交都付
	// 一次回写+fsync; 抬高阈值把 checkpoint 摊薄到约每 40 次批提交一次.
	if _, err := s.db.ExecContext(ctx, "PRAGMA wal_autocheckpoint = 10000"); err != nil {
		return fmt.Errorf("set sqlite wal autocheckpoint: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, "PRAGMA busy_timeout = 5000"); err != nil {
		return fmt.Errorf("configure sqlite busy timeout: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, "PRAGMA foreign_keys = ON"); err != nil {
		return fmt.Errorf("enable sqlite foreign keys: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, string(schema)); err != nil {
		return fmt.Errorf("migrate sqlite schema: %w", err)
	}
	if err := s.ensureColumns(ctx, "runs", map[string]string{
		"workflow_id":            "TEXT",
		"workflow_snapshot_hash": "TEXT",
		"compiler_version":       "TEXT",
		"total_train_steps":      "INTEGER NOT NULL DEFAULT 0",
		"validation_configured":  "INTEGER",
		"project_id":             "TEXT NOT NULL DEFAULT 'default'",
		"experiment_id":          "TEXT NOT NULL DEFAULT ''",
	}); err != nil {
		return err
	}
	if err := s.ensureColumns(ctx, "workflows", map[string]string{
		"project_id":    "TEXT NOT NULL DEFAULT 'default'",
		"experiment_id": "TEXT NOT NULL DEFAULT ''",
	}); err != nil {
		return err
	}
	if err := s.ensureColumns(ctx, "artifacts", map[string]string{"size_bytes": "INTEGER"}); err != nil {
		return err
	}
	if err := s.ensureColumns(ctx, "metric_samples", map[string]string{
		"sample_kind":     "TEXT NOT NULL DEFAULT 'legacy'",
		"source_event_id": "INTEGER REFERENCES events(id) ON DELETE CASCADE",
	}); err != nil {
		return err
	}
	if err := s.ensureColumns(ctx, "metric_rollup", map[string]string{
		"min_step": "INTEGER NOT NULL DEFAULT 0",
		"max_step": "INTEGER NOT NULL DEFAULT 0",
	}); err != nil {
		return err
	}
	if _, err := s.db.ExecContext(ctx, `
		CREATE UNIQUE INDEX IF NOT EXISTS idx_metrics_source_event ON metric_samples(source_event_id);
		CREATE INDEX IF NOT EXISTS idx_metrics_kind_step ON metric_samples(run_id, sample_kind, global_step);
		CREATE INDEX IF NOT EXISTS idx_metrics_validation ON metric_samples(run_id, sample_kind, epoch, global_step);
	`); err != nil {
		return fmt.Errorf("create metric sample indexes: %w", err)
	}
	// 索引必须在列迁移之后创建, 否则旧数据库会因为缺少 workflow_id 列而失败.
	if _, err := s.db.ExecContext(ctx,
		"CREATE INDEX IF NOT EXISTS idx_runs_workflow ON runs(workflow_id)"); err != nil {
		return fmt.Errorf("create workflow run index: %w", err)
	}
	if _, err := s.db.ExecContext(ctx, `
		CREATE INDEX IF NOT EXISTS idx_runs_project ON runs(project_id, submitted_at DESC);
		CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(project_id, experiment_id, submitted_at DESC);
		CREATE INDEX IF NOT EXISTS idx_workflows_project ON workflows(project_id, created_at DESC);
	`); err != nil {
		return fmt.Errorf("create project scope indexes: %w", err)
	}
	// 简单语句 prepare 一次缓存; 热路径避免 modernc 下昂贵的 UPSERT prepare.
	for _, item := range []struct {
		sql  string
		dest **sql.Stmt
	}{
		{rollupSelectSQL, &s.rollupSel},
		{rollupInsertSQL, &s.rollupIns},
		{rollupUpdateSQL, &s.rollupUpd},
		{eventInsertSQL, &s.eventStmt},
		{sampleInsertSQL, &s.sampleStmt},
	} {
		stmt, err := s.db.PrepareContext(ctx, item.sql)
		if err != nil {
			return fmt.Errorf("prepare rollup statement: %w", err)
		}
		*item.dest = stmt
	}
	return nil
}

// ensureColumns 为已存在的表补齐新增列, 保证旧数据库可以原地升级.
func (s *Store) ensureColumns(ctx context.Context, table string, columns map[string]string) error {
	rows, err := s.db.QueryContext(ctx, "PRAGMA table_info("+table+")")
	if err != nil {
		return fmt.Errorf("inspect %s columns: %w", table, err)
	}
	existing := make(map[string]bool)
	for rows.Next() {
		var cid int
		var name, columnType string
		var notNull, pk int
		var defaultValue sql.NullString
		if err := rows.Scan(&cid, &name, &columnType, &notNull, &defaultValue, &pk); err != nil {
			_ = rows.Close()
			return fmt.Errorf("scan %s columns: %w", table, err)
		}
		existing[name] = true
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return fmt.Errorf("iterate %s columns: %w", table, err)
	}
	if err := rows.Close(); err != nil {
		return fmt.Errorf("close %s columns: %w", table, err)
	}
	for name, columnType := range columns {
		if existing[name] {
			continue
		}
		statement := fmt.Sprintf("ALTER TABLE %s ADD COLUMN %s %s", table, name, columnType)
		if _, err := s.db.ExecContext(ctx, statement); err != nil {
			return fmt.Errorf("add %s.%s column: %w", table, name, err)
		}
	}
	return nil
}

func (s *Store) InsertRun(ctx context.Context, run Run) error {
	configJSON, err := json.Marshal(run.ConfigJSON)
	if err != nil {
		return fmt.Errorf("marshal run config: %w", err)
	}
	devicesJSON, err := json.Marshal(run.Devices)
	if err != nil {
		return fmt.Errorf("marshal devices: %w", err)
	}
	_, err = s.db.ExecContext(ctx, `
		INSERT INTO runs (
			id, parent_run_id, template_id, status, submitted_at, updated_at,
			config_json, config_path, manifest_path, control_path, output_dir,
			checkpoint_path, launcher, devices_json, last_step, last_epoch, total_train_steps,
			workflow_id, workflow_snapshot_hash, project_id, experiment_id
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`, run.ID, nullableString(run.ParentRunID), run.TemplateID, run.Status,
		run.SubmittedAt.UTC().Format(time.RFC3339Nano), run.UpdatedAt.UTC().Format(time.RFC3339Nano),
		string(configJSON), run.ConfigPath, run.ManifestPath, run.ControlPath, run.OutputDir,
		nullableString(run.CheckpointPath), run.Launcher, string(devicesJSON), run.LastStep, run.LastEpoch, run.TotalTrainSteps,
		nullableString(run.WorkflowID), nullableString(run.WorkflowSnapshotHash),
		defaultScope(run.ProjectID), run.ExperimentID)
	if err != nil {
		return fmt.Errorf("insert run: %w", err)
	}
	return nil
}

func (s *Store) GetRun(ctx context.Context, id string) (Run, error) {
	row := s.db.QueryRowContext(ctx, `SELECT
		id, COALESCE(parent_run_id, ''), template_id, status, submitted_at,
		updated_at, started_at, finished_at, config_json, config_path,
		manifest_path, control_path, output_dir, COALESCE(checkpoint_path, ''),
		launcher, devices_json, COALESCE(process_id, 0), last_step, last_epoch, total_train_steps,
		COALESCE(error_message, ''), COALESCE(workflow_id, ''),
		COALESCE(workflow_snapshot_hash, ''), COALESCE(compiler_version, ''),
		COALESCE(project_id, 'default'), COALESCE(experiment_id, '')
		FROM runs WHERE id = ?`, id)
	return scanRun(row)
}

func (s *Store) ListRuns(ctx context.Context, limit int) ([]Run, error) {
	if limit <= 0 || limit > 1000 {
		limit = 100
	}
	rows, err := s.db.QueryContext(ctx, `SELECT
		id, COALESCE(parent_run_id, ''), template_id, status, submitted_at,
		updated_at, started_at, finished_at, config_json, config_path,
		manifest_path, control_path, output_dir, COALESCE(checkpoint_path, ''),
		launcher, devices_json, COALESCE(process_id, 0), last_step, last_epoch, total_train_steps,
		COALESCE(error_message, ''), COALESCE(workflow_id, ''),
		COALESCE(workflow_snapshot_hash, ''), COALESCE(compiler_version, ''),
		COALESCE(project_id, 'default'), COALESCE(experiment_id, '')
		FROM runs WHERE project_id = ? ORDER BY submitted_at DESC LIMIT ?`, DefaultProjectID, limit)
	if err != nil {
		return nil, fmt.Errorf("list runs: %w", err)
	}
	defer rows.Close()
	var result []Run
	for rows.Next() {
		run, scanErr := scanRun(rows)
		if scanErr != nil {
			return nil, scanErr
		}
		result = append(result, run)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate runs: %w", err)
	}
	return result, nil
}

// InsertWorkflow 保存一份不可变 workflow 快照.
func (s *Store) InsertWorkflow(ctx context.Context, item Workflow) error {
	if item.ID == "" {
		return errors.New("workflow id cannot be empty")
	}
	if item.SnapshotJSON == "" {
		return errors.New("workflow snapshot cannot be empty")
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO workflows (
			id, version, name, execution_profile, snapshot_json, snapshot_hash,
			created_at, updated_at, project_id, experiment_id
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`, item.ID, item.Version, item.Name, item.ExecutionProfile, item.SnapshotJSON,
		item.SnapshotHash, item.CreatedAt.UTC().Format(time.RFC3339Nano),
		item.UpdatedAt.UTC().Format(time.RFC3339Nano),
		defaultScope(item.ProjectID), item.ExperimentID)
	if err != nil {
		return fmt.Errorf("insert workflow: %w", err)
	}
	return nil
}

// GetWorkflow 读取一份 workflow 快照.
func (s *Store) GetWorkflow(ctx context.Context, id string) (Workflow, error) {
	row := s.db.QueryRowContext(ctx, `SELECT
		id, version, name, execution_profile, snapshot_json, snapshot_hash,
		created_at, updated_at, COALESCE(project_id, 'default'), COALESCE(experiment_id, '')
		FROM workflows WHERE id = ?`, id)
	return scanWorkflow(row)
}

// ListWorkflows 列出 workflow 元数据, 不返回 snapshot_json 以控制响应体积.
func (s *Store) ListWorkflows(ctx context.Context, limit int) ([]Workflow, error) {
	if limit <= 0 || limit > 500 {
		limit = 100
	}
	rows, err := s.db.QueryContext(ctx, `SELECT
		id, version, name, execution_profile, '', snapshot_hash, created_at, updated_at,
		COALESCE(project_id, 'default'), COALESCE(experiment_id, '')
		FROM workflows WHERE project_id = ? ORDER BY created_at DESC LIMIT ?`, DefaultProjectID, limit)
	if err != nil {
		return nil, fmt.Errorf("list workflows: %w", err)
	}
	defer rows.Close()
	result := make([]Workflow, 0)
	for rows.Next() {
		item, scanErr := scanWorkflow(rows)
		if scanErr != nil {
			return nil, scanErr
		}
		result = append(result, item)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate workflows: %w", err)
	}
	return result, nil
}

// SetCompilerVersion 记录 worker 实际使用的 compiler 版本.
func (s *Store) SetCompilerVersion(ctx context.Context, id, version string) error {
	if strings.TrimSpace(version) == "" {
		return nil
	}
	_, err := s.db.ExecContext(ctx, `UPDATE runs SET compiler_version = ?, updated_at = ? WHERE id = ?`,
		version, time.Now().UTC().Format(time.RFC3339Nano), id)
	if err != nil {
		return fmt.Errorf("set compiler version: %w", err)
	}
	return nil
}

func scanWorkflow(scanner interface{ Scan(...any) error }) (Workflow, error) {
	var item Workflow
	var created, updated string
	if err := scanner.Scan(
		&item.ID, &item.Version, &item.Name, &item.ExecutionProfile,
		&item.SnapshotJSON, &item.SnapshotHash, &created, &updated,
		&item.ProjectID, &item.ExperimentID,
	); err != nil {
		return Workflow{}, err
	}
	var err error
	if item.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
		return Workflow{}, err
	}
	if item.UpdatedAt, err = time.Parse(time.RFC3339Nano, updated); err != nil {
		return Workflow{}, err
	}
	return item, nil
}

func (s *Store) UpdateRunStatus(ctx context.Context, id, status, message string) error {
	now := time.Now().UTC().Format(time.RFC3339Nano)
	_, err := s.db.ExecContext(ctx, `UPDATE runs SET status = ?, updated_at = ?,
		error_message = CASE WHEN ? = '' THEN error_message ELSE ? END,
		finished_at = CASE WHEN ? IN (?, ?, ?, ?, ?) THEN COALESCE(finished_at, ?) ELSE finished_at END,
		started_at = CASE WHEN ? = ? THEN COALESCE(started_at, ?) ELSE started_at END
		WHERE id = ?`, status, now, message, message, status,
		StatusSucceeded, StatusFailed, StatusStopped, StatusKilled, StatusInterrupted, now,
		status, StatusRunning, now, id)
	if err != nil {
		return fmt.Errorf("update run status: %w", err)
	}
	return nil
}

func (s *Store) SetCheckpointPath(ctx context.Context, id, checkpointPath string) error {
	_, err := s.db.ExecContext(ctx, `UPDATE runs SET checkpoint_path = ?, updated_at = ? WHERE id = ?`, nullableString(checkpointPath), time.Now().UTC().Format(time.RFC3339Nano), id)
	if err != nil {
		return fmt.Errorf("set checkpoint path: %w", err)
	}
	return nil
}

// RefreshCheckpointPath applies discovery only if the runner has not updated the path during the scan.
func (s *Store) RefreshCheckpointPath(ctx context.Context, id, previous, checkpointPath string) error {
	_, err := s.db.ExecContext(ctx, `UPDATE runs SET checkpoint_path = ?, updated_at = ?
		WHERE id = ? AND COALESCE(checkpoint_path, '') = ?`, nullableString(checkpointPath), time.Now().UTC().Format(time.RFC3339Nano), id, previous)
	if err != nil {
		return fmt.Errorf("refresh checkpoint path: %w", err)
	}
	return nil
}

func (s *Store) SetProcess(ctx context.Context, id string, pid int) error {
	_, err := s.db.ExecContext(ctx, `UPDATE runs SET process_id = ?, updated_at = ? WHERE id = ?`, pid, time.Now().UTC().Format(time.RFC3339Nano), id)
	if err != nil {
		return fmt.Errorf("set run process: %w", err)
	}
	return nil
}

func (s *Store) UpdateProgress(ctx context.Context, id string, step, epoch, totalSteps int) error {
	_, err := s.db.ExecContext(ctx, `UPDATE runs SET last_step = MAX(last_step, ?),
		last_epoch = MAX(last_epoch, ?), total_train_steps = CASE WHEN ? > 0 THEN ? ELSE total_train_steps END,
		updated_at = ? WHERE id = ?`, step, epoch, totalSteps, totalSteps, time.Now().UTC().Format(time.RFC3339Nano), id)
	if err != nil {
		return fmt.Errorf("update run progress: %w", err)
	}
	return nil
}

func (s *Store) RecordEvent(ctx context.Context, event Event) (int64, error) {
	kind := MetricKind(event.Type)
	configured, hasConfig := event.Payload["validation_configured"].(bool)
	hasConfig = hasConfig && event.Type == "run_state" && event.Payload["state"] == "running"
	if event.RunID == "" || (kind == "" && !hasConfig) {
		return insertEvent(ctx, s.db, event)
	}

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()
	id, err := insertEvent(ctx, tx, event)
	if err != nil {
		return 0, err
	}
	if kind != "" {
		metrics, err := insertMetricEvent(ctx, tx, event, kind, id)
		if err != nil {
			return 0, err
		}
		deltas := map[[5]any]*rollupDelta{}
		collectRollup(deltas, event.RunID, kind, metrics, payloadInt(event.Payload["global_step"]), payloadInt(event.Payload["epoch"]), event.CreatedAt)
		if err := flushRollup(ctx, tx, deltas, s.rollupSel, s.rollupIns, s.rollupUpd); err != nil {
			return 0, err
		}
	}
	if hasConfig {
		if _, err := tx.ExecContext(ctx, `UPDATE runs SET validation_configured = ? WHERE id = ?`, configured, event.RunID); err != nil {
			return 0, fmt.Errorf("set validation configuration: %w", err)
		}
	}
	if err := tx.Commit(); err != nil {
		return 0, fmt.Errorf("commit run event: %w", err)
	}
	return id, nil
}

const eventInsertSQL = `INSERT INTO events(run_id, event_type, created_at, payload_json, reliable) VALUES (?, ?, ?, ?, ?)`

func insertEvent(ctx context.Context, writer interface {
	ExecContext(context.Context, string, ...any) (sql.Result, error)
}, event Event) (int64, error) {
	payload, err := json.Marshal(event.Payload)
	if err != nil {
		return 0, fmt.Errorf("marshal event payload: %w", err)
	}
	result, err := writer.ExecContext(ctx, eventInsertSQL, nullableString(event.RunID), event.Type, event.CreatedAt.UTC().Format(time.RFC3339Nano), string(payload), boolInt(event.Reliable))
	if err != nil {
		return 0, fmt.Errorf("insert event: %w", err)
	}
	return result.LastInsertId()
}

// ProgressUpdate 是批事务里折叠的 run 进度 (每 run 分别取最大 step 和 epoch).
type ProgressUpdate struct {
	Step  int
	Epoch int
}

// RecordEventsBatch 把一批事件放进单个事务: 逐条 insertEvent (+metric 样本),
// 再对每个 run 做一次进度 UPDATE. 返回与入参顺序对应的事件 ID.
func (s *Store) RecordEventsBatch(ctx context.Context, events []Event, progress map[string]ProgressUpdate) ([]int64, error) {
	ids, _, err := s.RecordEventBatchWithAlerts(ctx, events, progress, nil)
	return ids, err
}

// RecordEventBatchWithAlerts commits source events, rollups and resulting alerts together.
func (s *Store) RecordEventBatchWithAlerts(ctx context.Context, events []Event, progress map[string]ProgressUpdate, alerts []Event) ([]int64, []Event, error) {
	if len(events) == 0 {
		return []int64{}, nil, nil
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, nil, err
	}
	defer tx.Rollback()
	ids := make([]int64, 0, len(events))
	deltas := map[[5]any]*rollupDelta{}
	evWriter := stmtWriter{tx.StmtContext(ctx, s.eventStmt)}
	sampleWriter := stmtWriter{tx.StmtContext(ctx, s.sampleStmt)}
	for _, event := range events {
		id, err := insertEvent(ctx, evWriter, event)
		if err != nil {
			return nil, nil, err
		}
		if kind := MetricKind(event.Type); kind != "" {
			metrics, err := insertMetricEvent(ctx, sampleWriter, event, kind, id)
			if err != nil {
				return nil, nil, err
			}
			collectRollup(deltas, event.RunID, kind, metrics, payloadInt(event.Payload["global_step"]), payloadInt(event.Payload["epoch"]), event.CreatedAt)
		}
		ids = append(ids, id)
	}
	if len(deltas) > 0 {
		if err := flushRollup(ctx, tx, deltas, s.rollupSel, s.rollupIns, s.rollupUpd); err != nil {
			return nil, nil, err
		}
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	for runID, update := range progress {
		if _, err := tx.ExecContext(ctx, `UPDATE runs SET last_step = MAX(last_step, ?),
			last_epoch = MAX(last_epoch, ?), updated_at = ? WHERE id = ?`, update.Step, update.Epoch, now, runID); err != nil {
			return nil, nil, fmt.Errorf("batch update progress: %w", err)
		}
	}
	committed, err := insertAlerts(ctx, tx, alerts, false)
	if err != nil {
		return nil, nil, err
	}
	if err := tx.Commit(); err != nil {
		return nil, nil, fmt.Errorf("commit event batch: %w", err)
	}
	return ids, committed, nil
}

func (s *Store) ListSystemEvents(ctx context.Context, afterID int64, limit int) ([]Event, error) {
	if limit <= 0 || limit > 1000 {
		limit = 200
	}
	rows, err := s.db.QueryContext(ctx, `SELECT id, run_id, event_type, created_at, payload_json, reliable FROM events WHERE run_id IS NULL AND id > ? ORDER BY id LIMIT ?`, afterID, limit)
	if err != nil {
		return nil, fmt.Errorf("list system events: %w", err)
	}
	defer rows.Close()
	result := make([]Event, 0)
	for rows.Next() {
		var event Event
		var runID sql.NullString
		var created, payload string
		var reliable int
		if err := rows.Scan(&event.ID, &runID, &event.Type, &created, &payload, &reliable); err != nil {
			return nil, fmt.Errorf("scan system event: %w", err)
		}
		if event.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
			return nil, fmt.Errorf("parse system event time: %w", err)
		}
		if err := json.Unmarshal([]byte(payload), &event.Payload); err != nil {
			return nil, fmt.Errorf("decode system event: %w", err)
		}
		event.RunID = runID.String
		event.Reliable = reliable != 0
		result = append(result, event)
	}
	return result, rows.Err()
}

func (s *Store) LatestSystemSample(ctx context.Context) (time.Time, map[string]any, error) {
	var created, payload string
	if err := s.db.QueryRowContext(ctx, `SELECT created_at, payload_json FROM system_samples ORDER BY id DESC LIMIT 1`).Scan(&created, &payload); err != nil {
		return time.Time{}, nil, err
	}
	at, err := time.Parse(time.RFC3339Nano, created)
	if err != nil {
		return time.Time{}, nil, err
	}
	value := make(map[string]any)
	if err := json.Unmarshal([]byte(payload), &value); err != nil {
		return time.Time{}, nil, err
	}
	return at, value, nil
}

func (s *Store) RecordArtifact(ctx context.Context, artifact Artifact) error {
	metadata, err := json.Marshal(artifact.Metadata)
	if err != nil {
		return fmt.Errorf("marshal artifact metadata: %w", err)
	}
	_, err = s.db.ExecContext(ctx, `INSERT INTO artifacts(run_id, kind, relative_path, created_at, size_bytes, metadata_json) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, relative_path) DO UPDATE SET kind = CASE WHEN artifacts.kind = 'preview' AND excluded.kind = 'image' THEN artifacts.kind ELSE excluded.kind END,
		created_at = excluded.created_at,
		size_bytes = excluded.size_bytes,
		metadata_json = json_patch(COALESCE(artifacts.metadata_json, '{}'), excluded.metadata_json)`, artifact.RunID, artifact.Kind, artifact.RelativePath, artifact.CreatedAt.UTC().Format(time.RFC3339Nano), artifact.SizeBytes, string(metadata))
	if err != nil {
		return fmt.Errorf("insert artifact: %w", err)
	}
	return nil
}

func (s *Store) ListArtifacts(ctx context.Context, runID string) ([]Artifact, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT id, kind, relative_path, created_at, size_bytes, metadata_json FROM artifacts WHERE run_id = ? ORDER BY created_at DESC`, runID)
	if err != nil {
		return nil, fmt.Errorf("list artifacts: %w", err)
	}
	defer rows.Close()
	result := make([]Artifact, 0)
	for rows.Next() {
		var artifact Artifact
		var created, metadata string
		artifact.RunID = runID
		if err := rows.Scan(&artifact.ID, &artifact.Kind, &artifact.RelativePath, &created, &artifact.SizeBytes, &metadata); err != nil {
			return nil, fmt.Errorf("scan artifact: %w", err)
		}
		if artifact.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
			return nil, fmt.Errorf("parse artifact time: %w", err)
		}
		if err := json.Unmarshal([]byte(metadata), &artifact.Metadata); err != nil {
			return nil, fmt.Errorf("decode artifact metadata: %w", err)
		}
		result = append(result, artifact)
	}
	return result, rows.Err()
}

func (s *Store) RecordSystemSample(ctx context.Context, createdAt time.Time, payload map[string]any) error {
	encoded, err := json.Marshal(payload)
	if err != nil {
		return fmt.Errorf("marshal system sample: %w", err)
	}
	_, err = s.db.ExecContext(ctx, `INSERT INTO system_samples(created_at, payload_json) VALUES (?, ?)`, createdAt.UTC().Format(time.RFC3339Nano), string(encoded))
	if err != nil {
		return fmt.Errorf("insert system sample: %w", err)
	}
	return nil
}

// SystemSample 是一次主机遥测落盘记录, payload 与 SSE system 事件一致.
type SystemSample struct {
	CreatedAt time.Time
	Payload   map[string]any
}

// ListSystemSamples 返回 since 之后 (含) 的遥测样本, 按时间升序, 最多 limit 条.
func (s *Store) ListSystemSamples(ctx context.Context, since time.Time, limit int) ([]SystemSample, error) {
	if limit <= 0 || limit > 20000 {
		limit = 20000
	}
	rows, err := s.db.QueryContext(ctx, `SELECT created_at, payload_json FROM system_samples WHERE created_at >= ? ORDER BY id LIMIT ?`, since.UTC().Format(time.RFC3339Nano), limit)
	if err != nil {
		return nil, fmt.Errorf("list system samples: %w", err)
	}
	defer rows.Close()
	result := make([]SystemSample, 0)
	for rows.Next() {
		var sample SystemSample
		var created, payload string
		if err := rows.Scan(&created, &payload); err != nil {
			return nil, fmt.Errorf("scan system sample: %w", err)
		}
		if sample.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
			return nil, fmt.Errorf("parse system sample time: %w", err)
		}
		if err := json.Unmarshal([]byte(payload), &sample.Payload); err != nil {
			return nil, fmt.Errorf("decode system sample: %w", err)
		}
		result = append(result, sample)
	}
	return result, rows.Err()
}

// PruneSystemSamples 删除 before 之前的遥测样本, 返回删除行数.
func (s *Store) PruneSystemSamples(ctx context.Context, before time.Time) (int64, error) {
	result, err := s.db.ExecContext(ctx, `DELETE FROM system_samples WHERE created_at < ?`, before.UTC().Format(time.RFC3339Nano))
	if err != nil {
		return 0, fmt.Errorf("prune system samples: %w", err)
	}
	return result.RowsAffected()
}

func (s *Store) ListEvents(ctx context.Context, runID string, afterID int64, limit int) ([]Event, error) {
	if limit <= 0 || limit > 1001 {
		limit = 200
	}
	return s.readRunEvents(ctx, `SELECT id, run_id, event_type, created_at, payload_json, reliable FROM events WHERE run_id = ? AND id > ? ORDER BY id LIMIT ?`, runID, afterID, limit)
}

func (s *Store) RecentRunLogs(ctx context.Context, runID string, limit int) ([]Event, error) {
	return s.readRunEvents(ctx, `SELECT * FROM (SELECT id, run_id, event_type, created_at, payload_json, reliable FROM events WHERE run_id = ? AND event_type = 'log' ORDER BY id DESC LIMIT ?) ORDER BY id`, runID, limit)
}

func (s *Store) readRunEvents(ctx context.Context, query string, args ...any) ([]Event, error) {
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("list events: %w", err)
	}
	defer rows.Close()
	result := make([]Event, 0)
	for rows.Next() {
		var event Event
		var runID sql.NullString
		var created string
		var payload string
		var reliable int
		if err := rows.Scan(&event.ID, &runID, &event.Type, &created, &payload, &reliable); err != nil {
			return nil, fmt.Errorf("scan event: %w", err)
		}
		if event.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
			return nil, fmt.Errorf("parse event time: %w", err)
		}
		if err := json.Unmarshal([]byte(payload), &event.Payload); err != nil {
			return nil, fmt.Errorf("decode event payload: %w", err)
		}
		event.RunID = runID.String
		event.Reliable = reliable != 0
		result = append(result, event)
	}
	return result, rows.Err()
}

func scanRun(scanner interface{ Scan(...any) error }) (Run, error) {
	var run Run
	var submitted, updated string
	var started, finished sql.NullString
	var config, devices string
	if err := scanner.Scan(
		&run.ID, &run.ParentRunID, &run.TemplateID, &run.Status, &submitted,
		&updated, &started, &finished, &config, &run.ConfigPath,
		&run.ManifestPath, &run.ControlPath, &run.OutputDir, &run.CheckpointPath,
		&run.Launcher, &devices, &run.ProcessID, &run.LastStep, &run.LastEpoch, &run.TotalTrainSteps,
		&run.ErrorMessage, &run.WorkflowID, &run.WorkflowSnapshotHash,
		&run.CompilerVersion, &run.ProjectID, &run.ExperimentID,
	); err != nil {
		return Run{}, err
	}
	var err error
	if run.SubmittedAt, err = time.Parse(time.RFC3339Nano, submitted); err != nil {
		return Run{}, err
	}
	if run.UpdatedAt, err = time.Parse(time.RFC3339Nano, updated); err != nil {
		return Run{}, err
	}
	if started.Valid {
		value, parseErr := time.Parse(time.RFC3339Nano, started.String)
		if parseErr != nil {
			return Run{}, parseErr
		}
		run.StartedAt = &value
	}
	if finished.Valid {
		value, parseErr := time.Parse(time.RFC3339Nano, finished.String)
		if parseErr != nil {
			return Run{}, parseErr
		}
		run.FinishedAt = &value
	}
	if err := json.Unmarshal([]byte(config), &run.ConfigJSON); err != nil {
		return Run{}, err
	}
	if err := json.Unmarshal([]byte(devices), &run.Devices); err != nil {
		return Run{}, err
	}
	return run, nil
}

func nullableString(value string) any {
	if strings.TrimSpace(value) == "" {
		return nil
	}
	return value
}

// DefaultProjectID 是迁移后历史数据归属的项目, 不含作用域参数的旧接口只读写它.
const DefaultProjectID = "default"

func defaultScope(projectID string) string {
	if strings.TrimSpace(projectID) == "" {
		return DefaultProjectID
	}
	return projectID
}

func boolInt(value bool) int {
	if value {
		return 1
	}
	return 0
}

func SortRuns(runs []Run) {
	sort.Slice(runs, func(i, j int) bool {
		return runs[i].SubmittedAt.After(runs[j].SubmittedAt)
	})
}

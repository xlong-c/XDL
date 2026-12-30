package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"time"
)

// Project 是一条本机项目绑定. 项目根保存代码与实验定义, 产物根保存运行证据.
type Project struct {
	ID          string
	Name        string
	ProjectRoot string
	OutputRoot  string
	Environment string
	CreatedAt   time.Time
	UpdatedAt   time.Time
}

// Experiment 是项目内可编辑的实验定义. WorkflowID 指向最近一次保存的快照.
type Experiment struct {
	ID         string
	ProjectID  string
	Name       string
	Purpose    string
	Notes      string
	Revision   int
	WorkflowID string
	SourceKind string
	SourcePath string
	CreatedAt  time.Time
	UpdatedAt  time.Time
}

var ErrRevisionConflict = errors.New("experiment revision conflict")
var ErrExperimentNotFound = errors.New("experiment not found")
var ErrProjectNotFound = errors.New("project not found")

// EnsureDefaultProject 幂等创建默认项目, 历史数据通过 project_id='default' 归属到这里.
// 已存在时保留用户当前的名称与目录绑定, 不覆盖.
func (s *Store) EnsureDefaultProject(ctx context.Context, project Project) (Project, error) {
	if strings.TrimSpace(project.ID) == "" {
		project.ID = DefaultProjectID
	}
	now := time.Now().UTC()
	if project.CreatedAt.IsZero() {
		project.CreatedAt = now
	}
	if project.UpdatedAt.IsZero() {
		project.UpdatedAt = now
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO projects (id, name, project_root, output_root, environment, created_at, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO NOTHING
	`, project.ID, project.Name, project.ProjectRoot, project.OutputRoot, project.Environment,
		project.CreatedAt.UTC().Format(time.RFC3339Nano), project.UpdatedAt.UTC().Format(time.RFC3339Nano))
	if err != nil {
		return Project{}, fmt.Errorf("ensure default project: %w", err)
	}
	return s.GetProject(ctx, project.ID)
}

func (s *Store) InsertProject(ctx context.Context, project Project) error {
	if strings.TrimSpace(project.ID) == "" {
		return errors.New("project id cannot be empty")
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO projects (id, name, project_root, output_root, environment, created_at, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)
	`, project.ID, project.Name, project.ProjectRoot, project.OutputRoot, project.Environment,
		project.CreatedAt.UTC().Format(time.RFC3339Nano), project.UpdatedAt.UTC().Format(time.RFC3339Nano))
	if err != nil {
		return fmt.Errorf("insert project: %w", err)
	}
	return nil
}

func (s *Store) GetProject(ctx context.Context, id string) (Project, error) {
	row := s.db.QueryRowContext(ctx, `SELECT
		id, name, project_root, output_root, COALESCE(environment, ''),
		created_at, updated_at
		FROM projects WHERE id = ?`, id)
	project, err := scanProject(row)
	if errors.Is(err, sql.ErrNoRows) {
		return Project{}, ErrProjectNotFound
	}
	return project, err
}

// GetProjectByProjectRoot 用于打开目录时定位已绑定项目.
func (s *Store) GetProjectByProjectRoot(ctx context.Context, root string) (Project, error) {
	row := s.db.QueryRowContext(ctx, `SELECT
		id, name, project_root, output_root, COALESCE(environment, ''),
		created_at, updated_at
		FROM projects WHERE project_root = ?`, root)
	project, err := scanProject(row)
	if errors.Is(err, sql.ErrNoRows) {
		return Project{}, ErrProjectNotFound
	}
	return project, err
}

func (s *Store) ListProjects(ctx context.Context) ([]Project, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT
		id, name, project_root, output_root, COALESCE(environment, ''),
		created_at, updated_at
		FROM projects ORDER BY created_at ASC, id ASC`)
	if err != nil {
		return nil, fmt.Errorf("list projects: %w", err)
	}
	defer rows.Close()
	result := make([]Project, 0)
	for rows.Next() {
		project, scanErr := scanProject(rows)
		if scanErr != nil {
			return nil, scanErr
		}
		result = append(result, project)
	}
	return result, rows.Err()
}

func (s *Store) UpdateProject(ctx context.Context, project Project) error {
	result, err := s.db.ExecContext(ctx, `UPDATE projects SET
		name = ?, output_root = ?, environment = ?, updated_at = ?
		WHERE id = ?`,
		project.Name, project.OutputRoot, project.Environment,
		project.UpdatedAt.UTC().Format(time.RFC3339Nano), project.ID)
	if err != nil {
		return fmt.Errorf("update project: %w", err)
	}
	affected, err := result.RowsAffected()
	if err != nil {
		return fmt.Errorf("inspect project update: %w", err)
	}
	if affected == 0 {
		return ErrProjectNotFound
	}
	return nil
}

func scanProject(scanner interface{ Scan(...any) error }) (Project, error) {
	var project Project
	var created, updated string
	if err := scanner.Scan(
		&project.ID, &project.Name, &project.ProjectRoot, &project.OutputRoot,
		&project.Environment, &created, &updated,
	); err != nil {
		return Project{}, err
	}
	var err error
	if project.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
		return Project{}, err
	}
	if project.UpdatedAt, err = time.Parse(time.RFC3339Nano, updated); err != nil {
		return Project{}, err
	}
	return project, nil
}

func (s *Store) InsertExperiment(ctx context.Context, experiment Experiment) error {
	if strings.TrimSpace(experiment.ID) == "" {
		return errors.New("experiment id cannot be empty")
	}
	if experiment.Revision <= 0 {
		experiment.Revision = 1
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO experiments (
			id, project_id, name, purpose, notes, revision, workflow_id,
			source_kind, source_path, created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`, experiment.ID, experiment.ProjectID, experiment.Name, experiment.Purpose, experiment.Notes,
		experiment.Revision, experiment.WorkflowID, experiment.SourceKind, experiment.SourcePath,
		experiment.CreatedAt.UTC().Format(time.RFC3339Nano),
		experiment.UpdatedAt.UTC().Format(time.RFC3339Nano))
	if err != nil {
		return fmt.Errorf("insert experiment: %w", err)
	}
	return nil
}

func (s *Store) GetExperiment(ctx context.Context, id string) (Experiment, error) {
	row := s.db.QueryRowContext(ctx, experimentSelect+` WHERE id = ?`, id)
	experiment, err := scanExperiment(row)
	if errors.Is(err, sql.ErrNoRows) {
		return Experiment{}, ErrExperimentNotFound
	}
	return experiment, err
}

func (s *Store) ListExperiments(ctx context.Context, projectID string) ([]Experiment, error) {
	rows, err := s.db.QueryContext(ctx, experimentSelect+` WHERE project_id = ? ORDER BY created_at ASC, id ASC`, projectID)
	if err != nil {
		return nil, fmt.Errorf("list experiments: %w", err)
	}
	defer rows.Close()
	result := make([]Experiment, 0)
	for rows.Next() {
		experiment, scanErr := scanExperiment(rows)
		if scanErr != nil {
			return nil, scanErr
		}
		result = append(result, experiment)
	}
	return result, rows.Err()
}

// UpdateExperiment 用 expected_revision 做乐观并发控制; 冲突时不写入任何字段.
func (s *Store) UpdateExperiment(ctx context.Context, experiment Experiment, expectedRevision int) (Experiment, error) {
	if expectedRevision <= 0 {
		return Experiment{}, errors.New("expected_revision must be positive")
	}
	if experiment.Revision <= expectedRevision {
		experiment.Revision = expectedRevision + 1
	}
	result, err := s.db.ExecContext(ctx, `
		UPDATE experiments SET
			name = ?, purpose = ?, notes = ?, revision = ?, workflow_id = ?,
			source_kind = ?, source_path = ?, updated_at = ?
		WHERE id = ? AND project_id = ? AND revision = ?
	`, experiment.Name, experiment.Purpose, experiment.Notes, experiment.Revision, experiment.WorkflowID,
		experiment.SourceKind, experiment.SourcePath,
		experiment.UpdatedAt.UTC().Format(time.RFC3339Nano),
		experiment.ID, experiment.ProjectID, expectedRevision)
	if err != nil {
		return Experiment{}, fmt.Errorf("update experiment: %w", err)
	}
	affected, err := result.RowsAffected()
	if err != nil {
		return Experiment{}, fmt.Errorf("inspect experiment update: %w", err)
	}
	if affected == 0 {
		current, getErr := s.GetExperiment(ctx, experiment.ID)
		if getErr != nil {
			return Experiment{}, getErr
		}
		return current, ErrRevisionConflict
	}
	return s.GetExperiment(ctx, experiment.ID)
}

func experimentSelectColumns() string {
	return `SELECT
		id, project_id, name, purpose, notes, revision, workflow_id,
		source_kind, source_path, created_at, updated_at
		FROM experiments`
}

var experimentSelect = experimentSelectColumns()

func scanExperiment(scanner interface{ Scan(...any) error }) (Experiment, error) {
	var experiment Experiment
	var created, updated string
	if err := scanner.Scan(
		&experiment.ID, &experiment.ProjectID, &experiment.Name, &experiment.Purpose,
		&experiment.Notes, &experiment.Revision, &experiment.WorkflowID,
		&experiment.SourceKind, &experiment.SourcePath, &created, &updated,
	); err != nil {
		return Experiment{}, err
	}
	var err error
	if experiment.CreatedAt, err = time.Parse(time.RFC3339Nano, created); err != nil {
		return Experiment{}, err
	}
	if experiment.UpdatedAt, err = time.Parse(time.RFC3339Nano, updated); err != nil {
		return Experiment{}, err
	}
	return experiment, nil
}

// ListWorkflowsByProject 按项目作用域列出快照元数据.
func (s *Store) ListWorkflowsByProject(ctx context.Context, projectID string, limit int) ([]Workflow, error) {
	if limit <= 0 || limit > 500 {
		limit = 100
	}
	rows, err := s.db.QueryContext(ctx, `SELECT
		id, version, name, execution_profile, '', snapshot_hash, created_at, updated_at,
		COALESCE(project_id, 'default'), COALESCE(experiment_id, '')
		FROM workflows WHERE project_id = ? ORDER BY created_at DESC LIMIT ?`, projectID, limit)
	if err != nil {
		return nil, fmt.Errorf("list project workflows: %w", err)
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
	return result, rows.Err()
}

// ListRunsByProject 按项目与可选实验过滤运行.
func (s *Store) ListRunsByProject(ctx context.Context, projectID, experimentID string, limit int) ([]Run, error) {
	if limit <= 0 || limit > 1000 {
		limit = 100
	}
	return s.listProjectRuns(ctx, projectID, experimentID, limit)
}

// ExperimentRuns returns the complete history for a single experiment.
func (s *Store) ExperimentRuns(ctx context.Context, projectID, experimentID string) ([]Run, error) {
	if experimentID == "" {
		return nil, fmt.Errorf("experiment ID is required")
	}
	return s.listProjectRuns(ctx, projectID, experimentID, 0)
}

func (s *Store) listProjectRuns(ctx context.Context, projectID, experimentID string, limit int) ([]Run, error) {
	return s.queryProjectRuns(ctx, projectID, experimentID, RunHistoryFilter{}, limit)
}

type RunHistoryFilter struct {
	Query, Status, Template string
	BeforeTime, BeforeID    string
}

// RunHistoryPage reads a bounded page in descending submission order.
func (s *Store) RunHistoryPage(ctx context.Context, projectID, experimentID string, filter RunHistoryFilter, limit int) ([]Run, bool, error) {
	if limit < 1 || limit > 100 {
		return nil, false, fmt.Errorf("history page size must be between 1 and 100")
	}
	runs, err := s.queryProjectRuns(ctx, projectID, experimentID, filter, limit+1)
	if err != nil {
		return nil, false, err
	}
	if len(runs) > limit {
		return runs[:limit], true, nil
	}
	return runs, false, nil
}

func (s *Store) queryProjectRuns(ctx context.Context, projectID, experimentID string, filter RunHistoryFilter, limit int) ([]Run, error) {
	query := `SELECT
		id, COALESCE(parent_run_id, ''), template_id, status, submitted_at,
		updated_at, started_at, finished_at, config_json, config_path,
		manifest_path, control_path, output_dir, COALESCE(checkpoint_path, ''),
		launcher, devices_json, COALESCE(process_id, 0), last_step, last_epoch, total_train_steps,
		COALESCE(error_message, ''), COALESCE(workflow_id, ''),
		COALESCE(workflow_snapshot_hash, ''), COALESCE(compiler_version, ''),
		COALESCE(project_id, 'default'), COALESCE(experiment_id, '')
		FROM runs WHERE project_id = ?`
	args := []any{projectID}
	if experimentID != "" {
		query += ` AND experiment_id = ?`
		args = append(args, experimentID)
	}
	if filter.Query != "" {
		query += ` AND (instr(lower(id), lower(?)) > 0 OR instr(lower(COALESCE(json_extract(config_json, '$.name'), json_extract(config_json, '$.workflow_name'), template_id)), lower(?)) > 0)`
		args = append(args, filter.Query, filter.Query)
	}
	if filter.Status != "" {
		query += ` AND status = ?`
		args = append(args, filter.Status)
	}
	if filter.Template != "" {
		query += ` AND template_id = ?`
		args = append(args, filter.Template)
	}
	if filter.BeforeTime != "" {
		query += ` AND (submitted_at, id) < (?, ?)`
		args = append(args, filter.BeforeTime, filter.BeforeID)
	}
	query += ` ORDER BY submitted_at DESC, id DESC`
	if limit > 0 {
		query += ` LIMIT ?`
		args = append(args, limit)
	}
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("list project runs: %w", err)
	}
	defer rows.Close()
	result := make([]Run, 0)
	for rows.Next() {
		run, scanErr := scanRun(rows)
		if scanErr != nil {
			return nil, scanErr
		}
		result = append(result, run)
	}
	return result, rows.Err()
}

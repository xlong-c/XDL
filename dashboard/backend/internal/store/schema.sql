CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    parent_run_id TEXT,
    template_id TEXT NOT NULL,
    status TEXT NOT NULL,
    submitted_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    config_json TEXT NOT NULL,
    config_path TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    control_path TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    checkpoint_path TEXT,
    launcher TEXT NOT NULL,
    devices_json TEXT NOT NULL,
    process_id INTEGER,
    last_step INTEGER NOT NULL DEFAULT 0,
    last_epoch INTEGER NOT NULL DEFAULT 0,
    total_train_steps INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    workflow_id TEXT,
    workflow_snapshot_hash TEXT,
    compiler_version TEXT,
    validation_configured INTEGER,
    project_id TEXT NOT NULL DEFAULT 'default',
    experiment_id TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_runs_queue ON runs(status, submitted_at);
CREATE INDEX IF NOT EXISTS idx_runs_parent ON runs(parent_run_id);

CREATE TABLE IF NOT EXISTS run_supervisors (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE RESTRICT,
    version INTEGER NOT NULL,
    generation TEXT NOT NULL,
    boot_id TEXT NOT NULL,
    supervisor_pid INTEGER NOT NULL DEFAULT 0,
    supervisor_start TEXT NOT NULL DEFAULT '',
    worker_pid INTEGER NOT NULL DEFAULT 0,
    worker_start TEXT NOT NULL DEFAULT '',
    pgid INTEGER NOT NULL DEFAULT 0,
    released INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_supervisors_held ON run_supervisors(run_id) WHERE released = 0;

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    reliable INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_events_run_id ON events(run_id, id);
CREATE INDEX IF NOT EXISTS idx_events_alerts ON events(id) WHERE event_type = 'alert';
CREATE INDEX IF NOT EXISTS idx_events_run_alerts ON events(run_id) WHERE event_type = 'alert';

CREATE TABLE IF NOT EXISTS metric_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    global_step INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    sample_kind TEXT NOT NULL DEFAULT 'legacy',
    source_event_id INTEGER REFERENCES events(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_metrics_run_step ON metric_samples(run_id, global_step);

-- Phase 2: 三级固定桶预聚合 (64 / 1024 / 16384 step). 写入时增量维护,
-- overview/对比读取只扫 <=1600 桶, 成本与原始历史长度无关.
-- step/value/epoch/created_at 取桶内最后一条 (单写者按 step 有序);
-- min/max/count/sum 保留桶内极值与统计, 供包络降采样与后续 band 显示.
CREATE TABLE IF NOT EXISTS metric_rollup (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    sample_kind TEXT NOT NULL,
    name TEXT NOT NULL,
    level INTEGER NOT NULL,
    bucket INTEGER NOT NULL,
    step INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    value REAL NOT NULL,
    count INTEGER NOT NULL,
    sum REAL NOT NULL,
    min REAL NOT NULL,
    max REAL NOT NULL,
    min_step INTEGER NOT NULL,
    max_step INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, sample_kind, name, level, bucket)
);

CREATE TABLE IF NOT EXISTS system_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_system_samples_created ON system_samples(created_at);

CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    size_bytes INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(run_id, relative_path)
);

CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id, created_at);

CREATE TABLE IF NOT EXISTS workflows (
    id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    name TEXT NOT NULL,
    execution_profile TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    snapshot_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    project_id TEXT NOT NULL DEFAULT 'default',
    experiment_id TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_workflows_created ON workflows(created_at DESC);

-- 项目绑定只保存本机绝对路径; 可移植描述在项目根 xdl.project.yaml, 不写绝对路径.
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    project_root TEXT NOT NULL,
    output_root TEXT NOT NULL,
    environment TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_project_root ON projects(project_root);
CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_output_root ON projects(output_root);

-- experiment 是项目内可编辑定义; 每次排队由 workflows 冻结不可变快照.
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    purpose TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL DEFAULT 1,
    workflow_id TEXT NOT NULL DEFAULT '',
    source_kind TEXT NOT NULL DEFAULT '',
    source_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_experiments_name ON experiments(project_id, name);
CREATE INDEX IF NOT EXISTS idx_experiments_project ON experiments(project_id, created_at DESC);

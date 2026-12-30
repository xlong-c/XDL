import type { NodeCatalog } from './workflow/catalog'
import type {
  WorkflowIssue,
  WorkflowRecord,
  WorkflowSnapshot,
  ValidateResponse,
} from './workflow/types'

export type ComponentMetadata = {
  kind: string
  target: string
  source: 'builtin' | 'registry' | 'module'
  available: boolean
  parameters?: {
    name: string
    kind: string
    required: boolean
    annotation?: string
    has_default?: boolean
    default?: string | number | boolean | null
  }[]
}

export type TemplateField = {
  path: string
  type: 'string' | 'integer' | 'number' | 'boolean' | 'data_directory'
  label: string
  default?: string | number | boolean
  min?: number
  max?: number
  required?: boolean
  options?: string[]
}

export type Template = {
  id: string
  revision?: string
  editable_defaults_yaml?: string
  label: string
  summary: string
  version: number
  requires_gpu: boolean
  fields: TemplateField[]
}

export type RunConfig = {
  accelerator?: 'cpu' | 'cuda' | 'xpu' | 'auto'
  submitted_parameters?: Record<string, unknown>
  resolved_parameters?: Record<string, unknown>
  name?: string
  workflow_id?: string
  workflow_name?: string
  workflow_snapshot_hash?: string
  execution_profile?: string
  script_path?: string
  script_sha256?: string
  rerun_from_run_id?: string
  max_epochs?: number
}

export type FailureDigest = {
  exception_type: string
  stderr_tail: string
  last_batch?: { global_step?: number; epoch?: number }
}

export type Run = {
  id: string
  source?: string // Server-configured peer name; omitted for local runs.
  parent_run_id?: string
  template_id: string
  status: string
  queue_position?: number
  estimated_start?: string
  submitted_at: string
  updated_at: string
  started_at?: string
  finished_at?: string
  devices: number[]
  launcher: string
  process_id?: number
  last_step: number
  last_epoch: number
  total_train_steps?: number
  checkpoint_path?: string
  output_dir: string
  error_message?: string
  failure_digest?: FailureDigest
  config?: RunConfig
  workflow_id?: string
  workflow_snapshot_hash?: string
  compiler_version?: string
  project_id?: string
  experiment_id?: string
}

export type Project = {
  id: string
  name: string
  project_root: string
  output_root: string
  environment?: string
  created_at: string
  updated_at: string
  experiment_count: number
  run_count: number
  default?: boolean
}

export type Experiment = {
  id: string
  project_id: string
  name: string
  purpose: string
  notes: string
  revision: number
  workflow_id?: string
  workflow_snapshot_hash?: string
  source_kind?: string
  source_path?: string
  created_at: string
  updated_at: string
  workflow?: WorkflowSnapshot
}

export type DirectoryEntry = {
  name: string
  path: string
  is_dir: boolean
  writable: boolean
  project_id?: string
  mount_point?: string
}

export type DirectoryListing = {
  path: string
  parent?: string
  roots: DirectoryEntry[]
  entries: DirectoryEntry[]
  free_bytes?: number
  writable: boolean
  error?: string
}

export type PathCheck = {
  path: string
  exists: boolean
  directory: boolean
  writable: boolean
  free_bytes?: number
  issues?: string[]
}

export type PreflightConflict = {
  field: string
  code: string
  message: string
  path?: string
  owner?: string
}

export type PreflightResult = {
  valid: boolean
  project_root: PathCheck
  output_root: PathCheck
  conflicts?: PreflightConflict[]
  data_roots?: PathCheck[]
}

export type ProjectFileEntry = {
  name: string
  path: string
  kind: 'directory' | 'file'
  size?: number
}

export type ProjectFileContent = {
  path: string
  kind: 'text' | 'binary'
  size: number
  sha256: string
  text?: string
  truncated?: boolean
  language?: string
}

export type ExportFileInfo = {
  path: string
  sha256: string
  size: number
}

export type ExportResponse = {
  ok: boolean
  mode: string
  package_dir: string
  entrypoint: string
  files: ExportFileInfo[]
  issues: WorkflowIssue[]
  execution_profile: string
  snapshot_hash: string
  dry_run: boolean
  version: number
  preview?: Record<string, string>
}

export type YAMLResponse = {
  ok: boolean
  available: boolean
  yaml?: string
  config?: Record<string, unknown>
  issues: WorkflowIssue[]
}

export type ImportResponse = {
  ok: boolean
  source_format: string
  snapshot?: WorkflowSnapshot
  issues: WorkflowIssue[]
  differences?: Array<{ path: string; yaml: unknown; graph: unknown }>
  unsupported?: string[]
  effective?: Record<string, unknown>
  applied?: boolean
  experiment?: Experiment
}

export type ScriptComponentInfo = {
  id: string
  kind: string
  target: string
  params: Record<string, unknown>
  line_start: number
  line_end: number
  source: string
  status: string
  dependencies: string[]
}

export type ScriptUnresolvedInfo = {
  code: string
  reason: string
  line_start: number
  line_end: number
  source: string
  blocking: boolean
  bound_target?: string
}

export type ScriptAnalysis = {
  ok: boolean
  path: string
  sha256: string
  components: ScriptComponentInfo[]
  unresolved: ScriptUnresolvedInfo[]
  issues: Array<{ code: string; level: string; message: string; line?: number; column?: number }>
  can_run: boolean
  summary: { lines: number; recognized: number; unresolved: number; side_effects?: number; dynamic_branches?: number }
  config_ir?: ImportResponse
}

export type DashboardEvent = {
  id: number
  run_id: string
  type: string
  created_at: string
  payload: Record<string, any>
  reliable: boolean
}

export type Artifact = {
  kind: string
  path: string
  created_at: string
  size_bytes?: number | null
  resume_allowed?: boolean
  delete_allowed?: boolean
  url?: string
  metadata?: Record<string, unknown>
}

export type ReportContent = {
  path: string
  format: 'markdown' | 'json'
  content: string
  size_bytes: number
  modified_at: string
}

export type ArtifactList = {
  artifacts: Artifact[]
  checkpoint_path?: string
  total_size_bytes: number
  unknown_size_count: number
}

export type SampleKind = 'train_step' | 'train_epoch' | 'validation_epoch' | 'legacy'
export type MetricSeries = { sample_kind: SampleKind; name: string }
export type MetricSample = {
  id: number
  source_event_id: number | null
  sample_kind: SampleKind
  created_at: string
  global_step: number
  epoch: number
  metrics: Record<string, number>
}
export type MetricPoint = { global_step: number; epoch: number; value: number | null; created_at?: string }
export type MetricTrend = MetricSeries & { points: MetricPoint[] }
export type ValidationValues = {
  latest: MetricPoint
  best: MetricPoint
  latest_kind: SampleKind
  best_kind: SampleKind
}
export type MetricSnapshot = {
  snapshot_event_id: number
  validation_configured: boolean | null
  last_validation: MetricSample | null
  validation: Record<string, ValidationValues>
  from_step: number | null
  to_step: number | null
  available_series: MetricSeries[]
  metrics: MetricSample[]
  trends: MetricTrend[]
}
export type MetricQuery = {
  view: 'recent' | 'overview'
  from?: number
  to?: number
  series?: string[]
}

function metricParams(query: MetricQuery): URLSearchParams {
  const params = new URLSearchParams({ view: query.view })
  if (query.from !== undefined) params.set('from_step', String(query.from))
  if (query.to !== undefined) params.set('to_step', String(query.to))
  for (const key of query.series ?? []) params.append('series', key)
  return params
}

export type SystemSnapshot = {
  timestamp?: string
  cpu_percent?: number
  memory?: { total: number; used: number; available: number; percent: number }
  disk?: { total: number; used: number; free: number; percent: number }
  gpus?: Array<{
    index: number
    accelerator?: 'cuda' | 'xpu'
    name?: string
    utilization?: number
    memory_utilization?: number
    memory_used_mib?: number
    memory_total_mib?: number
    temperature_c?: number
    power_w?: number
  }>
  processes?: { count: number; rss_bytes: number; cpu_percent: number }
  disk_io?: { read_bytes_per_sec: number; write_bytes_per_sec: number }
  network?: { bytes_sent_per_sec: number; bytes_recv_per_sec: number }
}

export type TbRunInfo = { name: string; tags: string[]; raw_count: number; files: number }
export type TbRunSnapshot = {
  name: string
  available_series: MetricSeries[]
  trends: MetricTrend[]
}

export type HostHistoryField = { points: [number, number][]; stats: GpuStat }
export type HostHistory = {
  window: GpuHistoryWindow
  from: string
  to: string
  sample_count: number
  fields: Record<string, HostHistoryField>
}

export type GpuHistoryWindow = '60s' | '5m' | '30m' | '6h'
export type GpuStat = { min: number; avg: number; max: number }
/** 点顺序: unix_ms, utilization, memory_used_mib, temperature_c, power_w. */
export type GpuHistoryPoint = [number, number, number, number, number]
export type GpuHistorySeries = {
  index: number
  accelerator?: 'cuda' | 'xpu'
  points: GpuHistoryPoint[]
  stats: Partial<Record<'utilization' | 'memory_used_mib' | 'temperature_c' | 'power_w', GpuStat>>
}
export type GpuHistory = {
  window: GpuHistoryWindow
  from: string
  to: string
  sample_count: number
  gpus: GpuHistorySeries[]
}

/** 工作流请求失败时携带服务端返回的可定位问题. */
export class WorkflowRequestError extends Error {
  readonly issues: WorkflowIssue[]

  constructor(message: string, issues: WorkflowIssue[]) {
    super(message)
    this.name = 'WorkflowRequestError'
    this.issues = issues
  }
}

/** 项目/目录 API 失败时保留字段和预检明细, 供表单就地显示. */
export class ApiRequestError extends Error {
  readonly code: string
  readonly field?: string
  readonly preflight?: PreflightResult

  constructor(message: string, code = 'request_failed', field?: string, preflight?: PreflightResult) {
    super(message)
    this.name = 'ApiRequestError'
    this.code = code
    this.field = field
    this.preflight = preflight
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new ApiRequestError(
      payload?.error?.message ?? `Request failed: ${response.status}`,
      payload?.error?.code,
      payload?.field,
      payload?.preflight,
    )
  }
  return response.json() as Promise<T>
}

function scopeQuery(projectId?: string, experimentId?: string): string {
  const params = new URLSearchParams()
  if (projectId) params.set('project_id', projectId)
  if (experimentId) params.set('experiment_id', experimentId)
  const query = params.toString()
  return query ? `?${query}` : ''
}

function withScope(path: string, projectId?: string, experimentId?: string): string {
  const query = scopeQuery(projectId, experimentId)
  if (!query) return path
  return path + (path.includes('?') ? '&' + query.slice(1) : query)
}

async function requestWorkflow<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const message = payload?.error?.message ?? `Request failed: ${response.status}`
    throw new WorkflowRequestError(message, Array.isArray(payload?.issues) ? payload.issues : [])
  }
  return payload as T
}

export type WorkflowSubmitPayload = {
  name?: string
  launcher?: string
  accelerator?: 'cpu' | 'cuda' | 'xpu' | 'auto'
  devices?: number[]
  parent_run_id?: string
  resume_checkpoint?: string
}

export type RunHistoryCursor = { submitted_at: string; id: string }
export type RunHistoryFilter = { query: string; status: string; template: string }

export const api = {
  templates: () => request<{ templates: Template[]; reload_error?: string }>('/api/templates'),
  validateTemplateDefaults: (id: string, revision: string, yaml: string) =>
    request<{ template: Template; yaml: string }>(`/api/templates/${encodeURIComponent(id)}/validate`, { method: 'POST', body: JSON.stringify({ revision, yaml }) }),
  saveTemplateDefaults: (id: string, revision: string, yaml: string) =>
    request<{ template: Template; yaml: string }>(`/api/templates/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify({ revision, yaml }) }),
  alerts: (projectId: string, before = 0, signal?: AbortSignal) =>
    request<{ alerts: import('./health_alerts').HealthAlert[]; next_before: number }>(withScope(`/api/alerts?before=${before}`, projectId), { signal }),
  alertStream: (projectId: string, after: number) => withScope(`/api/alerts/stream?after=${after}`, projectId),
  runs: (projectId?: string, experimentId?: string, signal?: AbortSignal) =>
    request<{ runs: Run[] }>(withScope('/api/runs?limit=100', projectId, experimentId), { signal }),
  runHistory: (projectId: string, filter: RunHistoryFilter, cursor?: RunHistoryCursor, signal?: AbortSignal) => {
    const params = new URLSearchParams({ project_id: projectId })
    if (filter.query.trim()) params.set('q', filter.query.trim())
    if (filter.status !== 'all') params.set('status', filter.status)
    if (filter.template !== 'all') params.set('template_id', filter.template)
    if (cursor) {
      params.set('before_time', cursor.submitted_at)
      params.set('before_id', cursor.id)
    }
    return request<{ runs: Run[]; next: RunHistoryCursor | null }>(`/api/runs/history?${params}`, { signal })
  },
  peerRuns: (signal?: AbortSignal) => request<{ runs: Run[]; unavailable: string[] }>('/api/peers/runs', { signal }),
  peerMetrics: (id: string, query: Omit<MetricQuery, 'view'>, signal?: AbortSignal) =>
    request<MetricSnapshot>(`/api/peers/runs/${encodeURIComponent(id)}/metrics?${metricParams({ ...query, view: 'overview' })}`, { signal }),
  system: () => request<{ sample: SystemSnapshot }>('/api/system'),
  gpuHistory: (window: GpuHistoryWindow, signal?: AbortSignal) => request<GpuHistory>(`/api/system/gpu-history?window=${window}`, { signal }),
  hostHistory: (window: GpuHistoryWindow, signal?: AbortSignal) => request<HostHistory>(`/api/system/host-history?window=${window}`, { signal }),
  tbRuns: (dir: string, signal?: AbortSignal) => request<{ dir: string; runs: TbRunInfo[] }>(`/api/tb/runs?dir=${encodeURIComponent(dir)}`, { signal }),
  tbImages: (dir: string, run: string, signal?: AbortSignal) =>
    request<{ artifacts: Artifact[]; truncated: boolean }>(`/api/tb/images?${new URLSearchParams({ dir, run })}`, { signal }),
  tbSnapshot: (dir: string, runs: string[], tags: string[], signal?: AbortSignal) => {
    const params = new URLSearchParams({ dir })
    if (runs.length) params.set('runs', runs.join(','))
    if (tags.length) params.set('tags', tags.join(','))
    return request<{ dir: string; runs: TbRunSnapshot[] }>(`/api/tb/snapshot?${params}`, { signal })
  },
  run: (id: string, projectId?: string, signal?: AbortSignal) =>
    request<Run>(withScope(`/api/runs/${encodeURIComponent(id)}`, projectId), { signal }),
  metrics: (id: string, query: MetricQuery, signal?: AbortSignal, projectId?: string) =>
    request<MetricSnapshot>(withScope(`/api/runs/${encodeURIComponent(id)}/metrics?${metricParams(query)}`, projectId), { signal }),
  artifacts: (id: string, signal?: AbortSignal, projectId?: string) =>
    request<ArtifactList>(withScope(`/api/runs/${encodeURIComponent(id)}/artifacts`, projectId), { signal }),
  report: (id: string, path: string, signal?: AbortSignal, projectId?: string) =>
    request<ReportContent>(withScope(`/api/runs/${encodeURIComponent(id)}/report/${path.split('/').map(encodeURIComponent).join('/')}`, projectId), { signal }),
  deleteArtifact: (id: string, path: string, projectId?: string) =>
    request<{ deleted: boolean; disk_cleanup_complete: boolean }>(withScope(`/api/runs/${encodeURIComponent(id)}/artifact/${path.split('/').map(encodeURIComponent).join('/')}`, projectId), { method: 'DELETE' }),
  events: (id: string, signal?: AbortSignal, projectId?: string) =>
    request<{ events: DashboardEvent[] }>(withScope(`/api/runs/${encodeURIComponent(id)}/events?tail=logs`, projectId), { signal }),
  submit: (payload: unknown, projectId?: string, experimentId?: string) =>
    request<Run>(withScope('/api/runs', projectId, experimentId), { method: 'POST', body: JSON.stringify(payload) }),
  action: (id: string, action: string, payload?: unknown, projectId?: string) =>
    request<unknown>(withScope(`/api/runs/${encodeURIComponent(id)}/actions/${action}`, projectId), { method: 'POST', body: JSON.stringify(payload ?? {}) }),

  workflowComponents: (projectId?: string, signal?: AbortSignal) =>
    request<{ components: ComponentMetadata[] }>(withScope('/api/workflows/components', projectId), { signal }),
  workflowCatalog: () => request<{ catalog: NodeCatalog }>('/api/workflows/catalog'),
  workflows: (projectId?: string) =>
    request<{ workflows: WorkflowRecord[] }>(withScope('/api/workflows?limit=50', projectId)),
  workflow: (id: string, projectId?: string) =>
    requestWorkflow<WorkflowRecord>(withScope(`/api/workflows/${encodeURIComponent(id)}`, projectId)),
  createWorkflow: (snapshot: WorkflowSnapshot, projectId?: string, experimentId?: string) =>
    requestWorkflow<WorkflowRecord>(withScope('/api/workflows', projectId, experimentId), { method: 'POST', body: JSON.stringify(snapshot) }),
  validateWorkflow: (snapshot: WorkflowSnapshot, projectId?: string) =>
    requestWorkflow<ValidateResponse>(withScope('/api/workflows/validate', projectId), { method: 'POST', body: JSON.stringify({ snapshot }) }),
  submitWorkflow: (id: string, payload: WorkflowSubmitPayload, projectId?: string) =>
    requestWorkflow<Run>(withScope(`/api/workflows/${encodeURIComponent(id)}/runs`, projectId), { method: 'POST', body: JSON.stringify(payload) }),

  projects: () => request<{ projects: Project[]; default_project_id: string }>('/api/projects'),
  project: (id: string) => request<Project>(`/api/projects/${encodeURIComponent(id)}`),
  createProject: (payload: { name: string; project_root: string; output_root: string }) =>
    request<Project>('/api/projects', { method: 'POST', body: JSON.stringify(payload) }),
  openProject: (payload: { project_root: string; output_root?: string; name?: string; initialize?: boolean }) =>
    request<{ project?: Project; initialization?: { project_root: string; output_root: string; files: string[]; directories: string[] }; needs_confirmation: boolean }>(
      '/api/projects/open', { method: 'POST', body: JSON.stringify(payload) },
    ),
  updateProject: (id: string, payload: { name?: string; output_root?: string }) =>
    request<Project>(`/api/projects/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  projectPreflight: (id: string, payload: { project_root?: string; output_root?: string }) =>
    request<PreflightResult>(`/api/projects/${encodeURIComponent(id)}/preflight`, { method: 'POST', body: JSON.stringify(payload) }),
  directories: (path?: string) =>
    request<DirectoryListing>(`/api/directories${path ? `?path=${encodeURIComponent(path)}` : ''}`),
  createDirectory: (parent: string, name: string) =>
    request<{ path: string }>('/api/directories', { method: 'POST', body: JSON.stringify({ parent, name }) }),
  scriptFiles: (projectId: string, signal: AbortSignal) =>
    request<{ entries: ProjectFileEntry[] }>(`/api/projects/${encodeURIComponent(projectId)}/files?depth=6`, {signal}),
  inspectScript: (projectId: string, path: string, signal: AbortSignal) =>
    request<ScriptInspection>(`/api/scripts/inspect${scopeQuery(projectId)}`, { method: 'POST', body: JSON.stringify({path}), signal }),
  runScript: (projectId: string, experimentId: string | undefined, input: object) =>
    request<Run>(`/api/scripts/run${scopeQuery(projectId, experimentId)}`, {method:'POST', headers:{'X-XDL-Script':'run'}, body: JSON.stringify(input)}),
  projectFiles: (projectId: string, options: { path?: string; depth?: number } = {}, signal?: AbortSignal) => {
    const params = new URLSearchParams()
    if (options.path) params.set('path', options.path)
    if (options.depth) params.set('depth', String(options.depth))
    const query = params.toString()
    return request<{ path: string; entries: ProjectFileEntry[] }>(
      `/api/projects/${encodeURIComponent(projectId)}/files${query ? `?${query}` : ''}`, { signal })
  },
  projectFile: (projectId: string, path: string, signal?: AbortSignal) =>
    request<ProjectFileContent>(
      `/api/projects/${encodeURIComponent(projectId)}/files?content=1&path=${encodeURIComponent(path)}`, { signal },
    ),
  experiments: (projectId: string) =>
    request<{ experiments: Experiment[] }>(`/api/projects/${encodeURIComponent(projectId)}/experiments`),
  experiment: (id: string, projectId?: string) =>
    request<Experiment>(withScope(`/api/experiments/${encodeURIComponent(id)}`, projectId)),
  createExperiment: (projectId: string, payload: { name: string; purpose?: string; workflow?: WorkflowSnapshot; source_kind?: string; source_path?: string }) =>
    request<Experiment>(`/api/projects/${encodeURIComponent(projectId)}/experiments`, { method: 'POST', body: JSON.stringify(payload) }),
  updateExperiment: (id: string, projectId: string, payload: { expected_revision: number; name?: string; purpose?: string; notes?: string; workflow?: WorkflowSnapshot; source_kind?: string; source_path?: string }) =>
    request<Experiment>(withScope(`/api/experiments/${encodeURIComponent(id)}`, projectId), { method: 'PUT', body: JSON.stringify(payload) }),
  copyExperiment: (id: string, projectId: string, name?: string) =>
    request<Experiment>(withScope(`/api/experiments/${encodeURIComponent(id)}/copy`, projectId), { method: 'POST', body: JSON.stringify({ name }) }),
  experimentRuns: (id: string, projectId: string) =>
    request<{ runs: Run[] }>(withScope(`/api/experiments/${encodeURIComponent(id)}/runs`, projectId)),
  experimentSummary: (id: string, projectId: string) =>
    request<import('./experiment_summary').ExperimentSummary>(withScope(`/api/experiments/${encodeURIComponent(id)}/summary`, projectId)),
  submitExperimentRun: (id: string, projectId: string, payload: WorkflowSubmitPayload) =>
    request<Run>(withScope(`/api/experiments/${encodeURIComponent(id)}/runs`, projectId), { method: 'POST', body: JSON.stringify(payload) }),
  exportExperiment: (id: string, projectId: string, mode: string, dryRun = false) =>
    request<ExportResponse>(withScope(`/api/experiments/${encodeURIComponent(id)}/export`, projectId), {
      method: 'POST', body: JSON.stringify({ mode, dry_run: dryRun }),
    }),
  experimentYAML: (id: string, projectId: string) =>
    request<YAMLResponse>(withScope(`/api/experiments/${encodeURIComponent(id)}/export`, projectId), {
      method: 'POST', body: JSON.stringify({ mode: 'yaml' }),
    }),
  importWorkflow: (projectId: string, experimentId: string, payload: unknown) =>
    request<ImportResponse>(withScope('/api/workflows/import', projectId, experimentId), {
      method: 'POST', body: JSON.stringify(payload),
    }),
  analyzeScript: (projectId: string, payload: { path: string; source?: string; bindings?: unknown[] }, signal?: AbortSignal) =>
    request<ScriptAnalysis>(withScope('/api/scripts/analyze', projectId), {
      method: 'POST', body: JSON.stringify(payload), signal,
    }),
  applyChanges: (id: string, projectId: string, payload: unknown) =>
    request<{ ok: boolean; applied: unknown[]; experiment?: Experiment; error?: { code: string; message: string }; conflicts?: unknown[] }>(
      withScope(`/api/experiments/${encodeURIComponent(id)}/apply-changes`, projectId), { method: 'POST', body: JSON.stringify(payload) },
    ),
  rescanProject: (id: string) =>
    request<{ indexed: number; skipped: number; missing_artifacts: string[]; runs: string[] }>(`/api/projects/${encodeURIComponent(id)}/rescan`, { method: 'POST', body: '{}' }),
  projectRuns: (id: string, query = '') =>
    request<{ runs: Array<{ run: Run; project_id: string; project_name: string; experiment_id: string }>; project_ids: string[] }>(
      `/api/projects/${encodeURIComponent(id)}/runs${query ? `?q=${encodeURIComponent(query)}` : ''}`,
    ),
  rerun: (id: string, projectId: string) =>
    request<Run>(withScope(`/api/runs/${encodeURIComponent(id)}/actions/rerun`, projectId), { method: 'POST', body: '{}' }),
}

export function subscribe(path: string, handlers: Record<string, (event: DashboardEvent) => void>): EventSource {
  const source = new EventSource(path)
  for (const [type, handler] of Object.entries(handlers)) {
    source.addEventListener(type, (event) => {
      try {
        handler(JSON.parse((event as MessageEvent).data) as DashboardEvent)
      } catch {
        // The server keeps SSE payloads JSON; ignore malformed client-side data.
      }
    })
  }
  return source
}

export function formatBytes(value: number | undefined): string {
  if (!value || value < 1024) return `${Math.round(value ?? 0)} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let amount = value
  let unit = -1
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024
    unit += 1
  }
  return `${amount.toFixed(amount >= 10 ? 0 : 1)} ${units[unit]}`
}

export function formatDuration(start?: string, end?: string): string {
  if (!start) return '—'
  const seconds = Math.max(0, (new Date(end ?? Date.now()).getTime() - new Date(start).getTime()) / 1000)
  if (seconds < 60) return `${Math.round(seconds)}s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
}

export type ScriptField = {id:string; name:string; line?:number; uses:number[]; value:number|string|boolean; kind:string; options:string[]; editable:boolean}
export type ScriptInspection = {source:string; sha256:string; yaml_sha256:string; trusted:boolean; analysis:{
  models:string[]; fields:ScriptField[]; yaml_fields?:ScriptField[]; metrics:string[]; configs:string[]; runnable:boolean; fits:number[]
  groups:Record<string, Array<{line:number; owner:string; label:string; code:string; depth:number; inputs?:string[]; output?:string}>>
}}

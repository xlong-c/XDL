import { render } from 'preact'
import { useCallback, useEffect, useRef, useState } from 'preact/hooks'
import { Activity, Archive, ChevronRight, CircleAlert, CirclePause, CirclePlay, Copy, FileText, Gauge, GitBranch, Layers3, ListPlus, LoaderCircle, Moon, Pause, Play, Plus, RotateCcw, Save, Settings2, Square, Sun, Terminal, X } from 'lucide-preact'
import './styles.css'
import { api, Artifact, DashboardEvent, formatBytes, formatDuration, Run, subscribe, SystemSnapshot, Template, TemplateField } from './api'
import { WorkflowEditor } from './workflow_editor'
import { RunMetricsPanel } from './run_metrics_panel'
import { useRunStream } from './run_stream'
import { applyTheme, initialTheme, Theme } from './theme'
import { PreviewGallery } from './preview_gallery'
import { imageArtifacts } from './run_artifacts'
import { GpuTelemetry, GpuOwner } from './gpu_telemetry'
import { ACTIVE_STATUSES, COMPARE_LIMIT, RunMatrix } from './run_matrix'
import { ComparePanel } from './compare_panel'
import { runColor } from './run_colors'
import { RunArchive } from './run_archive'
import { HostSignals } from './host_signals'

const ACTIVE = ACTIVE_STATUSES
const LIVE = new Set(['running', 'pause_requested', 'paused', 'stopping', 'checkpoint_pausing'])
const STARTUP = ['queued', 'starting', 'validating']

function App() {
  const [templates, setTemplates] = useState<Template[]>([])
  const [runs, setRuns] = useState<Run[]>([])
  const [selectedId, setSelectedId] = useState<string>('')
  const [resuming, setResuming] = useState(false)
  const resumeRequest = useRef(false)
  const [system, setSystem] = useState<SystemSnapshot>({})
  const [showComposer, setShowComposer] = useState(false)
  const [systemOnline, setSystemOnline] = useState(false)
  const [notice, setNotice] = useState('')
  const [view, setView] = useState<'overview' | 'workflow' | 'archive' | 'host'>('overview')
  const [theme, setTheme] = useState<Theme>(initialTheme)
  const [compareIds, setCompareIds] = useState<string[]>([])

  useEffect(() => { applyTheme(theme) }, [theme])

  const selectedRun = runs.find((run) => run.id === selectedId) ?? runs[0]
  const selectedTemplate = templates.find((template) => template.id === selectedRun?.template_id)

  const refreshRuns = useCallback(async () => {
    try {
      const response = await api.runs()
      setRuns(response.runs)
      setSelectedId((current) => current || response.runs[0]?.id || '')
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Unable to load runs')
    }
  }, [])

  useEffect(() => {
    Promise.all([api.templates(), api.runs(), api.system()]).then(([templateResponse, runResponse, systemResponse]) => {
      setTemplates(templateResponse.templates)
      setRuns(runResponse.runs)
      setSelectedId(runResponse.runs[0]?.id ?? '')
      setSystem(systemResponse.sample)
      setSystemOnline(true)
    }).catch((error) => setNotice(error instanceof Error ? error.message : 'Unable to connect'))
    const timer = window.setInterval(refreshRuns, 3000)
    return () => window.clearInterval(timer)
  }, [refreshRuns])

  useEffect(() => {
    const source = subscribe('/api/system/stream', {
      system: (event) => {
        setSystem(event.payload as SystemSnapshot)
        setSystemOnline(true)
      },
    })
    source.onerror = () => setSystemOnline(false)
    return () => source.close()
  }, [])

  const applyRunState = useCallback((event: DashboardEvent) => {
    setRuns((current) => current.map((run) => {
      if (run.id !== event.run_id || Date.parse(event.created_at) < Date.parse(run.updated_at)) return run
      const status = String(event.payload.state ?? run.status)
      const startupIndex = STARTUP.indexOf(status)
      const currentIndex = STARTUP.indexOf(run.status)
      if (startupIndex >= 0 && (currentIndex < 0 || startupIndex < currentIndex)) return run
      return { ...run, status, updated_at: event.created_at }
    }))
  }, [])

  const runAction = async (action: string, checkpoint?: string) => {
    if (!selectedRun) return
    const restoring = action === 'resume-from-checkpoint'
    if (restoring) {
      if (resumeRequest.current) return
      resumeRequest.current = true
      setResuming(true)
    }
    try {
      const payload = checkpoint ? { resume_checkpoint: checkpoint } : undefined
      const response = await api.action(selectedRun.id, action, payload) as Partial<Run>
      if (action === 'resume-from-checkpoint' && typeof response.id === 'string') {
        setRuns((current) => [response as Run, ...current.filter((run) => run.id !== response.id)])
        setSelectedId(response.id)
      }
      await refreshRuns()
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Action rejected')
    } finally {
      if (restoring) {
        resumeRequest.current = false
        setResuming(false)
      }
    }
  }

  const onlineRuns = runs.filter((run) => ACTIVE.has(run.status)).length
  const activeRuns = runs.filter((run) => ACTIVE.has(run.status))
  const runColors: Record<string, string> = Object.fromEntries(activeRuns.map((run, index) => [run.id, runColor(index, theme)]))
  const gpuOwners: Record<number, GpuOwner> = {}
  for (const run of activeRuns) {
    for (const device of run.devices ?? []) {
      gpuOwners[device] = { id: run.id, name: run.config?.name ?? run.template_id, color: runColors[run.id] }
    }
  }
  const compareRuns = activeRuns.filter((run) => compareIds.includes(run.id))
  const toggleCompare = (id: string) => {
    setCompareIds((current) => {
      if (current.includes(id)) return current.filter((item) => item !== id)
      if (current.length >= COMPARE_LIMIT) {
        setNotice(`Comparison supports up to ${COMPARE_LIMIT} runs`)
        return current
      }
      return [...current, id]
    })
  }

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand-mark"><span className="brand-glyph">X</span><div><strong>XDL</strong><small>training observatory</small></div></div>
      <nav className="side-nav">
        <button className={`nav-item ${view === 'overview' ? 'active' : ''}`} onClick={() => setView('overview')}><Gauge size={16} /> Overview <span className="nav-count">{onlineRuns}</span></button>
        <button className={`nav-item ${view === 'workflow' ? 'active' : ''}`} onClick={() => setView('workflow')}><GitBranch size={16} /> Workflow editor <span className="nav-count muted">{view === 'workflow' ? 'ON' : ''}</span></button>
        <button className={`nav-item ${view === 'archive' ? 'active' : ''}`} onClick={() => setView('archive')}><Layers3 size={16} /> Run archive <span className="nav-count muted">{runs.length}</span></button>
        <button className={`nav-item ${view === 'host' ? 'active' : ''}`} onClick={() => setView('host')}><Activity size={16} /> Host signals <span className={`signal-dot ${systemOnline ? 'online' : ''}`} /></button>
      </nav>
      <div className="sidebar-footer"><div className="tiny-label">CONTROL PLANE</div><div className="ssh-line"><span className="signal-dot online" /> loopback / SSH</div><div className="version">dashboard 0.1 / xdl runtime</div></div>
    </aside>

    <main className={`main-content ${view === 'workflow' ? 'workflow-view' : 'console'}`} id={view === 'workflow' ? 'workflow' : view}>
      <header className="topbar">
        <div>{view === 'workflow' ? <><div className="eyebrow">WORKFLOW BUILDER</div><h1>Blank canvas <span className="slash">/</span> training graph</h1></> : view === 'archive' ? <><div className="eyebrow">RUN ARCHIVE</div><h1>All runs <span className="slash">/</span> history</h1></> : view === 'host' ? <><div className="eyebrow">HOST TELEMETRY</div><h1>Host signals <span className="slash">/</span> live + history</h1></> : <><div className="eyebrow">LOCAL TRAINING CONTROL</div><h1>Run room <span className="slash">/</span> overview</h1></>}</div>
        <div className="top-actions"><button className="icon-button" title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'} aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'} aria-pressed={theme === 'dark'} onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>{theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}</button><div className="clock-chip"><span className="signal-dot online" />{systemOnline ? 'LIVE TELEMETRY' : 'CONNECTING'}</div><button className="button subtle mobile-view-toggle" onClick={() => setView(view === 'workflow' ? 'overview' : 'workflow')}>{view === 'workflow' ? <><Gauge size={15} /> Monitor</> : <><GitBranch size={15} /> Workflow</>}</button>{view === 'workflow' ? <button className="button subtle" onClick={() => setView('overview')}><Gauge size={15} /> Open monitor</button> : <button className="button primary" onClick={() => setShowComposer(true)}><Plus size={16} /> New run</button>}</div>
      </header>

      {notice && <div className="notice"><CircleAlert size={15} /> {notice}<button className="icon-button" title="Dismiss" onClick={() => setNotice('')}><X size={15} /></button></div>}

      {view === 'workflow' ? <WorkflowEditor gpus={system.gpus ?? []} onQueued={(run) => { setSelectedId(run.id); refreshRuns() }} onNotice={setNotice} onOpenRuns={() => { setView('overview'); document.getElementById('runs')?.scrollIntoView({ behavior: 'smooth' }) }} onOpenArtifacts={() => { setView('overview'); window.setTimeout(() => document.getElementById('artifacts')?.scrollIntoView({ behavior: 'smooth' }), 0) }} /> : view === 'archive' ? <RunArchive runs={runs} onOpen={(id) => { setSelectedId(id); setView('overview') }} /> : view === 'host' ? <HostSignals system={system} online={systemOnline} /> : <>
        <ConsoleStatus run={selectedRun} />
        <RunMatrix runs={runs} compareIds={compareIds} onToggleCompare={toggleCompare} onSelect={setSelectedId} theme={theme} />
        <section className="console-grid">
          <div className="console-col console-left">
            <GpuTelemetry gpus={system.gpus ?? []} owners={gpuOwners} onSelect={setSelectedId} />
            <HostBox system={system} />
          </div>
          {selectedRun ? <RunPanels key={selectedRun.id} run={selectedRun} template={selectedTemplate}
            applyRunState={applyRunState} refreshRuns={refreshRuns} onAction={runAction}
            runs={runs} selectedId={selectedRun?.id ?? ''} onSelect={setSelectedId} onNew={() => setShowComposer(true)}
            compareRuns={compareRuns} colors={runColors} onExitCompare={() => setCompareIds([])}
            onResume={(path) => runAction('resume-from-checkpoint', path)} resuming={resuming} theme={theme} />
            : <div className="console-col console-center"><EmptyState onNew={() => setShowComposer(true)} /></div>}
        </section>
      </>}
    </main>
    {showComposer && <RunComposer templates={templates} gpus={system.gpus ?? []} onClose={() => setShowComposer(false)} onCreated={(run) => { setShowComposer(false); setSelectedId(run.id); refreshRuns() }} onError={setNotice} />}
  </div>
}

function formatEta(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '—'
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))}m`
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
}

function ConsoleStatus({ run }: { run?: Run }) {
  if (!run) return <div className="console-status"><span className="cs-seg cs-brand">XDL ▸ RUN-ROOM</span><span className="cs-seg">no run selected</span><span className="cs-grow" /></div>
  const total = run.total_train_steps ?? 0
  const progress = total > 0 ? Math.min(1, Math.max(0, run.last_step / total)) : run.status === 'succeeded' ? 1 : 0
  let eta = ''
  if (run.status === 'running' && total > 0 && run.started_at && progress > 0.005) {
    const elapsed = (Date.now() - Date.parse(run.started_at)) / 1000
    eta = formatEta(elapsed * (1 - progress) / progress)
  }
  return <div className="console-status">
    <span className="cs-seg cs-brand">XDL ▸ RUN-ROOM</span>
    <span className="cs-seg cs-run">{run.config?.name ?? run.config?.workflow_name ?? run.template_id}</span>
    <span className={`cs-seg cs-state ${run.status}`}>[{run.status.replaceAll('_', ' ')}]</span>
    <span className="cs-seg">epoch {run.last_epoch} · step {run.last_step.toLocaleString()}{total > 0 ? `/${total.toLocaleString()}` : ''}</span>
    {total > 0 && <span className="cs-seg cs-progress" title={`${(progress * 100).toFixed(1)}%`}><i style={{ width: `${progress * 100}%` }} /></span>}
    <span className="cs-seg">{(run.devices ?? []).length ? `${(run.devices ?? []).length}×GPU` : 'cpu'}</span>
    {eta && <span className="cs-seg">ETA {eta}</span>}
    <span className="cs-grow" />
    <span className="cs-seg">{run.launcher}</span>
  </div>
}

function HostBox({ system }: { system: SystemSnapshot }) {
  return <section className="console-box host-box" id="system" aria-label="Host signals">
    <div className="box-title"><span>HOST</span><span className="box-aux">live</span></div>
    <div className="host-kv"><span>CPU</span><b>{Math.round(system.cpu_percent ?? 0)}%</b></div>
    <div className="host-kv"><span>RAM</span><b>{system.memory ? `${formatBytes(system.memory.used)} / ${formatBytes(system.memory.total)}` : '—'}</b></div>
    <div className="host-kv"><span>DISK</span><b>{system.disk ? `${formatBytes(system.disk.free)} free` : '—'}</b></div>
    <div className="host-kv"><span>PROC</span><b>{system.processes ? `${system.processes.count} · ${Math.round(system.processes.cpu_percent)}% cpu` : '—'}</b></div>
  </section>
}

function RunRail({ runs, selectedId, onSelect, onNew }: { runs: Run[]; selectedId: string; onSelect: (id: string) => void; onNew: () => void }) {
  const progress = (run: Run) => {
    const total = run.total_train_steps
    if (total && total > 0) return Math.min(100, Math.max(0, run.last_step / total * 100))
    return run.status === 'succeeded' ? 100 : 0
  }
  return <aside className="run-rail" id="runs"><div className="rail-head"><div><div className="eyebrow">WORK QUEUE</div><h2>Runs</h2></div><button className="icon-button accent" title="Create a new run" onClick={onNew}><ListPlus size={17} /></button></div><div className="run-filter"><span>ALL RUNS</span><span>{runs.length.toString().padStart(2, '0')}</span></div><div className="run-list">{runs.length ? runs.map((run) => <button className={`run-item ${run.id === selectedId ? 'selected' : ''}`} key={run.id} onClick={() => onSelect(run.id)}><div className="run-item-top"><span className={`status-marker ${run.status}`} /><strong>{run.config?.workflow_name ?? run.config?.name ?? run.template_id}{run.parent_run_id ? ` · resume ${run.parent_run_id.slice(0, 6)}` : ''}</strong><ChevronRight size={14} /></div><div className="run-item-meta"><span>{run.status.replaceAll('_', ' ')}</span><span>{run.last_step} steps / epoch {run.last_epoch}</span></div><div className="run-progress"><span style={{ width: `${progress(run)}%` }} /></div></button>) : <div className="empty-list">No runs yet</div>}</div><button className="rail-new" onClick={onNew}><Plus size={15} /> queue a run</button></aside>
}

function RunHeader({ run, template, onAction, resuming }: { run: Run; template?: Template; onAction: (action: string) => void; resuming: boolean }) {
  const live = LIVE.has(run.status)
  return <div className="run-header"><div className="run-title"><div className={`large-status ${run.status}`}><span className="status-marker" /></div><div><div className="eyebrow">{template?.label ?? run.config?.workflow_name ?? run.template_id} <span className="bullet">•</span> {run.id.slice(0, 12)}</div><h2>{run.config?.name ?? 'Untitled run'}</h2><div className="run-subline"><span className={`status-word ${run.status}`}>{run.status.replaceAll('_', ' ')}</span><span>{(run.devices ?? []).length ? ((run.devices ?? []).length > 4 ? `cuda / ${(run.devices ?? []).length} GPUs` : `cuda / ${(run.devices ?? []).map((device) => `GPU ${device}`).join(', ')}`) : 'cpu'}</span><span>epoch {run.last_epoch}</span></div></div></div><div className="run-controls">{run.status === 'paused' || run.status === 'pause_requested' ? <button className="icon-button control" title="Resume" onClick={() => onAction('resume')}><Play size={16} /></button> : live && <button className="icon-button control" title="Pause at batch boundary" onClick={() => onAction('pause')}><Pause size={16} /></button>}{live && <button className="icon-button control" title="Save checkpoint and pause" onClick={() => onAction('checkpoint-pause')}><Save size={16} /></button>}{live && <button className="icon-button danger" title="Stop safely" onClick={() => onAction('stop')}><Square size={15} /></button>}{ACTIVE.has(run.status) && run.status !== 'queued' && <button className="icon-button danger" title="Kill process" onClick={() => onAction('kill')}><X size={16} /></button>}{['checkpoint_paused', 'stopped'].includes(run.status) && run.checkpoint_path && (!run.total_train_steps || run.last_step < run.total_train_steps) && <button className="button subtle" disabled={resuming} onClick={() => onAction('resume-from-checkpoint')}><RotateCcw size={15} /> Resume</button>}</div></div>
}

function RunPanels({ run, template, applyRunState, refreshRuns, onAction, runs, selectedId, onSelect, onNew, compareRuns, colors, onExitCompare, onResume, resuming, theme }: {
  run: Run
  template?: Template
  applyRunState: (event: DashboardEvent) => void
  refreshRuns: () => void
  onAction: (action: string) => void
  runs: Run[]
  selectedId: string
  onSelect: (id: string) => void
  onNew: () => void
  compareRuns: Run[]
  colors: Record<string, string>
  onExitCompare: () => void
  onResume: (path: string) => void
  resuming: boolean
  theme: Theme
}) {
  const [revision, setRevision] = useState(0)
  const refreshArtifacts = useCallback(() => setRevision((current) => current + 1), [])
  const stream = useRunStream(run.id, applyRunState, refreshRuns, refreshArtifacts)
  return <>
    <div className="console-col console-center">
      <RunHeader run={run} template={template} onAction={onAction} resuming={resuming} />
      {compareRuns.length >= 2
        ? <ComparePanel runs={compareRuns} colors={colors} theme={theme} onExit={onExitCompare} />
        : <RunMetricsPanel runId={run.id} snapshot={stream.snapshot} state={stream.state} onRetry={stream.retry} theme={theme} />}
    </div>
    <div className="console-col console-right">
      <RunFacts run={run} template={template} />
      <ArtifactPanel run={run} revision={revision} onResume={onResume} resuming={resuming} />
      <RunRail runs={runs} selectedId={selectedId} onSelect={onSelect} onNew={onNew} />
    </div>
    <LogPanel logs={stream.logs} />
  </>
}

function LogPanel({ logs }: { logs: DashboardEvent[] }) {
  return <section className="log-panel console-log"><div className="panel-head compact"><div><div className="eyebrow">STREAM / STDOUT + STDERR</div><h3>Worker log</h3></div><Terminal size={16} /></div><div className="log-body">{logs.length ? logs.map((log) => <div className="log-line" key={`${log.id}-${log.created_at}`}><time>{new Date(log.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</time><span className={log.payload.stream === 'stderr' ? 'stderr' : ''}>{String(log.payload.message ?? '')}</span></div>) : <div className="log-empty">No worker output</div>}</div></section>
}

function RunFacts({ run, template }: { run: Run; template?: Template }) {
  return <section className="facts-panel"><div className="panel-head compact"><div><div className="eyebrow">RUN RECORD</div><h3>Facts</h3></div><Archive size={16} /></div><dl>{run.workflow_id ? <><div><dt>Workflow</dt><dd title={run.workflow_id}>{run.config?.workflow_name ?? run.workflow_id}</dd></div><div><dt>Snapshot</dt><dd title={run.workflow_snapshot_hash ?? ''}>{(run.workflow_snapshot_hash ?? '').slice(0, 12) || '—'}</dd></div><div><dt>Profile</dt><dd>{run.config?.execution_profile ?? '—'}</dd></div><div><dt>Compiler</dt><dd>{run.compiler_version ?? '—'}</dd></div></> : <div><dt>Template</dt><dd>{template?.label ?? run.template_id}</dd></div>}<div><dt>Duration</dt><dd>{formatDuration(run.started_at, run.finished_at)}</dd></div><div><dt>Launcher</dt><dd>{run.launcher}</dd></div><div><dt>Process</dt><dd>{run.process_id ?? '—'}</dd></div><div><dt>Output</dt><dd title={run.output_dir}>{run.output_dir.split('/').pop()}</dd></div></dl>{run.error_message && <div className="fact-error"><CircleAlert size={14} />{run.error_message}</div>}</section>
}

function ArtifactPanel({ run, revision, onResume, resuming }: {
  run: Run
  revision: number
  onResume: (path: string) => void
  resuming: boolean
}) {
  const [artifacts, setArtifacts] = useState<Artifact[] | null>(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [copyMessage, setCopyMessage] = useState('')
  const requested = useRef(0)
  const refresh = useRef<() => void>(() => undefined)
  useEffect(() => {
    const controller = new AbortController()
    let timer = 0
    let inFlight = false
    const schedule = () => {
      if (controller.signal.aborted || inFlight || timer) return
      timer = window.setTimeout(load, 120)
    }
    const load = async () => {
      timer = 0
      inFlight = true
      const version = requested.current
      try {
        const result = await api.artifacts(run.id, controller.signal)
        if (!controller.signal.aborted) {
          setArtifacts(result.artifacts)
          setError('')
        }
      } catch (error) {
        if (!controller.signal.aborted) setError(error instanceof Error ? error.message : 'Request failed')
      } finally {
        inFlight = false
        if (requested.current > version) schedule()
      }
    }
    refresh.current = schedule
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [run.id])
  useEffect(() => {
    requested.current += 1
    refresh.current()
  }, [run.id, revision, retry])

  const copyPath = async (relativePath: string) => {
    const path = `${run.output_dir.replace(/\/$/, '')}/${relativePath}`
    try {
      await navigator.clipboard.writeText(path)
      setCopyMessage('Path copied')
    } catch {
      setCopyMessage(`Could not copy. Path: ${path}`)
    }
  }

  const checkpoints = artifacts?.filter((item) => item.kind === 'checkpoint') ?? []
  const totalBytes = checkpoints.reduce((total, item) => total + (item.size_bytes ?? 0), 0)
  return <section className="facts-panel artifact-panel" id="artifacts">
    <div className="panel-head compact"><div><div className="eyebrow">OUTPUT / CHECKPOINTS</div><h3>Artifacts</h3></div><button className="button subtle artifact-button" type="button" onClick={() => setRetry((value) => value + 1)}><RotateCcw size={13} /> Refresh</button></div>
    {!artifacts && !error && <div className="artifact-feedback" role="status">Loading artifacts…</div>}
    {error && <div className="artifact-feedback">
      <div className="fact-error" role="alert"><CircleAlert size={14} /><span>Unable to load artifacts. {error}</span></div>
      <button className="button subtle artifact-button" onClick={() => setRetry((value) => value + 1)}><RotateCcw size={13} /> Retry</button>
    </div>}
    {artifacts && <>
      <div className="artifact-summary">{checkpoints.length} checkpoints <span>{formatBytes(totalBytes)}</span></div>
      {checkpoints.length ? <ul className="artifact-list">{checkpoints.map((item) => {
        const name = item.path.split('/').pop()
        return <li key={`${item.kind}:${item.path}`}>
          <span className="status-marker" />
          <span title={item.path}>{name}</span>
          <small>{item.kind === 'checkpoint' ? formatBytes(item.size_bytes) : item.kind}</small>
          <div className="artifact-actions">
            <button className="button subtle artifact-button" aria-label={`Copy path for ${name}`} onClick={() => copyPath(item.path)}><Copy size={13} /> Copy path</button>
            {item.kind === 'checkpoint' && item.resume_allowed && !ACTIVE.has(run.status) && <button className="button subtle artifact-button" aria-label={`Resume from ${name}`} disabled={resuming} onClick={() => onResume(item.path)}><RotateCcw size={13} /> Resume</button>}
          </div>
        </li>
      })}</ul> : <div className="artifact-feedback">No indexed checkpoints</div>}
      <PreviewGallery images={imageArtifacts(artifacts)} copyPath={copyPath} />
    </>}
    {copyMessage && <div className="artifact-feedback" role="status">{copyMessage}</div>}
  </section>
}

function EmptyState({ onNew }: { onNew: () => void }) {
  return <div className="empty-state"><div className="empty-orbit"><Activity size={28} /></div><div className="eyebrow">NO ACTIVE SELECTION</div><h2>Queue the first run</h2><button className="button primary" onClick={onNew}><Plus size={16} /> New run</button></div>
}

function RunComposer({ templates, gpus, onClose, onCreated, onError }: { templates: Template[]; gpus: NonNullable<SystemSnapshot['gpus']>; onClose: () => void; onCreated: (run: Run) => void; onError: (message: string) => void }) {
  const [templateId, setTemplateId] = useState(templates[0]?.id ?? '')
  const template = templates.find((item) => item.id === templateId)
  const [values, setValues] = useState<Record<string, unknown>>(() => defaultsFor(templates[0]))
  const [launcher, setLauncher] = useState('none')
  const [devices, setDevices] = useState<number[]>([])
  const [name, setName] = useState('')
  const [submitting, setSubmitting] = useState(false)
  useEffect(() => { setValues(defaultsFor(template)) }, [templateId])
  const setValue = (field: TemplateField, value: unknown) => setValues((current) => ({ ...current, [field.path]: field.type === 'integer' ? Number(value) : field.type === 'number' ? Number(value) : value }))
  const submit = async (event: Event) => {
    event.preventDefault()
    setSubmitting(true)
    try {
      const run = await api.submit({ template_id: templateId, name: name || undefined, parameters: values, launcher, devices })
      onCreated(run)
    } catch (error) {
      onError(error instanceof Error ? error.message : 'Submission rejected')
    } finally { setSubmitting(false) }
  }
  return <div className="modal-backdrop" onClick={(event) => { if (event.target === event.currentTarget) onClose() }}><section className="composer"><div className="composer-head"><div><div className="eyebrow">QUEUE / CONFIGURE</div><h2>New training run</h2></div><button className="icon-button" title="Close" onClick={onClose}><X size={17} /></button></div><form onSubmit={submit}><label className="field"><span>Template</span><select value={templateId} onChange={(event) => setTemplateId((event.target as HTMLSelectElement).value)}>{templates.map((item) => <option value={item.id} key={item.id}>{item.label}</option>)}</select></label><label className="field"><span>Run name</span><input value={name} onInput={(event) => setName((event.target as HTMLInputElement).value)} placeholder={template?.fields.find((field) => field.path === 'runtime.experiment_name')?.default?.toString() ?? 'optional'} /></label><div className="form-grid">{template?.fields.filter((field) => field.path !== 'runtime.experiment_name').map((field) => <TemplateInput key={field.path} field={field} value={values[field.path]} onChange={(value) => setValue(field, value)} />)}</div><div className="form-rule"><span>EXECUTION</span></div><div className="form-grid two"><label className="field"><span>Launcher</span><select value={launcher} onChange={(event) => setLauncher((event.target as HTMLSelectElement).value)}><option value="none">Single process</option><option value="torchrun">Torchrun</option><option value="accelerate">Accelerate</option></select></label><div className="field"><span>GPU IDs <small>(select manually)</small></span><div className="gpu-select">{gpus.length ? gpus.map((gpu) => <button type="button" key={gpu.index} className={`gpu-choice ${devices.includes(gpu.index) ? 'selected' : ''}`} aria-pressed={devices.includes(gpu.index)} onClick={() => setDevices((current) => current.includes(gpu.index) ? current.filter((item) => item !== gpu.index) : [...current, gpu.index].sort((a, b) => a - b))}><span>GPU {gpu.index}</span><b>{Math.round(gpu.utilization)}%</b></button>) : <span className="no-gpu">No NVIDIA devices reported</span>}</div></div></div><div className="composer-foot"><span className="composer-note"><Settings2 size={14} /> Validated against XDL schema on start</span><button className="button primary" disabled={submitting || !templateId}>{submitting ? <LoaderCircle className="spin" size={16} /> : <Play size={16} />} Queue run</button></div></form></section></div>
}

function TemplateInput({ field, value, onChange }: { field: TemplateField; value: unknown; onChange: (value: unknown) => void }) {
  if (field.type === 'boolean') return <label className="field check-field"><span>{field.label}</span><button type="button" className={`toggle ${value ? 'on' : ''}`} aria-pressed={Boolean(value)} onClick={() => onChange(!value)}><i /></button></label>
  return <label className="field"><span>{field.label}{field.required && <em>*</em>}</span><input type={field.type === 'integer' || field.type === 'number' ? 'number' : 'text'} value={String(value ?? '')} min={field.min} max={field.max} step={field.type === 'number' ? 'any' : 1} required={field.required} onInput={(event) => onChange((event.target as HTMLInputElement).value)} placeholder={field.type === 'data_directory' ? 'relative to data/' : undefined} /></label>
}

function defaultsFor(template?: Template): Record<string, unknown> {
  return Object.fromEntries(template?.fields.map((field) => [field.path, field.default ?? (field.type === 'boolean' ? false : '')]) ?? [])
}

render(<App />, document.getElementById('app')!)

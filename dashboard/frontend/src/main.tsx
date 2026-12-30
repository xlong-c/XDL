import { render } from 'preact'
import { useCallback, useEffect, useMemo, useRef, useState } from 'preact/hooks'
import { Activity, Archive, ChevronRight, CircleAlert, CirclePause, CirclePlay, FileText, FolderKanban, FolderOpen, Gauge, GitBranch, GitCompare, Layers3, ListPlus, LoaderCircle, Moon, Pause, Play, Plus, RotateCcw, Save, Settings2, Square, Sun, X } from 'lucide-preact'
import './styles.css'
import { api, DashboardEvent, Experiment, formatBytes, formatDuration, Project, Run, subscribe, SystemSnapshot, Template, TemplateField, type RunHistoryFilter } from './api'
import { ScriptInspector } from './script_inspector'
import { WorkflowEditor } from './workflow_editor'
import { RunMetricsPanel } from './run_metrics_panel'
import { useRunStream } from './run_stream'
import { WorkerLogPanel } from './worker_log_panel'
import { applyTheme, initialTheme, Theme } from './theme'
import { ArtifactPanel } from './artifact_panel'
import { GpuTelemetry, GpuOwner } from './gpu_telemetry'
import { ACTIVE_STATUSES, COMPARE_LIMIT, RunMatrix } from './run_matrix'
import { ComparePanel } from './compare_panel'
import { runColor } from './run_colors'
import { RunArchive } from './run_archive'
import { EMPTY_HISTORY_FILTER, mergeRuns, useRunHistory } from './run_history'
import { runLabel } from './run_archive'
import { CommandPalette, useCommandShortcut, type DashboardView, type PaletteCommand } from './command_palette'
import { HostSignals } from './host_signals'
import { AlertBanner, AlertBell, useHealthAlerts } from './health_alerts'
import { CompareWorkspace, defaultCompareSelection, reconcileCompareSelection, WORKSPACE_LIMIT } from './compare_workspace'
import { ProjectPicker } from './project_picker'
import { ProjectWorkbench } from './project_workbench'
import { I18nContext, initialLanguage, Language, LANGUAGE_STORAGE_KEY, launcherLabel, statusLabel, templateFieldLabel, templateLabel, translate, useI18n } from './i18n'

const ACTIVE = ACTIVE_STATUSES
const LIVE = new Set(['running', 'pause_requested', 'paused', 'stopping', 'checkpoint_pausing'])
const STARTUP = ['queued', 'starting', 'validating']
const WORKSPACE_STORAGE_PREFIX = 'xdl.dashboard.compare.'

function storedWorkspaceSelection(projectId: string, runs: Run[]): string[] {
  const raw = window.localStorage.getItem(`${WORKSPACE_STORAGE_PREFIX}${projectId}`)
  if (raw !== null) {
    try {
      const parsed: unknown = JSON.parse(raw)
      if (Array.isArray(parsed)) {
        const ids = parsed.filter((id): id is string => typeof id === 'string')
        // Historical and peer records may arrive after the recent-run list.
        return [...new Set(ids)].slice(0, WORKSPACE_LIMIT)
      }
    } catch {
      // Corrupted or stale storage falls back to a fresh default selection.
    }
  }
  return defaultCompareSelection(runs, WORKSPACE_LIMIT)
}

export function App() {
  const [language, setLanguage] = useState<Language>(initialLanguage)
  useEffect(() => {
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en'
    try {
      window.localStorage.setItem(LANGUAGE_STORAGE_KEY, language)
    } catch {
      // Persistence is best-effort; the visible language still applies.
    }
  }, [language])
  const languageRef = useRef(language)
  languageRef.current = language
  const l = useCallback((en: string, zh: string) => translate(languageRef.current, en, zh), [])
  const value = { language, setLanguage, l }
  return <I18nContext.Provider value={value}><Dashboard /></I18nContext.Provider>
}

function Dashboard() {
  const { l, language, setLanguage } = useI18n()
  const [templates, setTemplates] = useState<Template[]>([])
  const [runs, setRuns] = useState<Run[]>([])
  const [focusedRecord, setFocusedRecord] = useState<Run>()
  const [retainedCompare, setRetainedCompare] = useState<Run[]>([])
  const [historyFilter, setHistoryFilter] = useState<{ view: DashboardView; project?: string; value: RunHistoryFilter }>()
  const [peerRuns, setPeerRuns] = useState<Run[]>([])
  const [unavailablePeers, setUnavailablePeers] = useState<string[]>([])
  const [peerRequestFailed, setPeerRequestFailed] = useState(false)
  const [selectedId, setSelectedId] = useState<string>('')
  const [resuming, setResuming] = useState(false)
  const resumeRequest = useRef(false)
  const [rerunning, setRerunning] = useState('')
  const rerunPending = useRef(false)
  const [system, setSystem] = useState<SystemSnapshot>({})
  const [showComposer, setShowComposer] = useState(false)
  const composerOpening = useRef(false)
  const [catalogError, setCatalogError] = useState('')
  const [systemOnline, setSystemOnline] = useState(false)
  const [notice, setNotice] = useState('')
  const [view, setView] = useState<DashboardView>('overview')
  const observingPeers = view === 'archive' || view === 'compare'
  useEffect(() => {
    if (!observingPeers) return
    const controller = new AbortController()
    let timer: number | undefined
    const refresh = async () => {
      try {
        const response = await api.peerRuns(controller.signal)
        if (controller.signal.aborted) return
        setPeerRuns(response.runs)
        setUnavailablePeers(response.unavailable)
        setPeerRequestFailed(false)
      } catch {
        if (controller.signal.aborted) return
        setPeerRuns([])
        setUnavailablePeers([])
        setPeerRequestFailed(true)
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(refresh, 5_000)
      }
    }
    void refresh()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [observingPeers])
  const [showCommands, setShowCommands] = useState(false)
  const [entry, setEntry] = useState('')
  const [theme, setTheme] = useState<Theme>(initialTheme)
  const [compareIds, setCompareIds] = useState<string[]>([])
  const [workspaceIds, setWorkspaceIds] = useState<string[]>([])
  const workspaceLoaded = useRef('')
  const [projects, setProjects] = useState<Project[]>([])
  const [projectId, setProjectId] = useState<string>(() => window.localStorage.getItem('xdl.current.project') ?? '')
  const [experiment, setExperiment] = useState<Experiment | null>(null)
  const [showProjectPicker, setShowProjectPicker] = useState(false)
  const openCommands = useCallback(() => setShowCommands(true), [])
  useCommandShortcut(openCommands, showCommands || showComposer || showProjectPicker)

  useEffect(() => { applyTheme(theme) }, [theme])

  const currentProject = projects.find((project) => project.id === projectId) ?? projects[0]
  const scopeId = currentProject?.id
  const history = useRunHistory(scopeId, historyFilter && historyFilter.view === view && historyFilter.project === scopeId ? historyFilter.value : EMPTY_HISTORY_FILTER, view)
  const archiveRuns = useMemo(() => mergeRuns(runs, history.runs, peerRuns), [runs, history.runs, peerRuns])
  const compareRecords = useMemo(() => mergeRuns(archiveRuns, retainedCompare), [archiveRuns, retainedCompare])
  const filterHistory = (value: RunHistoryFilter) => setHistoryFilter({ view, project: scopeId, value })
  const healthAlerts = useHealthAlerts(currentProject?.id)
  const activeProject = useRef(currentProject?.id)
  activeProject.current = currentProject?.id
  const runsRequest = useRef<AbortController>()
  const [loadedRunsProject, setLoadedRunsProject] = useState('')
  const selectedRun = selectedId
    ? runs.find((run) => run.id === selectedId) ?? (focusedRecord?.id === selectedId ? focusedRecord : undefined)
    : runs[0]
  const selectedTemplate = templates.find((template) => template.id === selectedRun?.template_id)

  const refreshRuns = useCallback(async () => {
    const scope = currentProject?.id
    if (!scope || scope !== activeProject.current) return
    runsRequest.current?.abort()
    const controller = new AbortController()
    runsRequest.current = controller
    const isCurrent = () => !controller.signal.aborted && scope === activeProject.current
    try {
      const response = await api.runs(scope, undefined, controller.signal)
      if (!isCurrent()) return
      setRuns(response.runs)
      setLoadedRunsProject(scope)
      setSelectedId((current) => current || response.runs[0]?.id || '')
      if (workspaceLoaded.current !== scope) {
        workspaceLoaded.current = scope
        setWorkspaceIds(storedWorkspaceSelection(scope, response.runs))
      }
    } catch (error) {
      if (!isCurrent()) return
      setLoadedRunsProject(scope)
      setNotice(error instanceof Error ? error.message : l('Unable to load runs', '无法加载运行记录'))
    } finally {
      if (runsRequest.current === controller) runsRequest.current = undefined
    }
  }, [currentProject?.id])

  const openComposer = async () => {
    if (composerOpening.current) return
    composerOpening.current = true
    try {
      const response = await api.templates()
      setTemplates(response.templates)
      setCatalogError(response.reload_error ?? '')
      setShowComposer(true)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : l('Unable to load templates', '无法加载模板'))
    } finally {
      composerOpening.current = false
    }
  }

  useEffect(() => {
    let mounted = true
    api.templates().then((response) => {
      if (mounted) setTemplates((current) => current.length ? current : response.templates)
    }).catch(() => { /* Opening the composer retries and displays any request error. */ })
    api.system().then((systemResponse) => {
      setSystem(systemResponse.sample)
      setSystemOnline(true)
    }).catch((error) => setNotice(error instanceof Error ? error.message : l('Unable to connect', '无法连接服务')))
    api.projects().then((response) => {
      if (!mounted) return
      setProjects(response.projects)
      if (response.projects.length === 1 && response.projects[0].default) {
        const only = response.projects[0]
        if (only.experiment_count === 0 && only.run_count === 0 && !window.localStorage.getItem('xdl.current.project')) {
          setShowProjectPicker(true)
        }
      }
      setProjectId((current) => {
        if (response.projects.some((project) => project.id === current)) return current
        const stored = window.localStorage.getItem('xdl.current.project')
        if (stored && response.projects.some((project) => project.id === stored)) return stored
        return response.projects.find((project) => project.default)?.id ?? response.projects[0]?.id ?? ''
      })
    }).catch((error) => setNotice(error instanceof Error ? error.message : l('Unable to load projects', '无法加载项目列表')))
    return () => { mounted = false }
  }, [])

  useEffect(() => {
    if (!currentProject?.id) return
    window.localStorage.setItem('xdl.current.project', currentProject.id)
    setRuns([])
    setFocusedRecord(undefined)
    setRetainedCompare([])
    setHistoryFilter(undefined)
    setSelectedId('')
    setExperiment(null)
    setCompareIds([])
    setWorkspaceIds([])
    workspaceLoaded.current = ''
    void refreshRuns()
    const timer = window.setInterval(() => {
      // A slow response must be allowed to finish rather than being cancelled every tick.
      if (!runsRequest.current) void refreshRuns()
    }, 3000)
    return () => {
      window.clearInterval(timer)
      runsRequest.current?.abort()
      runsRequest.current = undefined
    }
  }, [currentProject?.id, refreshRuns])

  const needsDetail = Boolean(selectedId && !selectedRun && view === 'overview')
  useEffect(() => {
    if (!needsDetail || !scopeId) return
    const controller = new AbortController()
    void api.run(selectedId, scopeId, controller.signal).then((run) => {
      if (!controller.signal.aborted && activeProject.current === scopeId) setFocusedRecord(run)
    }).catch(() => {
      if (!controller.signal.aborted && activeProject.current === scopeId) setNotice(l('Unable to find the selected run', '无法找到所选运行'))
    })
    return () => controller.abort()
  }, [needsDetail, selectedId, scopeId])

  useEffect(() => {
    if (view !== 'compare' || !scopeId) return
    const controller = new AbortController()
    const missing = workspaceIds.filter((id) => !id.startsWith('peer/') && !compareRecords.some((run) => run.id === id))
    for (const id of missing) {
      void api.run(id, scopeId, controller.signal).then((run) => {
        if (!controller.signal.aborted && activeProject.current === scopeId) setRetainedCompare((previous) => mergeRuns([run], previous))
      }).catch(() => {
        if (!controller.signal.aborted && activeProject.current === scopeId) setNotice(l('Unable to load a saved comparison run', '无法加载已保存的对比运行'))
      })
    }
    return () => controller.abort()
  }, [view, scopeId, workspaceIds])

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
    const scope = currentProject?.id
    const restoring = action === 'resume-from-checkpoint'
    if (restoring) {
      if (resumeRequest.current) return
      resumeRequest.current = true
      setResuming(true)
    }
    try {
      const payload = checkpoint ? { resume_checkpoint: checkpoint } : undefined
      const response = await api.action(selectedRun.id, action, payload, scope) as Partial<Run>
      if (activeProject.current !== scope) return
      if (action === 'resume-from-checkpoint' && typeof response.id === 'string') {
        setRuns((current) => [response as Run, ...current.filter((run) => run.id !== response.id)])
        setSelectedId(response.id)
      }
      await refreshRuns()
    } catch (error) {
      if (activeProject.current === scope) setNotice(error instanceof Error ? error.message : l('Action rejected', '操作被拒绝'))
    } finally {
      if (restoring) {
        resumeRequest.current = false
        setResuming(false)
      }
    }
  }

  const openRun = (id: string) => {
    setFocusedRecord(archiveRuns.find((run) => run.id === id && !run.source))
    setSelectedId(id)
    setView('overview')
  }

  const rerunFromArchive = async (id: string) => {
    const scope = currentProject?.id
    if (!scope || rerunPending.current || !archiveRuns.some((run) => run.id === id && !run.source)) return
    rerunPending.current = true
    setRerunning(id)
    try {
      const run = await api.rerun(id, scope)
      if (activeProject.current !== scope) return
      setRuns((current) => [run, ...current.filter((item) => item.id !== run.id)])
      openRun(run.id)
    } catch (error) {
      if (activeProject.current === scope) setNotice(error instanceof Error ? error.message : l('Failed to rerun', '重跑失败'))
    } finally {
      rerunPending.current = false
      setRerunning('')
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
        setNotice(l(`Comparison supports up to ${COMPARE_LIMIT} runs`, `最多支持对比 ${COMPARE_LIMIT} 条运行`))
        return current
      }
      return [...current, id]
    })
  }
  const changeWorkspaceIds = (ids: string[]) => {
    setRetainedCompare(compareRecords.filter((run) => ids.includes(run.id)))
    setWorkspaceIds(ids)
    if (currentProject?.id) window.localStorage.setItem(`${WORKSPACE_STORAGE_PREFIX}${currentProject.id}`, JSON.stringify(ids))
  }

  const selectProject = (project: Project) => {
    if (project.id !== activeProject.current) {
      runsRequest.current?.abort()
      activeProject.current = project.id
      setRuns([])
      setFocusedRecord(undefined)
      setRetainedCompare([])
      setSelectedId('')
      setLoadedRunsProject('')
      setNotice('')
    }
    window.localStorage.setItem('xdl.current.project', project.id)
    setProjectId(project.id)
    setShowProjectPicker(false)
  }

  const projectCreated = (project: Project) => {
    setProjects((current) => current.some((item) => item.id === project.id)
      ? current.map((item) => item.id === project.id ? project : item)
      : [...current, project])
    selectProject(project)
    setView('projects')
  }

  const destinations: [DashboardView, string, string][] = [
    ['overview', 'Overview', '概览'], ['projects', 'Projects', '项目'], ['scripts', 'Training scripts', '训练脚本'],
    ['workflow', 'Workflow editor', '工作流编辑器'], ['compare', 'Compare', '对比'], ['archive', 'Run archive', '运行归档'], ['host', 'Host signals', '主机信号'],
  ]
  const commands: PaletteCommand[] = destinations.map(([id, en, zh]) => ({ id, label: l(en, zh), keywords: `${en} ${zh}`, action: () => setView(id) }))
  if (selectedRun?.status === 'running') commands.push({ id: 'pause', label: l('Pause focused run', '暂停当前运行'), action: () => void runAction('pause') })
  if (selectedRun?.status === 'paused') commands.push({ id: 'resume', label: l('Resume focused run', '继续当前运行'), action: () => void runAction('resume') })
  for (const run of runs) commands.push({ id: `run:${run.id}`, label: `${runLabel(run)} · ${run.id.slice(0, 6)}`, keywords: run.id, action: () => openRun(run.id) })

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand-mark"><span className="brand-glyph">X</span><div><strong>XDL</strong><small>{l('training observatory', '训练观测台')}</small></div></div>
      <nav className="side-nav">
        <button className={`nav-item ${view === 'overview' ? 'active' : ''}`} onClick={() => setView('overview')}><Gauge size={16} /> {l('Overview', '概览')} <span className="nav-count">{onlineRuns}</span></button>
        <button className={`nav-item ${view === 'projects' ? 'active' : ''}`} aria-current={view === 'projects' ? 'page' : undefined} onClick={() => setView('projects')}><FolderKanban size={16} /> {l('Projects', '项目')} <span className="nav-count muted">{projects.length || ''}</span></button>
        <button className={`nav-item ${view === 'scripts' ? 'active' : ''}`} aria-current={view === 'scripts' ? 'page' : undefined} onClick={() => {setEntry(''); setView('scripts')}}><GitBranch size={16} /> {l('Training scripts', '训练脚本')}</button>
        <button className={`nav-item ${view === 'compare' ? 'active' : ''}`} onClick={() => setView('compare')}><GitCompare size={16} /> {l('Compare', '对比')} <span className="nav-count muted">{workspaceIds.length || ''}</span></button>
        <button className={`nav-item ${view === 'archive' ? 'active' : ''}`} onClick={() => setView('archive')}><Layers3 size={16} /> {l('Run archive', '运行归档')}</button>
        <button className={`nav-item ${view === 'host' ? 'active' : ''}`} onClick={() => setView('host')}><Activity size={16} /> {l('Host signals', '主机信号')} <span className={`signal-dot ${systemOnline ? 'online' : ''}`} /></button>
      </nav>
      <div className="sidebar-footer"><div className="tiny-label">{l('CONTROL PLANE', '控制平面')}</div><div className="ssh-line"><span className="signal-dot online" /> {l('loopback / SSH', '本机回环 / SSH')}</div><div className="version">{l('dashboard 0.1 / xdl runtime', 'dashboard 0.1 / xdl 运行时')}</div></div>
    </aside>

    <main className="main-content console" id={view}>
      <header className="topbar">
        <div>{view === 'scripts' ? <><div className="eyebrow">{l('TRAINING INSPECTOR', '训练检查器')}</div><h1>{currentProject?.name} <span className="slash">/</span> {l('Training scripts', '训练脚本')}</h1></> : view === 'projects' ? <><div className="eyebrow">{l('PROJECT WORKBENCH', '项目工作台')}</div><h1>{currentProject?.name ?? l('Projects', '项目')} <span className="slash">/</span> {l('experiments', '实验')}</h1></> : view === 'workflow' ? <><div className="eyebrow">{l('WORKFLOW BUILDER', '工作流构建器')}</div><h1>{experiment?.name ?? l('Blank canvas', '空白画布')} <span className="slash">/</span> {l('training graph', '训练图')}</h1></> : view === 'compare' ? <><div className="eyebrow">{l('EXPERIMENT COMPARISON', '实验对比')}</div><h1>{l('Compare', '对比')} <span className="slash">/</span> {l('recorded metrics', '已记录指标')}</h1></> : view === 'archive' ? <><div className="eyebrow">{l('RUN ARCHIVE', '运行归档')}</div><h1>{l('All runs', '全部运行')} <span className="slash">/</span> {l('history', '历史')}</h1></> : view === 'host' ? <><div className="eyebrow">{l('HOST TELEMETRY', '主机遥测')}</div><h1>{l('Host signals', '主机信号')} <span className="slash">/</span> {l('live + history', '实时 + 历史')}</h1></> : <><div className="eyebrow">{l('LOCAL TRAINING CONTROL', '本地训练控制')}</div><h1>{l('Run room', '运行室')} <span className="slash">/</span> {l('overview', '概览')}</h1></>}</div>
        <div className="top-actions">
          <AlertBell feed={healthAlerts} onOpenRun={openRun} />
          <button type="button" className="project-chip" onClick={() => setShowProjectPicker(true)} title={currentProject?.project_root ?? l('Select project', '选择项目')}>
            <FolderKanban size={15} />
            <span><strong>{currentProject?.name ?? l('Select project', '选择项目')}</strong><small>{experiment?.name ?? (currentProject ? l('No experiment selected', '未选择实验') : l('Create or open a project', '新建或打开项目'))}</small></span>
            <ChevronRight size={14} />
          </button>
          <button className="icon-button" title={theme === 'dark' ? l('Switch to light theme', '切换到浅色主题') : l('Switch to dark theme', '切换到深色主题')} aria-label={theme === 'dark' ? l('Switch to light theme', '切换到浅色主题') : l('Switch to dark theme', '切换到深色主题')} aria-pressed={theme === 'dark'} onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
          </button>
          <button type="button" className="lang-toggle" title={l('Switch to Chinese', '切换到英文')} aria-label={l('Switch language to Chinese', '切换界面语言为英文')} onClick={() => setLanguage(language === 'zh' ? 'en' : 'zh')}>
            <span className={language === 'zh' ? 'active' : ''}>中</span><i>/</i><span className={language === 'en' ? 'active' : ''}>EN</span>
          </button>
          <button type="button" className="button subtle" title={l('Command palette (Ctrl/⌘+K)', '命令面板 (Ctrl/⌘+K)')} aria-label={l('Open command palette', '打开命令面板')} onClick={openCommands}>Ctrl/⌘ K</button>
          <div className="clock-chip"><span className="signal-dot online" />{systemOnline ? l('LIVE TELEMETRY', '实时遥测') : l('CONNECTING', '连接中')}</div>
          {view === 'workflow' ? <>
            <button className="button subtle" onClick={() => setView('overview')}><Gauge size={15} /> {l('Open monitor', '打开监控')}</button>
            {selectedRun && <button className="button subtle" onClick={() => {
              setView('overview')
              requestAnimationFrame(() => document.getElementById('artifacts')?.scrollIntoView({ behavior: 'smooth' }))
            }}>{l('Artifacts', '产物')}</button>}
          </> : <>
            <button className="button subtle mobile-view-toggle" onClick={() => {setEntry(''); setView('scripts')}}><GitBranch size={15} /> {l('Training scripts', '训练脚本')}</button>
            <button className="button primary" onClick={openComposer}><Plus size={16} /> {l('New run', '新建运行')}</button>
          </>}
        </div>
      </header>

      {notice && <div className="notice"><CircleAlert size={15} /> {notice}<button className="icon-button" title={l('Dismiss', '关闭')} onClick={() => setNotice('')}><X size={15} /></button></div>}
      {currentProject && loadedRunsProject !== currentProject.id && (view === 'overview' || view === 'compare' || view === 'archive') && <div className="notice" role="status"><LoaderCircle size={15} className="spin" /> {l('Loading project runs…', '正在加载项目运行记录…')}</div>}
      {observingPeers && (peerRequestFailed || unavailablePeers.length > 0) && <div className="notice" role="status"><CircleAlert size={15} /> {peerRequestFailed ? l('Remote records unavailable', '远端记录暂不可用') : `${l('Unavailable peers', '暂不可用的远端')}: ${unavailablePeers.join(', ')}`}</div>}

      {view === 'projects' ? (currentProject
        ? <ProjectWorkbench
          project={currentProject}
          experiment={experiment}
          onSelectExperiment={setExperiment}
          onScript={(path) => {setEntry(path); setView('scripts')}}
          onOpenGraph={() => setView('workflow')}
          onOpenRun={(id) => { setSelectedId(id); setView('overview') }}
          onNotice={setNotice}
        />
        : <ProjectOnboarding onOpen={() => setShowProjectPicker(true)} />)
        : view === 'scripts' ? (currentProject ? <ScriptInspector key={currentProject.id} project={currentProject} initialPath={entry} experiment={experiment} runs={runs} gpus={system.gpus ?? []} onRun={(id) => {setSelectedId(id); void refreshRuns(); setView('overview')}} /> : <ProjectOnboarding onOpen={() => setShowProjectPicker(true)} />)
        : view === 'workflow' ? <WorkflowEditor
          gpus={system.gpus ?? []}
          onQueued={(run) => { setSelectedId(run.id); refreshRuns() }}
          onNotice={setNotice}
          scope={currentProject ? { projectId: currentProject.id, experimentId: experiment?.id, revision: experiment?.revision } : undefined}
          initialSnapshot={experiment?.workflow}
          onExperimentSaved={setExperiment}
        /> : view === 'compare' ? <CompareWorkspace key={scopeId ?? 'none'} runs={compareRecords} selectedIds={workspaceIds} onSelectedChange={changeWorkspaceIds} theme={theme} onNotice={setNotice} projectId={scopeId} history={history} onFilterHistory={filterHistory} /> : view === 'archive' ? <RunArchive key={scopeId ?? 'none'} runs={archiveRuns} onOpen={openRun} onRerun={(id) => void rerunFromArchive(id)} rerunning={rerunning} history={history} onFilterHistory={filterHistory} /> : view === 'host' ? <HostSignals system={system} online={systemOnline} /> : <>
        <AlertBanner alert={healthAlerts.alerts[0]} onOpenRun={openRun} />
        <ConsoleStatus run={selectedRun} />
        <RunMatrix runs={runs} compareIds={compareIds} onToggleCompare={toggleCompare} onSelect={setSelectedId} theme={theme} projectId={currentProject?.id} />
        <section className="console-grid">
          {selectedRun ? <RunPanels key={selectedRun.id} run={selectedRun} template={selectedTemplate}
            applyRunState={applyRunState} refreshRuns={refreshRuns} onAction={runAction}
            runs={runs} selectedId={selectedRun?.id ?? ''} onSelect={setSelectedId} onNew={openComposer}
            compareRuns={compareRuns} colors={runColors} onExitCompare={() => setCompareIds([])} onOpenWorkspace={() => { changeWorkspaceIds(reconcileCompareSelection(runs, compareIds, WORKSPACE_LIMIT)); setView('compare') }}
            onResume={(path) => runAction('resume-from-checkpoint', path)} resuming={resuming} theme={theme} projectId={currentProject?.id}
            system={system} gpuOwners={gpuOwners} />
            : <div className="console-primary">
              <div className="console-col console-left">
                <GpuTelemetry gpus={system.gpus ?? []} owners={gpuOwners} onSelect={setSelectedId} />
                <HostBox system={system} />
              </div>
              <div className="console-col console-center"><EmptyState onNew={openComposer} /></div>
            </div>}
        </section>
      </>}
    </main>
    {showCommands && <CommandPalette commands={commands} onClose={() => setShowCommands(false)} />}
    {showProjectPicker && <ProjectPicker projects={projects} onClose={() => setShowProjectPicker(false)} onCreated={projectCreated} onNotice={setNotice} />}
    {showComposer && <RunComposer templates={templates} catalogError={catalogError} gpus={system.gpus ?? []} projectId={currentProject?.id} experimentId={experiment?.id} onClose={() => setShowComposer(false)} onCreated={(run) => { setShowComposer(false); setSelectedId(run.id); refreshRuns() }} />}
  </div>
}

function formatEta(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '—'
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))}m`
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
}

function ConsoleStatus({ run }: { run?: Run }) {
  const { l, language } = useI18n()
  const brand = l('XDL ▸ RUN-ROOM', 'XDL ▸ 运行室')
  if (!run) return <div className="console-status"><span className="cs-seg cs-brand">{brand}</span><span className="cs-seg">{l('no run selected', '未选择运行')}</span><span className="cs-grow" /></div>
  const total = run.total_train_steps ?? 0
  const progress = total > 0 ? Math.min(1, Math.max(0, run.last_step / total)) : run.status === 'succeeded' ? 1 : 0
  const stepText = `${run.last_step.toLocaleString()}${total > 0 ? `/${total.toLocaleString()}` : ''}`
  let eta = ''
  if (run.status === 'running' && total > 0 && run.started_at && progress > 0.005) {
    const elapsed = (Date.now() - Date.parse(run.started_at)) / 1000
    eta = formatEta(elapsed * (1 - progress) / progress)
  }
  return <div className="console-status">
    <span className="cs-seg cs-brand">{brand}</span>
    <span className="cs-seg cs-run">{run.config?.name ?? run.config?.workflow_name ?? run.template_id}</span>
    <span className={`cs-seg cs-state ${run.status}`}>[{statusLabel(run.status, language)}]</span>
    <span className="cs-seg">{l(`epoch ${run.last_epoch} · step ${stepText}`, `轮次 ${run.last_epoch} · 步数 ${stepText}`)}</span>
    {total > 0 && <span className="cs-seg cs-progress" title={`${(progress * 100).toFixed(1)}%`}><i style={{ width: `${progress * 100}%` }} /></span>}
    <span className="cs-seg">{(run.devices ?? []).length ? `${(run.devices ?? []).length}×GPU` : l('cpu', 'CPU')}</span>
    {eta && <span className="cs-seg">{l(`ETA ${eta}`, `预计 ${eta}`)}</span>}
    <span className="cs-grow" />
    <span className="cs-seg">{launcherLabel(run.launcher, language)}</span>
  </div>
}

function HostBox({ system }: { system: SystemSnapshot }) {
  const { l } = useI18n()
  return <section className="console-box host-box" id="system" aria-label="Host signals">
    <div className="box-title"><span>{l('HOST', '主机')}</span><span className="box-aux">{l('live', '实时')}</span></div>
    <div className="host-kv"><span>CPU</span><b>{Math.round(system.cpu_percent ?? 0)}%</b></div>
    <div className="host-kv"><span>{l('RAM', '内存')}</span><b>{system.memory ? `${formatBytes(system.memory.used)} / ${formatBytes(system.memory.total)}` : '—'}</b></div>
    <div className="host-kv"><span>{l('DISK', '磁盘')}</span><b>{system.disk ? l(`${formatBytes(system.disk.free)} free`, `${formatBytes(system.disk.free)} 可用`) : '—'}</b></div>
    <div className="host-kv"><span>{l('PROC', '进程')}</span><b>{system.processes ? `${system.processes.count} · ${Math.round(system.processes.cpu_percent)}% CPU` : '—'}</b></div>
  </section>
}

function RunRail({ runs, selectedId, onSelect, onNew }: { runs: Run[]; selectedId: string; onSelect: (id: string) => void; onNew: () => void }) {
  const { l, language } = useI18n()
  const queued = runs.filter((run) => run.status === 'queued')
  const ordered = [
    ...queued.sort((a, b) => (a.queue_position ?? Number.MAX_SAFE_INTEGER) - (b.queue_position ?? Number.MAX_SAFE_INTEGER)),
    ...runs.filter((run) => run.status !== 'queued'),
  ]
  const etaLabel = (run: Run) => {
    if (!run.estimated_start) return null
    const start = new Date(run.estimated_start)
    if (!Number.isFinite(start.getTime())) return null
    const sameDay = start.toDateString() === new Date().toDateString()
    const time = start.toLocaleString(language, { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', ...(!sameDay && { month: 'short', day: 'numeric' }) })
    return run.devices?.length ? l(`~${time} GPU start`, `预计 ${time} 开卡`) : l(`~${time} CPU start`, `预计 ${time} 启动 CPU`)
  }
  const progress = (run: Run) => {
    const total = run.total_train_steps
    if (total && total > 0) return Math.min(100, Math.max(0, run.last_step / total * 100))
    return run.status === 'succeeded' ? 100 : 0
  }
  return <aside className="run-rail" id="runs">
    <div className="rail-head"><div><div className="eyebrow">{l('WORK QUEUE', '工作队列')}</div><h2>{l('Runs', '运行')}</h2></div><button className="icon-button accent" title={l('Create a new run', '新建运行')} onClick={onNew}><ListPlus size={17} /></button></div>
    <div className="run-filter"><span>{l('ALL RUNS', '全部运行')}</span><span>{runs.length.toString().padStart(2, '0')}</span></div>
    {queued.length > 0 && <div className="run-filter">{l('Scan order; non-overlapping resources may start first. Times are estimates, not reservations.', '按检查顺序显示；资源不相交可先启动。时间为估算，不是预约。')}</div>}
    <div className="run-list">{ordered.length ? ordered.map((run) => <button className={`run-item ${run.id === selectedId ? 'selected' : ''}`} key={run.id} onClick={() => onSelect(run.id)}>
      <div className="run-item-top"><span className={`status-marker ${run.status}`} /><strong>{run.config?.workflow_name ?? run.config?.name ?? run.template_id}{run.parent_run_id ? l(` · resume ${run.parent_run_id.slice(0, 6)}`, ` · 续训 ${run.parent_run_id.slice(0, 6)}`) : ''}</strong><ChevronRight size={14} /></div>
      <div className="run-item-meta"><span>{statusLabel(run.status, language)}</span><span>{l(`${run.last_step} steps / epoch ${run.last_epoch}`, `${run.last_step} 步 / 第 ${run.last_epoch} 轮`)}</span></div>
      {run.status === 'queued' && run.queue_position !== undefined && <div className="run-item-meta"><span>{l(`${run.queue_position - 1} ahead`, `前面还有 ${run.queue_position - 1} 个`)}</span><span>{etaLabel(run)}</span></div>}
      <div className="run-progress"><span style={{ width: `${progress(run)}%` }} /></div>
    </button>) : <div className="empty-list">{l('No runs yet', '暂无运行记录')}</div>}</div>
    <button className="rail-new" onClick={onNew}><Plus size={15} /> {l('queue a run', '排队新运行')}</button>
  </aside>
}

function RunHeader({ run, template, onAction, resuming }: { run: Run; template?: Template; onAction: (action: string) => void; resuming: boolean }) {
  const { l, language } = useI18n()
  const live = LIVE.has(run.status)
  const devices = run.devices ?? []
  const deviceText = devices.length ? (devices.length > 4 ? `cuda / ${devices.length} GPUs` : `cuda / ${devices.map((device) => `GPU ${device}`).join(', ')}`) : l('cpu', 'CPU')
  return <div className="run-header">
    <div className="run-title"><div className={`large-status ${run.status}`}><span className="status-marker" /></div>
      <div><div className="eyebrow">{(template ? templateLabel(template.id, template.label, language) : undefined) ?? run.config?.workflow_name ?? run.config?.script_path ?? run.template_id} <span className="bullet">•</span> {run.id.slice(0, 12)}</div>
        <h2>{run.config?.name ?? l('Untitled run', '未命名运行')}</h2>
        <div className="run-subline"><span className={`status-word ${run.status}`}>{statusLabel(run.status, language)}</span><span>{deviceText}</span><span>{l(`epoch ${run.last_epoch}`, `第 ${run.last_epoch} 轮`)}</span></div>
      </div>
    </div>
    <div className="run-controls">
      {run.status === 'paused' || run.status === 'pause_requested' ? <button className="icon-button control" title={l('Resume', '继续训练')} onClick={() => onAction('resume')}><Play size={16} /></button> : live && <button className="icon-button control" title={l('Pause at batch boundary', '在批次边界暂停')} onClick={() => onAction('pause')}><Pause size={16} /></button>}
      {live && !run.config?.script_path && <button className="icon-button control" title={l('Save checkpoint and pause', '保存检查点并暂停')} onClick={() => onAction('checkpoint-pause')}><Save size={16} /></button>}
      {live && <button className="icon-button danger" title={l('Stop safely', '安全停止')} onClick={() => onAction('stop')}><Square size={15} /></button>}
      {ACTIVE.has(run.status) && run.status !== 'queued' && <button className="icon-button danger" title={l('Kill process', '强制终止进程')} onClick={() => onAction('kill')}><X size={16} /></button>}
      {!run.config?.script_path && ['checkpoint_paused', 'stopped'].includes(run.status) && run.checkpoint_path && (!run.total_train_steps || run.last_step < run.total_train_steps) && <button className="button subtle" disabled={resuming} onClick={() => onAction('resume-from-checkpoint')}><RotateCcw size={15} /> {l('Resume', '恢复训练')}</button>}
    </div>
  </div>
}

function RunPanels({ run, template, applyRunState, refreshRuns, onAction, runs, selectedId, onSelect, onNew, compareRuns, colors, onExitCompare, onOpenWorkspace, onResume, resuming, theme, projectId, system, gpuOwners }: {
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
  onOpenWorkspace: () => void
  onResume: (path: string) => void
  resuming: boolean
  theme: Theme
  projectId?: string
  system: SystemSnapshot
  gpuOwners: Record<number, GpuOwner>
}) {
  const [revision, setRevision] = useState(0)
  const refreshArtifacts = useCallback(() => setRevision((current) => current + 1), [])
  const stream = useRunStream(run.id, applyRunState, refreshRuns, refreshArtifacts, projectId)
  return <>
    <div className="console-primary">
      <div className="console-col console-left">
        <GpuTelemetry gpus={system.gpus ?? []} owners={gpuOwners} onSelect={onSelect} />
        <HostBox system={system} />
      </div>
      <div className="console-col console-center">
        <RunHeader run={run} template={template} onAction={onAction} resuming={resuming} />
        {compareRuns.length >= 2
          ? <ComparePanel runs={compareRuns} colors={colors} theme={theme} onExit={onExitCompare} onOpenWorkspace={onOpenWorkspace} projectId={projectId} />
          : <RunMetricsPanel runId={run.id} snapshot={stream.snapshot} state={stream.state} onRetry={stream.retry} theme={theme} projectId={projectId} />}
      </div>
      <WorkerLogPanel key={`${projectId ?? ''}:${run.id}`} runId={run.id} projectId={projectId} logs={stream.logs} logRevision={stream.logRevision} />
    </div>
    <div className="console-col console-right">
      <RunFacts run={run} template={template} projectId={projectId} />
      <RunRail runs={runs} selectedId={selectedId} onSelect={onSelect} onNew={onNew} />
      <ArtifactPanel run={run} revision={revision} onResume={onResume} resuming={resuming} projectId={projectId} />
    </div>
  </>
}

function RunFacts({ run, template, projectId }: { run: Run; template?: Template; projectId?: string }) {
  const { l, language } = useI18n()
  const [detail, setDetail] = useState<Run>()
  useEffect(() => {
    if (run.status !== 'failed') return
    const controller = new AbortController()
    void api.run(run.id, projectId, controller.signal).then((value) => {
      if (!controller.signal.aborted) setDetail(value)
    }).catch(() => { /* Older runs and unavailable details keep the error fallback. */ })
    return () => controller.abort()
  }, [run.id, run.status, run.updated_at, projectId])
  const digest = run.failure_digest ?? detail?.failure_digest
  return <section className="facts-panel">
    <div className="panel-head compact"><div><div className="eyebrow">{l('RUN RECORD', '运行记录')}</div><h3>{l('Facts', '详情')}</h3></div><Archive size={16} /></div>
    <dl>
      {run.config?.script_path ? <><div><dt>{l('Script', '脚本')}</dt><dd title={run.config.script_path}>{run.config.script_path.split('/').pop()}</dd></div><div><dt>SHA256</dt><dd title={run.config.script_sha256}>{run.config.script_sha256?.slice(0, 12)}</dd></div></>
        : run.workflow_id ? <><div><dt>{l('Workflow', '工作流')}</dt><dd title={run.workflow_id}>{run.config?.workflow_name ?? run.workflow_id}</dd></div><div><dt>{l('Snapshot', '快照')}</dt><dd title={run.workflow_snapshot_hash ?? ''}>{(run.workflow_snapshot_hash ?? '').slice(0, 12) || '—'}</dd></div><div><dt>{l('Profile', '执行配置')}</dt><dd>{run.config?.execution_profile ?? '—'}</dd></div><div><dt>{l('Compiler', '编译器')}</dt><dd>{run.compiler_version ?? '—'}</dd></div></>
          : <div><dt>{l('Template', '模板')}</dt><dd>{template ? templateLabel(template.id, template.label, language) : run.template_id}</dd></div>}
      <div><dt>{l('Duration', '耗时')}</dt><dd>{formatDuration(run.started_at, run.finished_at)}</dd></div>
      <div><dt>{l('Launcher', '启动方式')}</dt><dd>{launcherLabel(run.launcher, language)}</dd></div>
      <div><dt>{l('Process', '进程')}</dt><dd>{run.process_id ?? '—'}</dd></div>
      <div><dt>{l('Output', '输出目录')}</dt><dd title={run.output_dir}>{run.output_dir.split('/').pop()}</dd></div>
    </dl>
    {run.error_message && <div className="fact-error"><CircleAlert size={14} />{run.error_message}</div>}
    {digest && <details className="failure-digest" open>
      <summary>{l('Failure digest', '失败诊断')} · <code>{digest.exception_type}</code></summary>
      {digest.last_batch && <small>{l('Last reported batch', '最后上报批次')} · {l('step', '步')} {digest.last_batch.global_step ?? '—'} · {l('epoch', '轮')} {digest.last_batch.epoch ?? '—'}</small>}
      <pre tabIndex={0}>{digest.stderr_tail.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, '')}</pre>
    </details>}
  </section>
}

function EmptyState({ onNew }: { onNew: () => void }) {
  const { l } = useI18n()
  return <div className="empty-state"><div className="empty-orbit"><Activity size={28} /></div><div className="eyebrow">{l('NO ACTIVE SELECTION', '暂无活动选择')}</div><h2>{l('Queue the first run', '创建并排队第一条运行')}</h2><button className="button primary" onClick={onNew}><Plus size={16} /> {l('New run', '新建运行')}</button></div>
}

function ProjectOnboarding({ onOpen }: { onOpen: () => void }) {
  const { l } = useI18n()
  return <div className="project-onboarding">
    <div className="empty-orbit"><FolderOpen size={28} /></div>
    <div className="eyebrow">{l('PROJECT WORKBENCH', '项目工作台')}</div>
    <h2>{l('Open an existing training project or create your first one', '打开已有训练项目, 或创建第一个项目')}</h2>
    <p>{l('Project folders hold scripts, graphs, configs and experiment notes. Output folders separately store weights, logs and run snapshots.', '项目目录保存脚本、图、配置与实验笔记; 产物目录独立保存权重、日志和运行快照。')}</p>
    <button className="button primary" onClick={onOpen}><FolderKanban size={16} /> {l('Create or open project', '新建或打开项目')}</button>
  </div>
}

function RunComposer({ templates, catalogError, gpus, projectId, experimentId, onClose, onCreated }: { templates: Template[]; catalogError: string; gpus: NonNullable<SystemSnapshot['gpus']>; projectId?: string; experimentId?: string; onClose: () => void; onCreated: (run: Run) => void }) {
  const { l, language } = useI18n()
  const [templateId, setTemplateId] = useState(templates[0]?.id ?? '')
  const template = templates.find((item) => item.id === templateId)
  const [values, setValues] = useState<Record<string, unknown>>(() => defaultsFor(templates[0]))
  const [launcher, setLauncher] = useState('none')
  const [accelerator, setAccelerator] = useState<'cpu' | 'cuda' | 'xpu' | 'auto'>('cpu')
  const [devices, setDevices] = useState<number[]>([])
  const availableDevices = gpus.filter((gpu) => (gpu.accelerator ?? 'cuda') === accelerator)
  const [name, setName] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState('')
  const closeButton = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    const trigger = document.activeElement
    closeButton.current?.focus()
    return () => { if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus() }
  }, [])
  useEffect(() => {
    const dismiss = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || event.isComposing || event.target instanceof HTMLSelectElement) return
      event.preventDefault()
      onClose()
    }
    window.addEventListener('keydown', dismiss)
    return () => window.removeEventListener('keydown', dismiss)
  }, [onClose])
  useEffect(() => { setValues(defaultsFor(template)) }, [templateId])
  const setValue = (field: TemplateField, value: unknown) => setValues((current) => ({ ...current, [field.path]: field.type === 'integer' ? Number(value) : field.type === 'number' ? Number(value) : value }))
  const submit = async (event: Event) => {
    event.preventDefault()
    setSubmitting(true)
    setSubmitError('')
    try {
      const run = await api.submit({ template_id: templateId, template_revision: template?.revision, name: name || undefined, parameters: values, launcher, accelerator, devices }, projectId, experimentId)
      onCreated(run)
    } catch (error) {
      setSubmitError(error instanceof Error ? error.message : l('Submission rejected', '提交被拒绝'))
    } finally { setSubmitting(false) }
  }
  return <div className="modal-backdrop" onClick={(event) => { if (event.target === event.currentTarget) onClose() }}>
    <section className="composer" role="dialog" aria-labelledby="composer-title">
      <div className="composer-head">
        <div><div className="eyebrow">{l('QUEUE / CONFIGURE', '排队 / 配置')}</div><h2 id="composer-title">{l('New training run', '新建训练运行')}</h2></div>
        <button ref={closeButton} className="icon-button" title={l('Close', '关闭')} onClick={onClose}><X size={17} /></button>
      </div>
      <form onSubmit={submit}>
        {catalogError && <div className="fact-error" role="status">{l('Using previous templates.', '沿用上一版模板。')} {catalogError}</div>}
        {submitError && <div className="fact-error" role="alert">{submitError}</div>}
        <label className="field"><span>{l('Template', '模板')}</span><select value={templateId} onChange={(event) => setTemplateId((event.target as HTMLSelectElement).value)}>{templates.map((item) => <option value={item.id} key={item.id}>{templateLabel(item.id, item.label, language)}</option>)}</select></label>
        <label className="field"><span>{l('Run name', '运行名称')}</span><input value={name} onInput={(event) => setName((event.target as HTMLInputElement).value)} placeholder={template?.fields.find((field) => field.path === 'runtime.experiment_name')?.default?.toString() ?? l('optional', '可选')} /></label>
        <div className="form-grid">{template?.fields.filter((field) => field.path !== 'runtime.experiment_name').map((field) => <TemplateInput key={field.path} field={field} value={values[field.path]} onChange={(value) => setValue(field, value)} />)}</div>
        <div className="form-rule"><span>{l('EXECUTION', '执行方式')}</span></div>
        <div className="form-grid two">
          <label className="field"><span>{l('Launcher', '启动器')}</span><select value={launcher} onChange={(event) => setLauncher((event.target as HTMLSelectElement).value)}><option value="none">{l('Single process', '单进程')}</option><option value="torchrun">Torchrun</option><option value="accelerate">Accelerate</option></select></label>
          <label className="field"><span>{l('Accelerator', '加速器')}</span><select value={accelerator} onChange={(event) => { setAccelerator((event.target as HTMLSelectElement).value as 'cpu' | 'cuda' | 'xpu' | 'auto'); setDevices([]) }}><option value="cpu">CPU</option><option value="cuda">NVIDIA CUDA</option><option value="xpu">Intel XPU</option><option value="auto">{l('Automatic', '自动选择')}</option></select></label>
          <div className="field"><span>{l('GPU IDs', 'GPU 编号')} <small>({l('select manually', '手动选择')})</small></span>
            <div className="gpu-select">{accelerator === 'cpu' ? <span className="no-gpu">{l('CPU does not reserve accelerator devices', 'CPU 模式不占用加速器设备')}</span> : accelerator === 'auto' ? <span className="no-gpu">{l('The framework will choose a device; this run is exclusive', '框架将自动选择设备, 此运行会独占队列')}</span> : availableDevices.length ? availableDevices.map((gpu) => <button type="button" key={`${gpu.accelerator ?? 'cuda'}:${gpu.index}`} className={`gpu-choice ${devices.includes(gpu.index) ? 'selected' : ''}`} aria-pressed={devices.includes(gpu.index)} onClick={() => setDevices((current) => current.includes(gpu.index) ? current.filter((item) => item !== gpu.index) : [...current, gpu.index].sort((a, b) => a - b))}><span>{gpu.name ?? `${accelerator.toUpperCase()} ${gpu.index}`}</span><b>{gpu.utilization === undefined ? '—' : `${Math.round(gpu.utilization)}%`}</b></button>) : <span className="no-gpu">{l(`No ${accelerator.toUpperCase()} devices reported`, `未检测到 ${accelerator.toUpperCase()} 设备`)}</span>}</div>
          </div>
        </div>
        <div className="composer-foot">
          <span className="composer-note"><Settings2 size={14} /> {l('Validated against XDL schema on start', '启动时按 XDL schema 校验')}</span>
          <button className="button primary" disabled={submitting || !templateId || ((accelerator === 'cuda' || accelerator === 'xpu') && devices.length === 0) || (template?.requires_gpu && accelerator === 'cpu')}>{submitting ? <LoaderCircle className="spin" size={16} /> : <Play size={16} />} {l('Queue run', '排队运行')}</button>
        </div>
      </form>
    </section>
  </div>
}

function TemplateInput({ field, value, onChange }: { field: TemplateField; value: unknown; onChange: (value: unknown) => void }) {
  const { l, language } = useI18n()
  const label = templateFieldLabel(field.label, language)
  if (field.type === 'boolean') return <label className="field check-field"><span>{label}</span><button type="button" className={`toggle ${value ? 'on' : ''}`} aria-pressed={Boolean(value)} onClick={() => onChange(!value)}><i /></button></label>
  return <label className="field"><span>{label}{field.required && <em>*</em>}</span><input type={field.type === 'integer' || field.type === 'number' ? 'number' : 'text'} value={String(value ?? '')} min={field.min} max={field.max} step={field.type === 'number' ? 'any' : 1} required={field.required} onInput={(event) => onChange((event.target as HTMLInputElement).value)} placeholder={field.type === 'data_directory' ? l('relative to data_root', '相对 data_root 的路径') : undefined} /></label>
}

function defaultsFor(template?: Template): Record<string, unknown> {
  return Object.fromEntries(template?.fields.map((field) => [field.path, field.default ?? (field.type === 'boolean' ? false : '')]) ?? [])
}

const root = document.getElementById('app')
if (root) render(<App />, root)

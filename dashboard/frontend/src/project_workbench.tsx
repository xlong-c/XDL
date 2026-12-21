import { useCallback, useEffect, useMemo, useState } from 'preact/hooks'
import {
  Archive, ArrowRight, Check, ChevronDown, ChevronRight, CircleAlert, Code2, Copy, FileCode2, FileJson2, FileText, Folder, FolderOpen,
  GitBranch, LoaderCircle, NotebookPen, Play, Plus, RefreshCw, RotateCcw, Save, X,
} from 'lucide-preact'
import { api, Experiment, Project, ProjectFileContent, ProjectFileEntry, Run } from './api'
import { ConversionViews } from './conversion_views'
import { ExperimentSummaryPanel } from './experiment_summary'
import { TemplateDefaultsEditor } from './template_defaults_editor'
import { formatBytes } from './api'
import { filterProjectEntries, visibleTreeRows } from './project_tree'
import { statusLabel, useI18n } from './i18n'

type ProjectWorkbenchProps = {
  project: Project
  experiment: Experiment | null
  onSelectExperiment: (experiment: Experiment | null) => void
  onScript: (path: string) => void
  onOpenGraph: () => void
  onOpenRun: (runId: string) => void
  onNotice: (message: string) => void
}

type Panel = 'experiment' | 'file' | 'convert' | 'summary' | 'templates'

export function ProjectWorkbench({ project, experiment, onSelectExperiment, onScript, onOpenGraph, onOpenRun, onNotice }: ProjectWorkbenchProps) {
  const { l, language } = useI18n()
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [files, setFiles] = useState<ProjectFileEntry[]>([])
  const [file, setFile] = useState<ProjectFileContent | null>(null)
  const [panel, setPanel] = useState<Panel>('experiment')
  const [loading, setLoading] = useState(true)
  const [fileLoading, setFileLoading] = useState(false)
  const [error, setError] = useState('')
  const [creating, setCreating] = useState(false)
  const [newName, setNewName] = useState('')
  const [newPurpose, setNewPurpose] = useState('')
  const [notes, setNotes] = useState('')
  const [purpose, setPurpose] = useState('')
  const [saving, setSaving] = useState(false)
  const [runs, setRuns] = useState<Run[]>([])
  const [runsLoading, setRunsLoading] = useState(false)
  const [copying, setCopying] = useState(false)
  const [rescanning, setRescanning] = useState(false)
  const [rerunning, setRerunning] = useState('')
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set())

  const loadExperiments = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const response = await api.experiments(project.id)
      setExperiments(response.experiments)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Failed to load experiments', '实验列表加载失败'))
    } finally {
      setLoading(false)
    }
  }, [project.id])

  const loadFiles = useCallback(async () => {
    try {
      const response = await api.projectFiles(project.id, { depth: 6 })
      setFiles(response.entries)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Failed to load project files', '项目文件加载失败'))
    }
  }, [project.id])

  useEffect(() => { void loadExperiments(); void loadFiles() }, [loadExperiments, loadFiles])
  useEffect(() => { setExpanded(new Set()) }, [project.id])

  useEffect(() => {
    if (experiment) {
      setNotes(experiment.notes)
      setPurpose(experiment.purpose)
    } else {
      setNotes('')
      setPurpose('')
    }
  }, [experiment?.id, experiment?.revision])

  const loadRuns = useCallback(async () => {
    if (!experiment) {
      setRuns([])
      return
    }
    setRunsLoading(true)
    try {
      const response = await api.experimentRuns(experiment.id, project.id)
      setRuns(response.runs)
    } catch {
      setRuns([])
    } finally {
      setRunsLoading(false)
    }
  }, [experiment?.id, project.id])

  useEffect(() => { void loadRuns() }, [loadRuns])

  const selectExperiment = async (id: string) => {
    try {
      const full = await api.experiment(id, project.id)
      onSelectExperiment(full)
      setPanel('experiment')
    } catch (reason) {
      onNotice(reason instanceof Error ? reason.message : l('Failed to load experiment', '实验加载失败'))
    }
  }

  const createExperiment = async (event: Event) => {
    event.preventDefault()
    const name = newName.trim()
    if (!name) return
    setSaving(true)
    try {
      const created = await api.createExperiment(project.id, { name, purpose: newPurpose.trim() })
      setExperiments((current) => [...current, created])
      setNewName('')
      setNewPurpose('')
      setCreating(false)
      onSelectExperiment(created)
      onNotice(l(`Experiment ${created.name} created`, `实验 ${created.name} 已创建`))
    } catch (reason) {
      onNotice(reason instanceof Error ? reason.message : l('Failed to create experiment', '创建实验失败'))
    } finally {
      setSaving(false)
    }
  }

  const saveNotes = async () => {
    if (!experiment) return
    setSaving(true)
    try {
      const saved = await api.updateExperiment(experiment.id, project.id, {
        expected_revision: experiment.revision,
        notes,
        purpose,
      })
      onSelectExperiment(saved)
      setExperiments((current) => current.map((item) => item.id === saved.id ? { ...item, ...saved } : item))
      onNotice(l(`Experiment revision ${saved.revision} saved`, `实验修订 ${saved.revision} 已保存`))
    } catch (reason) {
      onNotice(reason instanceof Error ? reason.message : l('Failed to save experiment', '保存实验失败'))
    } finally {
      setSaving(false)
    }
  }

  const copyExperiment = async () => {
    if (!experiment) return
    setCopying(true)
    try {
      const copied = await api.copyExperiment(experiment.id, project.id)
      setExperiments((current) => [...current, copied])
      onSelectExperiment(copied)
      onNotice(l(`Copied as ${copied.name}`, `已复制为 ${copied.name}`))
    } catch (reason) {
      onNotice(reason instanceof Error ? reason.message : l('Failed to copy experiment', '复制实验失败'))
    } finally {
      setCopying(false)
    }
  }

  const queueRun = async () => {
    if (!experiment || !experiment.workflow_id) {
      onNotice(l('Save the experiment graph in the workflow view before queueing a run', '请先在工作流视图保存实验图, 再排队运行'))
      return
    }
    try {
      const run = await api.submitExperimentRun(experiment.id, project.id, { name: experiment.name })
      setRuns((current) => [run, ...current])
      onNotice(l(`Queued ${run.id.slice(0, 8)}`, `已排队 ${run.id.slice(0, 8)}`))
      onOpenRun(run.id)
    } catch (reason) {
      onNotice(reason instanceof Error ? reason.message : l('Failed to queue run', '排队失败'))
    }
  }

  const rescan = async () => {
    setRescanning(true)
    try {
      const result = await api.rescanProject(project.id)
      await loadExperiments()
      await loadRuns()
      const missing = result.missing_artifacts.length
      onNotice(l(`Index complete: ${result.indexed} added, ${result.skipped} skipped${missing ? `, ${missing} missing artifacts` : ''}`, `索引完成: 新增 ${result.indexed} 条, 跳过 ${result.skipped} 条${missing ? `, 缺失 ${missing} 个产物` : ''}`))
    } catch (reason) {
      onNotice(reason instanceof Error ? reason.message : l('Failed to rebuild index', '重建索引失败'))
    } finally {
      setRescanning(false)
    }
  }

  const rerun = async (runId: string) => {
    setRerunning(runId)
    try {
      const run = await api.rerun(runId, project.id)
      setRuns((current) => [run, ...current])
      onNotice(l(`Rerun from frozen snapshot ${run.id.slice(0, 8)}`, `已从冻结快照复跑 ${run.id.slice(0, 8)}`))
      onOpenRun(run.id)
    } catch (reason) {
      onNotice(reason instanceof Error ? reason.message : l('Failed to rerun', '复跑失败'))
    } finally {
      setRerunning('')
    }
  }

  const openFile = async (entry: ProjectFileEntry) => {
    if (entry.kind === 'directory') return
    if (entry.path.endsWith('.py')) return onScript(entry.path)
    setFileLoading(true)
    setError('')
    try {
      const content = await api.projectFile(project.id, entry.path)
      setFile(content)
      setPanel('file')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Failed to read file', '文件读取失败'))
    } finally {
      setFileLoading(false)
    }
  }

  const sourceFiles = useMemo(() => filterProjectEntries(files), [files])
  const treeRows = useMemo(() => visibleTreeRows(sourceFiles, expanded), [sourceFiles, expanded])
  const totalFiles = useMemo(() => sourceFiles.filter((entry) => entry.kind === 'file').length, [sourceFiles])
  const toggleDirectory = (path: string) => setExpanded((current) => {
    const next = new Set(current)
    if (next.has(path)) next.delete(path)
    else next.add(path)
    return next
  })

  return <section className="project-workbench" aria-label={l('Project workbench', '项目工作台')}>
    <aside className="workbench-files">
      <div className="workbench-pane-head">
        <div><div className="eyebrow">{l('PROJECT FILES', '项目文件')}</div><h2 title={project.project_root}>{project.name}</h2></div>
        <div className="pane-actions">
          <button type="button" className="icon-button" title={l('Rebuild index from run summaries', '从运行摘要重建索引')} disabled={rescanning} onClick={() => void rescan()}>{rescanning ? <LoaderCircle size={14} className="spin" /> : <Archive size={14} />}</button>
          <button type="button" className="icon-button" title={l('Refresh files', '刷新文件')} onClick={() => void loadFiles()}><RefreshCw size={14} /></button>
        </div>
      </div>
      <div className="project-roots" title={project.project_root}>
        <span>{l('CODE', '代码')}</span><code>{project.project_root}</code>
      </div>
      <div className="project-roots" title={project.output_root}>
        <span>{l('OUTPUT', '产物')}</span><code>{project.output_root}</code>
      </div>
      <div className="file-tree" role="tree" aria-label={l('Project files', '项目文件')}>
        {treeRows.map((entry) => {
          const depth = entry.path.split('/').length - 1
          const open = entry.kind === 'directory' && expanded.has(entry.path)
          return <button
            type="button"
            role="treeitem"
            aria-expanded={entry.kind === 'directory' ? open : undefined}
            key={entry.path}
            className={`file-row ${entry.kind === 'directory' ? 'dir' : ''} ${file?.path === entry.path ? 'active' : ''}`}
            style={{ '--depth': String(depth) } as Record<string, string>}
            title={entry.path}
            onClick={() => entry.kind === 'directory' ? toggleDirectory(entry.path) : void openFile(entry)}
          >
            <i className="tree-caret" aria-hidden="true">{entry.kind === 'directory' ? (open ? <ChevronDown size={12} /> : <ChevronRight size={12} />) : null}</i>
            {entry.kind === 'directory' ? (open ? <FolderOpen size={14} /> : <Folder size={14} />) : <FileCode2 size={14} />}
            <span>{entry.name}</span>
            {entry.kind === 'file' && entry.size !== undefined && <small>{formatBytes(entry.size)}</small>}
          </button>
        })}
        {!sourceFiles.length && <div className="workbench-empty">{l('No source files in the project directory', '项目目录暂无源码文件')}</div>}
      </div>
      <div className="file-count">
        <span>{l(`${totalFiles} files`, `${totalFiles} 个文件`)}</span>
        {expanded.size > 0 && <button type="button" onClick={() => setExpanded(new Set())}>{l('collapse all', '全部折叠')}</button>}
      </div>
    </aside>

    <main className="workbench-main">
      <div className="workbench-tabs">
        <select
          className="mobile-experiment-select"
          aria-label={l('Select experiment', '选择实验')}
          value={experiment?.id ?? ''}
          onChange={(event) => {
            const id = (event.target as HTMLSelectElement).value
            if (id) void selectExperiment(id)
          }}
        >
          <option value="">{l('Select experiment…', '选择实验…')}</option>
          {experiments.map((item) => <option key={item.id} value={item.id}>{item.name} · {l('rev', '修订')} {item.revision}</option>)}
        </select>
        <button type="button" className={panel === 'experiment' ? 'active' : ''} onClick={() => setPanel('experiment')}><NotebookPen size={14} /> {l('Experiment', '实验')}</button>
        {experiment && <button type="button" className={panel === 'summary' ? 'active' : ''} onClick={() => setPanel('summary')}>{l('Summary', '摘要')}</button>}
        <button type="button" className={panel === 'file' ? 'active' : ''} disabled={!file} onClick={() => setPanel('file')}><FileText size={14} /> {file?.path.split('/').pop() ?? l('File', '文件')}</button>
        {experiment?.workflow_id && <button type="button" className={panel === 'convert' ? 'active' : ''} onClick={() => setPanel('convert')}><Code2 size={14} /> YAML / Python</button>}
        <button type="button" className={panel === 'templates' ? 'active' : ''} onClick={() => setPanel('templates')}><Code2 size={14} /> {l('Templates', '模板')}</button>
        <span className="workbench-tab-grow" />
        {experiment && <>
          {experiment.workflow_id && <span className="workflow-chip"><GitBranch size={12} /> {experiment.workflow_snapshot_hash?.slice(0, 8)}</span>}
        </>}
      </div>

      {error && <div className="form-error workbench-error" role="alert"><CircleAlert size={14} /> {error}<button type="button" className="icon-button" onClick={() => setError('')}><X size={14} /></button></div>}

      {panel === 'templates' ? <div className="workbench-scroll"><TemplateDefaultsEditor /></div>
        : panel === 'file' && file ? <FileViewer file={file} /> : panel === 'summary' && experiment ? <div className="workbench-scroll"><ExperimentSummaryPanel key={`${project.id}/${experiment.id}`} experiment={experiment} projectId={project.id} onOpenRun={onOpenRun} /></div> : panel === 'convert' && experiment ? <ConversionViews project={project} experiment={experiment} files={sourceFiles} onExperimentSaved={onSelectExperiment} onNotice={onNotice} /> : <div className="workbench-scroll">
        {!experiment ? <div className="workbench-hero">
          <div className="workbench-hero-mark"><GitBranch size={24} /></div>
          <div className="eyebrow">{l('PROJECT → EXPERIMENT → RUN', '项目 → 实验 → 运行')}</div>
          <h2>{l('Choose a training script', '选择训练脚本')}</h2>
          <p>{l('Open a Python file to inspect its model and training steps. After creating an experiment, runs and notes are saved per experiment.', '打开 Python 文件查看模型和训练步骤。创建实验后，可以按实验保存运行记录和笔记。')}</p>
          <button type="button" className="button primary" onClick={() => onScript('')}>{l('Browse training scripts', '浏览训练脚本')}</button>
          <button type="button" className="button subtle" onClick={() => setCreating(true)}><Plus size={15} /> {l('New experiment', '新建实验')}</button>
        </div> : <div className="experiment-detail">
          <header className="experiment-head">
            <div>
              <div className="eyebrow">{l(`EXPERIMENT · REVISION ${experiment.revision}`, `实验 · 修订 ${experiment.revision}`)}</div>
              <h1>{experiment.name}</h1>
              <div className="experiment-meta">
                <span>{experiment.workflow_id ? l('Workflow saved', '已保存工作流') : l('Can associate script runs', '可关联脚本运行')}</span>
                <span>{l(`${runs.length} runs`, `${runs.length} 条运行`)}</span>
                <span>{l('updated', '更新于')} {new Date(experiment.updated_at).toLocaleString(language === 'zh' ? 'zh-CN' : 'en-US')}</span>
              </div>
            </div>
            <div className="experiment-actions">
              <button type="button" className="button subtle" onClick={() => void copyExperiment()} disabled={copying}><Copy size={13} /> {l('Copy experiment', '复制实验')}</button>
              <button type="button" className="button primary" onClick={() => onScript('')}>{l('Training scripts', '训练脚本')}</button>
              <button type="button" className="button subtle" onClick={onOpenGraph}><GitBranch size={14} /> {l('Open workflow', '打开工作流')}</button>
              <button type="button" className="button subtle" disabled={saving} onClick={() => void saveNotes()}>{saving ? <LoaderCircle size={14} className="spin" /> : <Save size={14} />} {l('Save notes', '保存笔记')}</button>
              {experiment.workflow_id && <button type="button" className="button subtle" onClick={() => void queueRun()}><Play size={14} /> {l('Queue run', '排队运行')}</button>}
            </div>
          </header>
          <label className="field"><span>{l('Experiment purpose', '实验目的')}</span><input value={purpose} onInput={(event) => setPurpose((event.target as HTMLInputElement).value)} placeholder={l('What does this experiment aim to verify?', '这次实验想验证什么')} /></label>
          <label className="field notes-field"><span>{l('Experiment notes', '实验笔记')}</span><textarea value={notes} rows={12} onInput={(event) => setNotes((event.target as HTMLTextAreaElement).value)} placeholder={l('Record parameters, observations and conclusions. Each save creates a new revision.', '记录参数、观察和结论。每次保存会生成新修订。')} /></label>
          <div className="experiment-facts">
            <div><dt>{l('Project', '项目')}</dt><dd>{project.name}</dd></div>
            <div><dt>{l('Experiment ID', '实验 ID')}</dt><dd><code>{experiment.id}</code></dd></div>
            <div><dt>{l('Workflow', '工作流')}</dt><dd>{experiment.workflow_id ? <code>{experiment.workflow_id}</code> : l('not saved', '未保存')}</dd></div>
            <div><dt>{l('Snapshot', '快照')}</dt><dd>{experiment.workflow_snapshot_hash?.slice(0, 16) ?? '—'}</dd></div>
          </div>
        </div>}
      </div>}
    </main>

    <aside className="workbench-runs">
      <div className="workbench-pane-head">
        <div><div className="eyebrow">{l('EXPERIMENT RUNS', '实验运行')}</div><h2>{l('Run history', '运行记录')}</h2></div>
        <button type="button" className="icon-button" title={l('Refresh runs', '刷新运行')} onClick={() => void loadRuns()}><RefreshCw size={14} /></button>
      </div>
      {runsLoading && <div className="workbench-empty"><LoaderCircle size={15} className="spin" /> {l('Loading runs…', '加载运行…')}</div>}
      {!runsLoading && !runs.length && <div className="workbench-empty">{l('No runs for this experiment yet. Save the graph, then queue a run.', '这个实验还没有运行。保存图后点击排队运行。')}</div>}
      <div className="experiment-run-list">
        {runs.map((run) => <div className="experiment-run-wrap" key={run.id}>
          <button type="button" className="experiment-run" onClick={() => onOpenRun(run.id)}>
            <div className="experiment-run-top">
              <span className={`status-marker ${run.status}`} />
              <strong>{run.config?.name ?? run.id.slice(0, 8)}</strong>
              <ArrowRight size={13} />
            </div>
            <div className="experiment-run-meta"><span>{statusLabel(run.status, language)}</span><span>{l(`epoch ${run.last_epoch} · step ${run.last_step}${run.total_train_steps ? `/${run.total_train_steps}` : ''}`, `第 ${run.last_epoch} 轮 · 步 ${run.last_step}${run.total_train_steps ? `/${run.total_train_steps}` : ''}`)}</span></div>
            <small title={run.output_dir}>{run.output_dir}</small>
          </button>
          {run.workflow_id && <button type="button" className="rerun-link" disabled={rerunning === run.id} onClick={() => void rerun(run.id)}>
            <RotateCcw size={11} /> {rerunning === run.id ? l('Rerunning…', '复跑中…') : l('Rerun from snapshot', '从快照复跑')}
          </button>}
        </div>)}
      </div>
      <div className="workbench-run-foot"><Archive size={13} /><span>{l('Artifacts are isolated by', '产物按')} <code>{l('experiment/run', '实验/运行')}</code> {l('', '隔离')}</span></div>
    </aside>

    <aside className="workbench-experiments">
      <div className="workbench-pane-head">
        <div><div className="eyebrow">{l('PROJECT EXPERIMENTS', '项目实验')}</div><h2>{l('Experiments', '实验列表')}</h2></div>
        <button type="button" className="icon-button" title={l('New experiment', '新建实验')} onClick={() => setCreating(true)}><Plus size={15} /></button>
      </div>
      {loading && <div className="workbench-empty"><LoaderCircle size={15} className="spin" /> {l('Loading experiments…', '加载实验…')}</div>}
      {!loading && !experiments.length && <div className="workbench-empty">{l('No experiments yet. Create a Baseline to start.', '还没有实验。新建 Baseline 开始。')}</div>}
      <div className="experiment-list">
        {experiments.map((item) => <button type="button" key={item.id} className={`experiment-item ${experiment?.id === item.id ? 'active' : ''}`} onClick={() => void selectExperiment(item.id)}>
          <div><strong>{item.name}</strong><span>{l('rev', '修订')} {item.revision}</span></div>
          <small>{item.workflow_id ? l('workflow saved', '已保存工作流') : l('draft only', '仅草稿')}</small>
        </button>)}
      </div>
      {creating && <form className="new-experiment" onSubmit={(event) => void createExperiment(event)}>
        <div className="new-experiment-head"><strong>{l('New experiment', '新建实验')}</strong><button type="button" className="icon-button" onClick={() => setCreating(false)}><X size={14} /></button></div>
        <label className="field"><span>{l('Name', '名称')}</span><input autoFocus value={newName} onInput={(event) => setNewName((event.target as HTMLInputElement).value)} placeholder="Baseline" /></label>
        <label className="field"><span>{l('Purpose', '目的')}</span><input value={newPurpose} onInput={(event) => setNewPurpose((event.target as HTMLInputElement).value)} placeholder={l('optional', '可选')} /></label>
        <button type="submit" className="button primary" disabled={saving || !newName.trim()}>{saving ? <LoaderCircle size={14} className="spin" /> : <Check size={14} />} {l('Create', '创建')}</button>
      </form>}
    </aside>
  </section>
}

function FileViewer({ file }: { file: ProjectFileContent }) {
  const { l } = useI18n()
  if (file.kind === 'binary') {
    return <div className="file-viewer binary">
      <div className="binary-card">
        <FileJson2 size={28} />
        <h3>{file.path.split('/').pop()}</h3>
        <p>{l('Binary and weight files show metadata only and are not loaded into the text viewer.', '二进制或权重文件只显示元数据，不读入文本视图。')}</p>
        <dl><div><dt>{l('Size', '大小')}</dt><dd>{formatBytes(file.size)}</dd></div><div><dt>SHA-256</dt><dd><code>{file.sha256}</code></dd></div><div><dt>{l('Path', '路径')}</dt><dd><code>{file.path}</code></dd></div></dl>
      </div>
    </div>
  }
  const lines = (file.text ?? '').split('\n')
  return <div className="file-viewer">
    <div className="file-viewer-head"><span>{file.language ?? 'text'} · {formatBytes(file.size)}</span>{file.truncated && <em>{l('Showing the first 2 MiB only', '仅显示前 2 MiB')}</em>}</div>
    <pre className="code-view" tabIndex={0}>{lines.map((line, index) => <span className="code-line" key={index}><i>{index + 1}</i><code>{line || ' '}</code></span>)}</pre>
  </div>
}

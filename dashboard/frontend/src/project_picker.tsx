import { useEffect, useLayoutEffect, useRef, useState } from 'preact/hooks'
import { AlertCircle, Check, FolderOpen, LoaderCircle, Plus, X } from 'lucide-preact'
import { api, ApiRequestError, PreflightResult, Project } from './api'
import { DirectoryDialog } from './directory_dialog'
import { useI18n } from './i18n'

type ProjectPickerProps = {
  projects: Project[]
  onClose: () => void
  onCreated: (project: Project) => void
  onNotice: (message: string) => void
}

type Mode = 'new' | 'open'

export function ProjectPicker({ projects, onClose, onCreated, onNotice }: ProjectPickerProps) {
  const { l } = useI18n()
  const [mode, setMode] = useState<Mode>('new')
  const [name, setName] = useState('')
  const [projectRoot, setProjectRoot] = useState('')
  const [outputRoot, setOutputRoot] = useState('')
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [browsing, setBrowsing] = useState<'project' | 'output' | null>(null)
  const [preview, setPreview] = useState<{ files: string[]; directories: string[] } | null>(null)
  const projectInput = useRef<HTMLInputElement>(null)
  const outputInput = useRef<HTMLInputElement>(null)
  const closeRef = useRef<HTMLButtonElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose

  useLayoutEffect(() => {
    const trigger = document.activeElement
    closeRef.current?.focus()
    const dismiss = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        onCloseRef.current()
      }
    }
    window.addEventListener('keydown', dismiss)
    return () => {
      window.removeEventListener('keydown', dismiss)
      if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus()
    }
  }, [])

  const applyPreflight = (result: PreflightResult | null) => {
    if (!result) {
      setFieldErrors({})
      return
    }
    const errors: Record<string, string> = {}
    for (const conflict of result.conflicts ?? []) {
      if (!errors[conflict.field]) errors[conflict.field] = conflict.message
    }
    setFieldErrors(errors)
    requestAnimationFrame(() => {
      if (errors.project_root) projectInput.current?.focus()
      else if (errors.output_root) outputInput.current?.focus()
    })
  }

  const submitNew = async (event: Event) => {
    event.preventDefault()
    setError('')
    setBusy(true)
    try {
      const project = await api.createProject({ name: name.trim(), project_root: projectRoot.trim(), output_root: outputRoot.trim() })
      onNotice(l(`Project ${project.name} created`, `项目 ${project.name} 已创建`))
      onCreated(project)
    } catch (reason) {
      if (reason instanceof ApiRequestError) {
        applyPreflight(reason.preflight ?? null)
        setError(reason.message)
      } else {
        setError(reason instanceof Error ? reason.message : l('Failed to create project', '创建项目失败'))
      }
    } finally {
      setBusy(false)
    }
  }

  const checkExisting = async () => {
    setError('')
    setBusy(true)
    setPreview(null)
    try {
      const response = await api.openProject({ project_root: projectRoot.trim(), output_root: outputRoot.trim() })
      if (response.project) {
        onNotice(l(`Opened project ${response.project.name}`, `已打开项目 ${response.project.name}`))
        onCreated(response.project)
        return
      }
      if (response.initialization) {
        setPreview(response.initialization)
      }
    } catch (reason) {
      if (reason instanceof ApiRequestError) {
        setFieldErrors(reason.field ? { [reason.field]: reason.message } : {})
        setError(reason.message)
        requestAnimationFrame(() => {
          if (reason.field === 'output_root') outputInput.current?.focus()
          else projectInput.current?.focus()
        })
      } else {
        setError(reason instanceof Error ? reason.message : l('Failed to open project', '打开项目失败'))
      }
    } finally {
      setBusy(false)
    }
  }

  const confirmInitialize = async () => {
    setBusy(true)
    setError('')
    try {
      const response = await api.openProject({ project_root: projectRoot.trim(), output_root: outputRoot.trim(), initialize: true })
      if (response.project) {
        onNotice(l(`Project ${response.project.name} initialized`, `项目 ${response.project.name} 已初始化`))
        onCreated(response.project)
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Failed to initialize project', '初始化项目失败'))
    } finally {
      setBusy(false)
    }
  }

  return <div className="modal-backdrop project-picker-backdrop" onClick={(event) => { if (event.target === event.currentTarget) onClose() }}>
    <section className="project-picker" role="dialog" aria-modal="true" aria-labelledby="project-picker-title">
      <header className="dialog-head">
        <div><div className="eyebrow">{l('PROJECT WORKBENCH', '项目工作台')}</div><h2 id="project-picker-title">{l('Projects and directories', '项目与目录')}</h2></div>
        <button ref={closeRef} className="icon-button" onClick={onClose} aria-label={l('Close project dialog', '关闭项目对话框')}><X size={17} /></button>
      </header>
      <div className="picker-tabs" role="tablist">
        <button role="tab" aria-selected={mode === 'new'} className={mode === 'new' ? 'active' : ''} onClick={() => { setMode('new'); setPreview(null); setError('') }}><Plus size={14} /> {l('New project', '新建项目')}</button>
        <button role="tab" aria-selected={mode === 'open'} className={mode === 'open' ? 'active' : ''} onClick={() => { setMode('open'); setPreview(null); setError('') }}><FolderOpen size={14} /> {l('Open existing project', '打开已有项目')}</button>
      </div>

      {mode === 'new' ? <form onSubmit={(event) => void submitNew(event)}>
        <label className="field"><span>{l('Project name', '项目名称')}</span><input value={name} onInput={(event) => setName((event.target as HTMLInputElement).value)} placeholder={l('e.g. Cells classification', '例如 Cells 分类实验')} autoFocus /></label>
        <PathField
          label={l('Project directory', '项目目录')}
          hint={l('Stores Python scripts, model definitions, workflows, experiment configs and notes', '保存 Python 脚本、模型定义、工作流、实验配置和笔记')}
          value={projectRoot}
          inputRef={projectInput}
          error={fieldErrors.project_root}
          onInput={setProjectRoot}
          onBrowse={() => setBrowsing('project')}
        />
        <PathField
          label={l('Output directory', '产物目录')}
          hint={l('Stores weights, checkpoints, training logs and run snapshots; must be separate from the project directory', '保存模型权重、checkpoint、训练日志和运行快照；必须与项目目录分离')}
          value={outputRoot}
          inputRef={outputInput}
          error={fieldErrors.output_root}
          onInput={setOutputRoot}
          onBrowse={() => setBrowsing('output')}
        />
        <p className="picker-note">{l('The project directory only stores a portable descriptor', '项目目录只保存可移植描述')} <code>xdl.project.yaml</code>{l(', without machine-specific absolute paths.', '，不记录本机绝对路径。')}</p>
        {error && !Object.keys(fieldErrors).length && <div className="form-error" role="alert"><AlertCircle size={14} /> {error}</div>}
        <footer className="dialog-foot">
          <div className="picker-recent">
            {projects.filter((project) => !project.default).slice(0, 3).map((project) => <button type="button" key={project.id} className="recent-project" title={project.project_root} onClick={() => onCreated(project)}>
              <strong>{project.name}</strong><small>{project.project_root}</small>
            </button>)}
          </div>
          <div>
            <button type="button" className="button subtle" onClick={onClose}>{l('Cancel', '取消')}</button>
            <button type="submit" className="button primary" disabled={busy || !projectRoot.trim() || !outputRoot.trim()}>
              {busy ? <LoaderCircle size={14} className="spin" /> : <Plus size={14} />} {l('Create project', '创建项目')}
            </button>
          </div>
        </footer>
      </form> : <div>
        <PathField
          label={l('Project directory', '项目目录')}
          hint={l('Choose an existing code directory; a project containing xdl.project.yaml opens directly', '选择已有代码目录；已含 xdl.project.yaml 的项目会直接定位')}
          value={projectRoot}
          inputRef={projectInput}
          error={fieldErrors.project_root}
          onInput={(value) => { setProjectRoot(value); setPreview(null) }}
          onBrowse={() => setBrowsing('project')}
        />
        <PathField
          label={l('Output directory', '产物目录')}
          hint={l('Specify when opening a project the first time; later runs reuse the project output root', '首次打开项目时指定；之后运行沿用项目绑定的产物根')}
          value={outputRoot}
          inputRef={outputInput}
          error={fieldErrors.output_root}
          onInput={setOutputRoot}
          onBrowse={() => setBrowsing('output')}
        />
        {preview ? <div className="initialization-preview">
          <div className="initialization-head"><Check size={15} /><strong>{l('Directory will be initialized', '将初始化目录')}</strong></div>
          <p>{l('Confirmation writes the descriptor and directories below without overwriting existing files.', '确认后写入以下描述与目录，不覆盖已有同名文件。')}</p>
          <div className="preview-columns">
            <div><span>{l('Files', '文件')}</span>{preview.files.map((file) => <code key={file}>{file}</code>)}</div>
            <div><span>{l('Directories', '目录')}</span>{preview.directories.map((dir) => <code key={dir}>{dir}/</code>)}</div>
          </div>
        </div> : null}
        {error && !Object.keys(fieldErrors).length && <div className="form-error" role="alert"><AlertCircle size={14} /> {error}</div>}
        <footer className="dialog-foot">
          <div className="picker-recent">
            {projects.slice(0, 3).map((project) => <button type="button" key={project.id} className="recent-project" title={project.project_root} onClick={() => onCreated(project)}>
              <strong>{project.name}{project.default ? l(' · default', ' · 默认') : ''}</strong><small>{project.project_root}</small>
            </button>)}
          </div>
          <div>
            <button type="button" className="button subtle" onClick={onClose}>{l('Cancel', '取消')}</button>
            {preview
              ? <button type="button" className="button primary" disabled={busy} onClick={() => void confirmInitialize()}><Check size={14} /> {l('Initialize and open', '初始化并打开')}</button>
              : <button type="button" className="button primary" disabled={busy || !projectRoot.trim()} onClick={() => void checkExisting()}>{busy ? <LoaderCircle size={14} className="spin" /> : <FolderOpen size={14} />} {l('Check and open', '检查并打开')}</button>}
          </div>
        </footer>
      </div>}

      {browsing && <DirectoryDialog
        title={browsing === 'project' ? l('Choose project directory', '选择项目目录') : l('Choose output directory', '选择产物目录')}
        value={browsing === 'project' ? projectRoot : outputRoot}
        onSelect={(path) => {
          if (browsing === 'project') setProjectRoot(path)
          else setOutputRoot(path)
          setPreview(null)
        }}
        onClose={() => setBrowsing(null)}
      />}
    </section>
  </div>
}

function PathField({ label, hint, value, error, inputRef, onInput, onBrowse }: {
  label: string
  hint: string
  value: string
  error?: string
  inputRef: { current: HTMLInputElement | null }
  onInput: (value: string) => void
  onBrowse: () => void
}) {
  const { l } = useI18n()
  return <div className={`path-field ${error ? 'invalid' : ''}`}>
    <label className="field"><span>{label}</span>
      <div className="path-row">
        <input ref={inputRef} value={value} aria-invalid={Boolean(error)} onInput={(event) => onInput((event.target as HTMLInputElement).value)} placeholder="/mnt/d/Projects/..." />
        <button type="button" className="button subtle" onClick={onBrowse}><FolderOpen size={14} /> {l('Browse', '浏览')}</button>
      </div>
    </label>
    <small>{hint}</small>
    {error && <div className="field-error" role="alert">{error}</div>}
  </div>
}

import { useEffect, useState } from 'preact/hooks'
import { FileCode2, Play, RefreshCw } from 'lucide-preact'
import { api, type Experiment, type Project, type Run, type ScriptField, type ScriptInspection, type SystemSnapshot } from './api'
import { filterProjectEntries } from './project_tree'
import { statusLabel, useI18n } from './i18n'
import './script_inspector.css'

type Props = { project: Project; experiment: Experiment | null; initialPath: string; runs: Run[]; gpus: NonNullable<SystemSnapshot['gpus']>; onRun: (id: string) => void }

// 后端的分析组名是中文协议键; 这里只保留键不变, 展示层按当前语言翻译.
const sections: Record<string, string[]> = {
  '训练流程': ['训练入口', '模型准备', '优化器'],
  '模型结构': ['模型结构', '前向传播'],
  '训练逻辑': ['训练步骤', '损失函数', '验证步骤'],
}

const SECTION_EN: Record<string, string> = {
  '训练流程': 'Training flow',
  '模型结构': 'Model structure',
  '训练逻辑': 'Training logic',
  '训练入口': 'Entry points',
  '模型准备': 'Model preparation',
  '优化器': 'Optimizer',
  '前向传播': 'Forward pass',
  '训练步骤': 'Training steps',
  '损失函数': 'Loss functions',
  '验证步骤': 'Validation steps',
  '源代码': 'Source code',
  '运行记录': 'Run history',
}

const STAGE_EN: Record<string, string> = {
  forward: 'Forward pass',
  training_step: 'Training computation',
  manual_backward: 'Backpropagation',
  clip_gradients: 'Clip gradients',
  step: 'Update parameters',
  zero_grad: 'Clear gradients',
  manual_optimization_step: 'Optimization step',
  Trainer: 'Create trainer',
  DataLoader: 'Load data',
  fit: 'Start training',
}

const STAGE_ZH: Record<string, string> = {
  forward: '前向计算',
  training_step: '训练计算',
  manual_backward: '反向传播',
  clip_gradients: '裁剪梯度',
  step: '更新参数',
  zero_grad: '清空梯度',
  manual_optimization_step: '优化步骤',
  Trainer: '创建训练器',
  DataLoader: '加载数据',
  fit: '开始训练',
}

const ROW_LABEL_EN: Record<string, string> = {
  '条件判断': 'If condition',
  '抛出异常': 'Raise exception',
  '循环': 'Loop',
  '返回结果': 'Return value',
  '上下文': 'Context manager',
}

export function ScriptInspector(props: Props) {
  const { l } = useI18n()
  const [path, setPath] = useState(props.initialPath)
  const [files, setFiles] = useState<string[]>([])
  const [error, setError] = useState('')
  const [version, setVersion] = useState(0)
  const [query, setQuery] = useState('')
  const message = (reason: unknown) => reason instanceof Error ? reason.message : l('Failed to load script', '加载脚本失败')
  useEffect(() => {
    const controller = new AbortController()
    setError('')
    api.scriptFiles(props.project.id, controller.signal).then(({ entries }) => {
      const all = filterProjectEntries(entries).filter((entry) => entry.kind === 'file' && entry.path.endsWith('.py')).map((entry) => entry.path)
      const rank = (file: string) => /^train\/core\/.*\/train_.*\.py$/i.test(file) ? 0 : /(^|\/)train(_.*)?\.py$/i.test(file) && !file.startsWith('build/') ? 1 : 2
      all.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b))
      setFiles(all)
      setPath((current) => current || all.find((file) => rank(file) < 2) || '')
    }).catch((reason) => { if (!controller.signal.aborted) setError(message(reason)) })
    return () => controller.abort()
  }, [props.project.id, version])
  return <section className="inspector">
    <div className="si-picker">
      <FileCode2 size={18} />
      <select aria-label={l('Training entry', '训练入口')} value={path} onChange={(event) => setPath(event.currentTarget.value)}>
        <option value="">{l('Select a Python file', '选择 Python 文件')}</option>
        {path && !files.includes(path) && <option value={path}>{path}</option>}
        {files.map((file) => <option key={file} value={file}>{file}</option>)}
      </select>
      <button className="icon-button" title={l('Re-analyze', '重新解析')} onClick={() => setVersion((value) => value + 1)}><RefreshCw size={15} /></button>
      <form onSubmit={(event) => { event.preventDefault(); if (query.trim()) { setPath(query.trim()); setQuery('') } }}>
        <input aria-label={l('Project relative path', '项目相对路径')} value={query} placeholder={l('Path in project, Enter to open', '输入项目内路径，回车打开')} onInput={(event) => setQuery(event.currentTarget.value)} />
      </form>
    </div>
    {error && <p role="alert">{error}</p>}
    {path ? <Entry key={`${path}:${version}`} {...props} path={path} /> : <p>{l('Choose a training entry from the project, or enter a relative path. Files are analyzed only, never executed.', '从项目中选择训练入口，或输入相对路径。打开文件只分析源码。')}</p>}
  </section>
}

function Entry({ project, experiment, path, runs, gpus, onRun }: Props & { path: string }) {
  const { l, language } = useI18n()
  const [data, setData] = useState<ScriptInspection>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [tab, setTab] = useState('训练流程')
  const [line, setLine] = useState(0)
  const [accelerator, setAccelerator] = useState<'cpu' | 'cuda' | 'xpu' | 'auto'>('cpu')
  const [device, setDevice] = useState('')
  const [edits, setEdits] = useState<Record<string, string>>({})
  const [confirming, setConfirming] = useState(false)
  const message = (reason: unknown) => reason instanceof Error ? reason.message : l('Failed to load script', '加载脚本失败')
  const tabLabel = (key: string) => language === 'en' ? (SECTION_EN[key] ?? key) : key
  const rowLabel = (label: string) => language === 'en' ? (ROW_LABEL_EN[label] ?? label) : label
  useEffect(() => {
    const controller = new AbortController()
    api.inspectScript(project.id, path, controller.signal).then((result) => {
      setData(result)
      if (!result.analysis.groups['训练入口']) setTab('源代码')
    }).catch((reason) => { if (!controller.signal.aborted) setError(message(reason)) })
    return () => controller.abort()
  }, [project.id, path])
  useEffect(() => { if (tab === '源代码' && line) document.getElementById(`si-${line}`)?.scrollIntoView({ block: 'center' }) }, [line, tab])
  if (!data) return error
    ? <p role="alert">{error.includes('404') ? l('This service is missing the script API. Use a newer Dashboard backend.', '当前服务缺少脚本接口，请使用新版 Dashboard 后端。') : error}</p>
    : <p role="status">{l(`Analyzing ${path}…`, `正在解析 ${path}…`)}</p>
  const a = data.analysis
  const overview = (a.groups[tab === '训练逻辑' ? '训练步骤' : '训练入口'] ?? []).flatMap((row) => {
    const op = row.label.split('.').pop() ?? ''
    const title = STAGE_EN[op] ? l(STAGE_EN[op], STAGE_ZH[op]) : /loss/i.test(op) ? l('Compute loss', '计算损失') : row.inputs?.includes('batch') ? l('Read batch', '读取批次') : ''
    const inputs = row.inputs?.filter((name) => name !== op).join(', ')
    return title ? [{ title, line: row.line, detail: [inputs, row.output].filter(Boolean).join(' → ') || row.label }] : []
  })
  const history = runs.filter((run) => run.config?.script_path === path)
  const show = (lineNumber: number) => { setLine(lineNumber); setTab('源代码') }
  const fields = [...a.fields, ...(a.yaml_fields ?? [])]
  const changed = fields.filter((field) => field.id in edits && edits[field.id] !== String(field.value))
  const invalid = changed.find((field) => ['int', 'float'].includes(field.kind) && (!edits[field.id].trim() || !Number.isFinite(Number(edits[field.id])) || (field.kind === 'int' && !Number.isSafeInteger(Number(edits[field.id])))))
  const value = (field: ScriptField) => edits[field.id] ?? String(field.value)
  const overrides = (yaml: boolean) => Object.fromEntries(changed.filter((field) => (field.line === undefined) === yaml).map((field) => [field.id, field.kind === 'bool' ? value(field) === 'true' : field.kind === 'str' ? value(field) : Number(value(field))]))
  const trainerDevice = fields.find((field) => field.name === 'Trainer.device')
  const mismatch = trainerDevice && value(trainerDevice) !== accelerator
  const reason = !a.runnable ? l('A recognizable Trainer.fit call is required.', '需要一个可识别的 Trainer.fit 调用。')
    : !data.trusted ? l('Read-only · this entry is outside the service script_roots.', '只读 · 此入口不在服务端 script_roots 可信目录中。')
      : invalid ? l(`Check the numeric value of ${invalid.name}.`, `请检查 ${invalid.name} 的数值。`)
        : mismatch ? l('Trainer.device must match the selected runtime device.', '请让 Trainer.device 与运行设备一致。') : ''
  const run = async () => {
    if (reason || busy) return
    setBusy(true); setError('')
    try {
      const result = await api.runScript(project.id, experiment?.id, { path, sha256: data.sha256, yaml_sha256: data.yaml_sha256, overrides: overrides(false), yaml_overrides: overrides(true), accelerator, devices: device ? [Number(device)] : [] })
      onRun(result.id)
    } catch (reason) { setError(message(reason)); setConfirming(false) } finally { setBusy(false) }
  }
  const field = (item: ScriptField) => {
    const update = (next: string) => { setEdits((previous) => ({ ...previous, [item.id]: next })); setConfirming(false) }
    const options = item.kind === 'bool' ? ['true', 'false'] : item.options
    return <div className="si-field" key={item.id}>
      <div><strong>{item.name}</strong><small>{item.line ? <button onClick={() => show(item.line!)}>L{item.line}</button> : 'YAML'}{!item.editable ? l(' · no valid reference', ' · 未见有效引用') : item.uses.length > 0 && item.uses[0] !== item.line ? <button onClick={() => show(item.uses[0])}> → L{item.uses[0]}</button> : ''}</small></div>
      {options.length ? <select aria-label={item.name} value={value(item)} disabled={busy || !item.editable} onChange={(event) => update(event.currentTarget.value)}>{options.map((option) => <option key={option} value={option}>{option}</option>)}</select> : <input disabled={busy || !item.editable} aria-label={item.name} type="number" step={item.kind === 'int' ? 1 : 'any'} value={value(item)} onInput={(event) => update(event.currentTarget.value)} />}
    </div>
  }
  return <>
    <header className="si-heading"><div><div className="eyebrow">{l(`STATIC ANALYSIS · ${data.sha256.slice(0, 8)}`, `静态分析 · ${data.sha256.slice(0, 8)}`)}</div><h2>{a.models.join(' / ') || path.split('/').pop()}</h2></div>
      <div className="si-actions"><select aria-label={l('Accelerator', '加速器')} disabled={busy} value={accelerator} onChange={(event) => { setAccelerator(event.currentTarget.value as 'cpu' | 'cuda' | 'xpu' | 'auto'); setDevice(''); setConfirming(false) }}><option value="cpu">CPU</option><option value="cuda">NVIDIA CUDA</option><option value="xpu">Intel XPU</option><option value="auto">{l('Automatic', '自动选择')}</option></select><select aria-label={l('Runtime device', '运行设备')} disabled={busy || accelerator === 'cpu' || accelerator === 'auto'} value={device} onChange={(event) => { setDevice(event.currentTarget.value); setConfirming(false) }}><option value="">{l('Choose device', '选择设备')}</option>{gpus.filter((gpu) => (gpu.accelerator ?? 'cuda') === accelerator).map((gpu) => <option key={`${gpu.accelerator ?? 'cuda'}:${gpu.index}`} value={gpu.index}>{gpu.name ?? `${accelerator.toUpperCase()} ${gpu.index}`}</option>)}</select>
        <button className="button primary" disabled={!!reason || busy} onClick={() => setConfirming(true)}><Play size={14} /> {l('Start training', '启动训练')}</button></div>
    </header>
    {reason && <p>{reason}</p>}
    {error && <p role="alert">{error}</p>}
    {confirming && <div className="si-confirm"><strong>{experiment?.name ?? project.name} / {path}</strong><p>{l('This runs the full Python script in the project directory, including its file operations and imports. Only run code you trust. Parameter overrides apply to this run only.', '将在项目目录执行完整 Python 脚本，包含其文件操作和导入。仅运行你信任的代码。参数仅用于本次运行。')}</p>{changed.map((item) => <code key={item.id}>{item.name} {String(item.value)} → {value(item)} </code>)}<div className="si-actions"><button className="button subtle" disabled={busy} onClick={() => setConfirming(false)}>{l('Cancel', '取消')}</button><button className="button primary" disabled={busy || !!reason} onClick={() => void run()}>{busy ? l('Submitting…', '提交中…') : l('Confirm and run', '确认执行')}</button></div></div>}
    <div className="si-grid"><section className="si-body">
      <nav>{[...Object.keys(sections), '源代码', '运行记录'].map((key) => <button key={key} aria-pressed={tab === key} onClick={() => setTab(key)}>{tabLabel(key)}{key === '运行记录' ? ` (${history.length})` : ''}</button>)}</nav>
      {tab === '源代码' ? <pre className="si-source">{data.source.split('\n').map((source, index) => <span id={`si-${index + 1}`} className={index + 1 === line ? 'current' : ''}><b>{index + 1}</b>{source}{'\n'}</span>)}</pre>
        : tab === '运行记录' ? <div>{history.length === 0 && <p>{l('No recorded runs for this script in the current project.', '当前项目暂无该脚本的运行记录。')}</p>}{history.map((item) => <button className="si-row" key={item.id} onClick={() => onRun(item.id)}><strong>{statusLabel(item.status, language)}</strong><code>{new Date(item.submitted_at).toLocaleString(language === 'zh' ? 'zh-CN' : 'en-US')} · {l(`${item.last_step} steps`, `${item.last_step} 步`)} · {item.config?.script_sha256?.slice(0, 8)}</code></button>)}</div>
          : <>
            <p>{l('Shown in source order. Branches and loops depend on runtime conditions. Click a step to jump to its source line.', '按源码顺序展示。分支和循环取决于运行时条件。点击步骤定位源码。')}</p>
            {tab !== '模型结构' && overview.length > 0 && <div className="si-flow">{overview.map((item) => <button key={`${item.line}:${item.title}`} title={`L${item.line}`} onClick={() => show(item.line)}><strong>{item.title}</strong><code>{item.detail}</code></button>)}</div>}
            {tab === '训练逻辑' && a.metrics.length > 0 && <div className="si-metrics">{a.metrics.map((metric) => <code key={metric}>{metric}</code>)}</div>}
            {!sections[tab].some((group) => a.groups[group]) && <p>{l('No matching methods recognized; inspect the source code directly.', '未识别到对应方法，可直接查看源代码。')}</p>}
            {sections[tab].map((group) => a.groups[group] && <details key={group} open><summary>{tabLabel(group)} <small>{a.groups[group].length}</small></summary>
              {a.groups[group].map((row, index) => <div key={`${row.line}:${index}`}>
                {a.groups[group][index - 1]?.owner !== row.owner && <div className="si-owner">{row.owner}</div>}
                <button className="si-row" style={{ paddingLeft: `${14 + Math.min(row.depth, 5) * 14}px` }} onClick={() => show(row.line)}><small>L{row.line}</small><strong>{rowLabel(row.label)}</strong><code>{row.code}</code></button>
              </div>)}
            </details>)}
          </>}
    </section><aside><header><strong>{l('Run parameters', '运行参数')}</strong><button disabled={busy || !changed.length} onClick={() => { setEdits({}); setConfirming(false) }}>{l(`Reset (${changed.length})`, `重置 (${changed.length})`)}</button></header>
      {a.configs.length > 0 && <p>{a.configs.join(', ')} · {data.yaml_sha256 ? l('configuration copy', '配置副本') : l('loaded at runtime', '运行时加载')}</p>}
      {!fields.length && <p>{l('No recognizable simple parameters.', '没有可识别的简单参数。')}</p>}
      {a.yaml_fields?.map(field)}{a.fields.map(field)}
    </aside></div>
  </>
}

import { useEffect, useMemo, useState } from 'preact/hooks'
import { AlertCircle, Check, CircleDot, Code2, Download, FileCode2, FileJson2, LoaderCircle, Play, RefreshCw, ShieldAlert, Workflow } from 'lucide-preact'
import { api, Experiment, ExportResponse, ImportResponse, Project, ProjectFileEntry, ScriptAnalysis, YAMLResponse } from './api'
import { useI18n } from './i18n'

type ConversionView = 'yaml' | 'python' | 'json' | 'review'

type ConversionViewsProps = {
  project: Project
  experiment: Experiment
  files: ProjectFileEntry[]
  onExperimentSaved: (experiment: Experiment) => void
  onNotice: (message: string) => void
}

export function ConversionViews({ project, experiment, files, onExperimentSaved, onNotice }: ConversionViewsProps) {
  const { l } = useI18n()
  const [view, setView] = useState<ConversionView>('yaml')
  const [yaml, setYaml] = useState<YAMLResponse | null>(null)
  const [yamlLoading, setYamlLoading] = useState(false)
  const [yamlText, setYamlText] = useState('')
  const [yamlImport, setYamlImport] = useState<ImportResponse | null>(null)
  const [yamlBusy, setYamlBusy] = useState(false)
  const [exportMode, setExportMode] = useState<'standard' | 'expanded'>('standard')
  const [exported, setExported] = useState<ExportResponse | null>(null)
  const [exportLoading, setExportLoading] = useState(false)
  const [writing, setWriting] = useState(false)
  const [analysis, setAnalysis] = useState<ScriptAnalysis | null>(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [script, setScript] = useState('')
  const [error, setError] = useState('')
  const [edits, setEdits] = useState<Record<string, string>>({})
  const [diffPreview, setDiffPreview] = useState<Array<{ node_id: string; field: string; before: unknown; after: unknown }>>([])
  const [diffBusy, setDiffBusy] = useState(false)

  const scripts = useMemo(() => files.filter((entry) => entry.kind === 'file' && entry.path.endsWith('.py')).slice(0, 200), [files])

  const editableParams = useMemo(() => {
    const component = analysis?.components.find((item) => item.kind === 'optimizer' && Object.keys(item.params).length > 0)
    if (!component) return null
    const type = component.kind === 'optimizer' ? 'optim.construct' : ''
    const node = Array.isArray(experiment.workflow?.nodes)
      ? experiment.workflow.nodes.find((item: any) => item.type === type && (item.implementation?.target === component.target || item.target === component.target))
      : undefined
    return node ? { component, node } : null
  }, [analysis, experiment.workflow])

  const buildChanges = () => {
    if (!editableParams) return []
    return Object.entries(editableParams.component.params).flatMap(([name, original]) => {
      const key = `${editableParams.component.id}:${name}`
      const raw = edits[key] ?? String(original)
      const after = typeof original === 'number' ? Number(raw) : raw
      return String(after) === String(original) ? [] : [{ node_id: String(editableParams.node.id), field: name, before: original, after }]
    })
  }

  const applyDiff = async () => {
    const changes = buildChanges()
    if (!changes.length || !analysis) return
    setDiffBusy(true)
    setError('')
    try {
      const response = await api.applyChanges(experiment.id, project.id, {
        expected_revision: experiment.revision,
        source_path: script,
        source_sha256: analysis.sha256,
        changes,
      })
      if (response.experiment) onExperimentSaved(response.experiment)
      setDiffPreview([])
      setEdits({})
      onNotice(l(`Applied ${changes.length} field changes; source script was not modified`, `已应用 ${changes.length} 处字段差异；源脚本未修改`))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Failed to apply field changes', '应用字段差异失败'))
    } finally {
      setDiffBusy(false)
    }
  }

  useEffect(() => {
    if (view !== 'yaml' || !experiment.workflow_id) return
    let cancelled = false
    setYamlLoading(true)
    setError('')
    api.experimentYAML(experiment.id, project.id).then((response) => {
      if (!cancelled) { setYaml(response); setYamlText(response.yaml ?? '') }
    }).catch((reason) => {
      if (!cancelled) setError(reason instanceof Error ? reason.message : l('Failed to generate YAML', 'YAML 生成失败'))
    }).finally(() => {
      if (!cancelled) setYamlLoading(false)
    })
    return () => { cancelled = true }
  }, [view, experiment.workflow_id, experiment.id, project.id])

  useEffect(() => {
    if (view !== 'python' || !experiment.workflow_id) return
    let cancelled = false
    setExportLoading(true)
    setError('')
    api.exportExperiment(experiment.id, project.id, exportMode, true).then((response) => {
      if (!cancelled) setExported(response)
    }).catch((reason) => {
      if (!cancelled) setError(reason instanceof Error ? reason.message : l('Failed to preview Python', 'Python 预览失败'))
    }).finally(() => {
      if (!cancelled) setExportLoading(false)
    })
    return () => { cancelled = true }
  }, [view, exportMode, experiment.workflow_id, experiment.id, project.id])

  const importYAML = async (apply: boolean) => {
    setYamlBusy(true)
    setError('')
    try {
      const response = await api.importWorkflow(project.id, experiment.id, {
        source_format: 'yaml', yaml: yamlText, apply, expected_revision: experiment.revision,
      })
      setYamlImport(response)
      if (apply && response.applied && response.experiment) {
        onExperimentSaved(response.experiment)
        onNotice(l('YAML applied to the experiment graph', 'YAML 已应用到实验图'))
      } else if (!response.ok) {
        setError(response.issues?.[0]?.message ?? l('YAML could not be converted to an equivalent graph', 'YAML 无法转换为等价图'))
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Failed to apply YAML', 'YAML 应用失败'))
    } finally {
      setYamlBusy(false)
    }
  }

  const writeExport = async () => {
    setWriting(true)
    setError('')
    try {
      const response = await api.exportExperiment(experiment.id, project.id, exportMode, false)
      setExported(response)
      onNotice(l(`Exported to ${response.package_dir}`, `已导出到 ${response.package_dir}`))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Export failed', '导出失败'))
    } finally {
      setWriting(false)
    }
  }

  const analyze = async () => {
    if (!script) return
    setAnalyzing(true)
    setError('')
    try {
      setAnalysis(await api.analyzeScript(project.id, { path: script }))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Script analysis failed', '脚本分析失败'))
    } finally {
      setAnalyzing(false)
    }
  }

  if (!experiment.workflow_id) {
    return <div className="conversion-empty">
      <GitBranchIcon />
      <h3>{l('This experiment has no saved workflow yet', '实验还没有保存工作流')}</h3>
      <p>{l('Open the workflow view and save it before viewing YAML, Python and conversion checks.', '打开工作流视图，保存后再查看 YAML、Python 和转换检查。')}</p>
    </div>
  }

  return <div className="conversion-views">
    <div className="conversion-tabs" role="tablist">
      <button type="button" role="tab" aria-selected={view === 'yaml'} className={view === 'yaml' ? 'active' : ''} onClick={() => setView('yaml')}><Code2 size={13} /> YAML</button>
      <button type="button" role="tab" aria-selected={view === 'python'} className={view === 'python' ? 'active' : ''} onClick={() => setView('python')}><FileCode2 size={13} /> Python</button>
      <button type="button" role="tab" aria-selected={view === 'json'} className={view === 'json' ? 'active' : ''} onClick={() => setView('json')}><FileJson2 size={13} /> JSON</button>
      <button type="button" role="tab" aria-selected={view === 'review'} className={view === 'review' ? 'active' : ''} onClick={() => setView('review')}><ShieldAlert size={13} /> {l('Conversion check', '转换检查')}</button>
    </div>
    {error && <div className="form-error"><AlertCircle size={14} /> {error}</div>}

    {view === 'yaml' && <div className="conversion-body">
      {yamlLoading && <div className="conversion-loading"><LoaderCircle size={16} className="spin" /> {l('Compiling YAML…', '正在编译 YAML…')}</div>}
      {yaml && !yaml.available && <div className="conversion-unavailable">
        <ShieldAlert size={20} />
        <h3>{l('Standard YAML cannot express this graph', '标准 YAML 无法表达这张图')}</h3>
        <p>{yaml.issues?.[0]?.message ?? l('Training steps or metric branches must remain in JSON.', '训练步或指标分支需要保留在 JSON 中。')}</p>
        <p>{l('You can keep using', '可以继续使用')} <b>JSON</b> {l('or', '或')} <b>Python</b> {l('export; no YAML that drops training steps will be generated.', '导出；不会生成丢失训练步的 YAML。')}</p>
      </div>}
      {yaml?.available && <>
        <div className="conversion-toolbar">
          <span>{l('config.yaml · edit and apply back to the graph', 'config.yaml · 修改后应用回图')}</span>
          <div className="conversion-modes">
            <button type="button" disabled={yamlBusy} onClick={() => void importYAML(false)}>{l('Preview diff', '预览差异')}</button>
            <button type="button" disabled={yamlBusy} onClick={() => void importYAML(true)}>{l('Apply YAML', '应用 YAML')}</button>
          </div>
        </div>
        <textarea className="conversion-yaml" value={yamlText} spellcheck={false} onInput={(event) => { setYamlText((event.target as HTMLTextAreaElement).value); setYamlImport(null) }} />
        {yamlImport && <div className="yaml-diff">
          <div className="yaml-diff-head">{yamlImport.ok ? l(`Convertible · ${yamlImport.differences?.length ?? 0} differences`, `可转换 · ${yamlImport.differences?.length ?? 0} 处差异`) : l('Equivalence could not be proven; apply blocked', '无法证明等价，已阻止应用')}</div>
          {yamlImport.issues?.map((issue, index) => <div className="form-error" key={index}>{issue.message}{issue.path ? ` (${issue.path})` : ''}</div>)}
          {(yamlImport.differences ?? []).map((difference, index) => <div className="diff-row" key={index}>
            <code>{difference.path}</code><span>YAML <b>{JSON.stringify(difference.yaml)}</b></span><span>{l('Graph', '图')} <b>{JSON.stringify(difference.graph)}</b></span>
          </div>)}
          {(yamlImport.unsupported ?? []).map((item, index) => <div className="diff-unsupported" key={index}>{item}</div>)}
        </div>}
      </>}
    </div>}

    {view === 'python' && <div className="conversion-body">
      <div className="conversion-toolbar">
        <div className="conversion-modes">
          <button type="button" className={exportMode === 'standard' ? 'active' : ''} onClick={() => setExportMode('standard')}>{l('Standard package', '标准包')}</button>
          <button type="button" className={exportMode === 'expanded' ? 'active' : ''} onClick={() => setExportMode('expanded')}>{l('Expanded', '展开式')}</button>
        </div>
        <button type="button" className="button primary" disabled={writing || !exported?.ok} onClick={() => void writeExport()}>
          {writing ? <LoaderCircle size={13} className="spin" /> : <Download size={13} />} {l('Export to project', '导出到项目')}
        </button>
      </div>
      {exportLoading && <div className="conversion-loading"><LoaderCircle size={16} className="spin" /> {l('Generating Python package…', '正在生成 Python 包…')}</div>}
      {exported && !exported.ok && <div className="conversion-unavailable">
        <ShieldAlert size={20} /><h3>{l('This graph cannot use this export mode', '该图不能使用这种导出')}</h3>
        <p>{exported.issues?.[0]?.message}</p>
      </div>}
      {exported?.ok && <>
        <div className="conversion-facts">
          <span><b>{exported.entrypoint}</b> {l('entrypoint', '入口')}</span>
          <span>{l(`${exported.files.length} files`, `${exported.files.length} 个文件`)}</span>
          <span>{exported.execution_profile}</span>
          <span title={exported.package_dir}>{exported.dry_run ? l('not written to disk', '未写入磁盘') : exported.package_dir}</span>
        </div>
        <pre className="conversion-code" tabIndex={0}>{exported.preview?.['train.py'] ?? l('(Run the export to view the full package under the project exports directory.)', '（运行导出后可在项目 exports 目录查看完整包）')}</pre>
        <div className="conversion-file-list">
          {exported.files.map((file) => <div key={file.path}><FileCode2 size={12} /><span>{file.path}</span><small>{file.sha256.slice(0, 10)}</small></div>)}
        </div>
      </>}
    </div>}

    {view === 'json' && <div className="conversion-body">
      <div className="conversion-toolbar"><span>{l('workflow.json · immutable snapshot', 'workflow.json · 不可变快照')}</span><span>{experiment.workflow_snapshot_hash?.slice(0, 16)}</span></div>
      <pre className="conversion-code" tabIndex={0}>{JSON.stringify(experiment.workflow, null, 2)}</pre>
    </div>}

    {view === 'review' && <div className="conversion-body review">
      <div className="review-picker">
        <label className="field"><span>{l('Choose a Python script in the project', '选择项目内 Python 脚本')}</span>
          <select value={script} onChange={(event) => { setScript((event.target as HTMLSelectElement).value); setAnalysis(null) }}>
            <option value="">{l('Select a script…', '选择脚本…')}</option>
            {scripts.map((entry) => <option key={entry.path} value={entry.path}>{entry.path}</option>)}
          </select>
        </label>
        <button type="button" className="button primary" disabled={!script || analyzing} onClick={() => void analyze()}>
          {analyzing ? <LoaderCircle size={13} className="spin" /> : <Play size={13} />} {l('Static analysis', '静态分析')}
        </button>
      </div>
      {!analysis && <div className="conversion-loading">{l('Choose a script, then analyze: calls ast.parse only and never executes the source.', '选择脚本后分析：只调用 ast.parse，不执行原脚本。')}</div>}
      {analysis && <div className="analysis-report">
        <div className={`analysis-summary ${analysis.can_run ? 'ok' : 'blocked'}`}>
          <span>{analysis.can_run ? <Check size={14} /> : <ShieldAlert size={14} />}{analysis.can_run ? l('A runnable graph can be generated', '可以生成可运行图') : l('Unresolved content blocks running', '存在未解析内容，运行被禁用')}</span>
          <span>{l(`${analysis.summary.recognized} recognized · ${analysis.summary.unresolved} unresolved · ${analysis.summary.lines} lines`, `${analysis.summary.recognized} 已识别 · ${analysis.summary.unresolved} 未解析 · ${analysis.summary.lines} 行`)}</span>
        </div>
        {analysis.issues.map((issue, index) => <div className="form-error" key={index}>{issue.message}{issue.line ? l(` (line ${issue.line})`, ` (第 ${issue.line} 行)`) : ''}</div>)}
        <div className="analysis-columns">
          <section>
            <h4>{l('Recognized components', '已识别组件')}</h4>
            {analysis.components.map((component) => <div className="analysis-component" key={`${component.id}-${component.line_start}`}>
              <div><b>{component.kind}</b><code>{component.target}</code><span>L{component.line_start}-{component.line_end}</span></div>
              {Object.keys(component.params).length > 0 && <small>{Object.entries(component.params).map(([key, value]) => `${key}=${JSON.stringify(value)}`).join(' · ')}</small>}
            </div>)}
            {!analysis.components.length && <p>{l('No components recognized.', '没有识别到组件。')}</p>}
            {editableParams && <div className="diff-editor">
              <h4>{l('Field changes for generated copy', '生成副本字段差异')}</h4>
              {Object.entries(editableParams.component.params).map(([name, original]) => {
                const key = `${editableParams.component.id}:${name}`
                return <label key={key}><span>{name}</span><input value={edits[key] ?? String(original)} onInput={(event) => { setEdits((current) => ({ ...current, [key]: (event.target as HTMLInputElement).value })); setDiffPreview([]) }} /><small>{l('Original', '原值')} {String(original)}</small></label>
              })}
              <div className="diff-actions">
                <button type="button" className="button subtle" onClick={() => setDiffPreview(buildChanges())}>{l('Preview diff', '预览差异')}</button>
                <button type="button" className="button primary" disabled={!diffPreview.length || diffBusy} onClick={() => void applyDiff()}>{diffBusy ? <LoaderCircle size={13} className="spin" /> : <Check size={13} />} {l('Apply changes', '应用差异')}</button>
                {(diffPreview.length > 0 || Object.keys(edits).length > 0) && <button type="button" className="button subtle" onClick={() => { setEdits({}); setDiffPreview([]) }}>{l('Cancel', '取消')}</button>}
              </div>
              {diffPreview.map((item) => <div className="diff-row" key={`${item.node_id}-${item.field}`}><code>{item.node_id}.{item.field}</code><span>{l('Before', '旧')} <b>{JSON.stringify(item.before)}</b></span><span>{l('After', '新')} <b>{JSON.stringify(item.after)}</b></span></div>)}
            </div>}
          </section>
          <section>
            <h4>{l('Unresolved code', '未解析代码')}</h4>
            {analysis.unresolved.map((item, index) => <div className={`analysis-unresolved ${item.blocking ? 'blocking' : ''}`} key={index}>
              <div><CircleDot size={12} /><b>{item.code}</b><span>L{item.line_start}-{item.line_end}</span></div>
              <p>{item.reason}</p>
              <pre>{item.source}</pre>
            </div>)}
            {!analysis.unresolved.length && <p>{l('All code resolved.', '全部代码已解析。')}</p>}
          </section>
        </div>
      </div>}
    </div>}
  </div>
}

function GitBranchIcon() {
  return <div className="conversion-empty-mark"><Workflow size={24} /></div>
}

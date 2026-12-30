import { useEffect, useState } from 'preact/hooks'
import { CircleAlert, RotateCcw } from 'lucide-preact'
import { api, formatBytes } from './api'
import type { Artifact, ReportContent } from './api'
import { useI18n } from './i18n'
import { JsonReport, MarkdownReport } from './report_render'

/** Reports are indexed from reports/*.md and reports/*.json; only those are readable. */
export function reportArtifacts(artifacts: Artifact[]): Artifact[] {
  return artifacts.filter((item) => item.kind === 'report' && item.url
    && (item.metadata?.format === 'markdown' || item.metadata?.format === 'json'))
}

export function reportFilename(path: string): string {
  return path.split('/').pop() ?? path
}

/** Reports discovered under reports/ are listed and rendered read-only on demand. */
export function ReportGallery({ runId, reports, projectId, revision, copyPath }: {
  runId: string
  reports: Artifact[]
  projectId?: string
  revision: number
  copyPath?: (path: string) => void
}) {
  const { l } = useI18n()
  const [activePath, setActivePath] = useState('')
  const [retry, setRetry] = useState(0)
  const [snapshot, setSnapshot] = useState<{ scope: string; data: ReportContent } | null>(null)
  const [error, setError] = useState<{ scope: string; message: string } | null>(null)
  const active = reports.find((item) => item.path === activePath)
  const version = typeof active?.metadata?.modified_at === 'string' ? active.metadata.modified_at : ''
  const scope = `${projectId ?? ''}/${runId}/${activePath}/${version}/${revision}/${retry}`

  useEffect(() => {
    if (!active?.url) return
    const controller = new AbortController()
    setError(null)
    api.report(runId, active.path, controller.signal, projectId)
      .then((data) => {
        if (!controller.signal.aborted) setSnapshot({ scope, data })
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) {
          setError({ scope, message: reason instanceof Error ? reason.message : l('Request failed', '请求失败') })
        }
      })
    return () => controller.abort()
  }, [scope])

  const current = snapshot?.scope === scope ? snapshot.data : null
  const currentError = error?.scope === scope ? error.message : ''
  const loading = Boolean(active) && !current && !currentError

  return <section className="report-gallery" aria-label={l('Run reports', '运行报告')}>
    <header><h4>{l('Reports', '报告')}</h4><span>{reports.length}</span></header>
    {!reports.length && <div className="artifact-feedback">{l('No reports found under reports/', 'reports/ 下暂无报告')}</div>}
    {reports.length > 0 && <ul className="report-list">{reports.map((item) => <li key={item.path}>
      <button className="button subtle artifact-button" type="button" aria-pressed={item.path === activePath}
        onClick={() => setActivePath(item.path === activePath ? '' : item.path)}>
        {reportFilename(item.path)}
      </button>
      <small>{item.metadata?.format === 'json' ? 'JSON' : 'Markdown'}{item.size_bytes != null ? ` · ${formatBytes(item.size_bytes)}` : ''}</small>
    </li>)}</ul>}
    {active && <div className="report-view">
      <div className="report-view-head">
        <strong title={active.path}>{reportFilename(active.path)}</strong>
        <div>
          {copyPath && <button className="button subtle artifact-button" type="button"
            onClick={() => copyPath(active.path)} aria-label={l(`Copy path for ${reportFilename(active.path)}`, `复制 ${reportFilename(active.path)} 的路径`)}>{l('Copy path', '复制路径')}</button>}
          <button className="button subtle artifact-button" type="button" onClick={() => setRetry((value) => value + 1)}><RotateCcw size={13} /> {l('Reload', '重新加载')}</button>
        </div>
      </div>
      {loading && <div className="artifact-feedback" role="status">{l('Loading report…', '正在加载报告…')}</div>}
      {currentError && <div className="report-error" role="alert"><CircleAlert size={14} /><span>{l('Unable to load report.', '报告加载失败。')} {currentError}</span></div>}
      {current && (current.format === 'markdown'
        ? <MarkdownReport source={current.content} />
        : <JsonReport source={current.content} />)}
    </div>}
  </section>
}

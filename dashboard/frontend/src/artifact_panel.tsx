import { useEffect, useRef, useState } from 'preact/hooks'
import { CircleAlert, Copy, RotateCcw } from 'lucide-preact'
import { api, formatBytes } from './api'
import type { ArtifactList, Run } from './api'
import { useI18n } from './i18n'
import { PreviewGallery } from './preview_gallery'
import { imageArtifacts } from './run_artifacts'
import { ReportGallery, reportArtifacts } from './run_reports'
import { ACTIVE_STATUSES } from './run_matrix'

export function ArtifactPanel({ run, revision, onResume, resuming, projectId }: {
  run: Run
  revision: number
  onResume: (path: string) => void
  resuming: boolean
  projectId?: string
}) {
  const { l } = useI18n()
  const [snapshot, setSnapshot] = useState<{ scope: string; list: ArtifactList } | null>(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [copyMessage, setCopyMessage] = useState('')
  const [deleting, setDeleting] = useState<string | null>(null)
  const [deleteNotice, setDeleteNotice] = useState<{ scope: string; message: string; error: boolean } | null>(null)
  const scope = `${projectId ?? ''}/${run.id}`
  const currentScope = useRef(scope)
  currentScope.current = scope
  const requested = useRef(0)
  const mutations = useRef(0)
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
      const mutation = mutations.current
      try {
        const result = await api.artifacts(run.id, controller.signal, projectId)
        if (!controller.signal.aborted && mutation === mutations.current) {
          setSnapshot({ scope, list: result })
          setError('')
        }
      } catch (error) {
        if (!controller.signal.aborted) setError(error instanceof Error ? error.message : l('Request failed', '请求失败'))
      } finally {
        inFlight = false
        if (requested.current > version) schedule()
      }
    }
    refresh.current = schedule
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [scope])
  useEffect(() => {
    requested.current += 1
    refresh.current()
  }, [scope, revision, retry])

  const copyPath = async (relativePath: string) => {
    const path = `${run.output_dir.replace(/\/$/, '')}/${relativePath}`
    try {
      await navigator.clipboard.writeText(path)
      setCopyMessage(l('Path copied', '路径已复制'))
    } catch {
      setCopyMessage(l(`Could not copy. Path: ${path}`, `复制失败。路径：${path}`))
    }
  }

  const deleteCheckpoint = async (path: string) => {
    if (deleting || resuming || !window.confirm(l(`Permanently delete this checkpoint?\n${path}`, `永久删除这个检查点？\n${path}`))) return
    setDeleting(scope)
    setDeleteNotice(null)
    try {
      const result = await api.deleteArtifact(run.id, path, projectId)
      if (scope !== currentScope.current) return
      mutations.current += 1
      setSnapshot((current) => {
        if (!current || current.scope !== scope) return current
        const removed = current.list.artifacts.find((item) => item.path === path && item.kind === 'checkpoint')
        if (!removed) return current
        return { scope, list: { ...current.list,
          artifacts: current.list.artifacts.filter((item) => item !== removed),
          total_size_bytes: current.list.total_size_bytes - (removed.size_bytes ?? 0),
          unknown_size_count: current.list.unknown_size_count - (removed.size_bytes == null ? 1 : 0),
        } }
      })
      setDeleteNotice({ scope, error: !result.disk_cleanup_complete, message: result.disk_cleanup_complete
        ? l('Checkpoint deleted.', '检查点已删除。')
        : l('Checkpoint removed from this run, but disk cleanup is incomplete. Check the Dashboard server log.', '检查点已从该运行移除，但磁盘清理未完成。请查看 Dashboard 服务端日志。') })
    } catch (error) {
      if (scope === currentScope.current) setDeleteNotice({ scope, error: true, message: error instanceof Error ? error.message : l('Deletion failed', '删除失败') })
    } finally {
      setDeleting(null)
      if (scope === currentScope.current) setRetry((value) => value + 1)
    }
  }

  const list = snapshot?.scope === scope ? snapshot.list : null
  const artifacts = list?.artifacts
  const checkpoints = artifacts?.filter((item) => item.kind === 'checkpoint') ?? []
  return <section className="facts-panel artifact-panel" id="artifacts">
    <div className="panel-head compact"><div><div className="eyebrow">{l('OUTPUT / CHECKPOINTS', '输出 / 检查点')}</div><h3>{l('Artifacts', '产物')}</h3></div><button className="button subtle artifact-button" type="button" onClick={() => setRetry((value) => value + 1)}><RotateCcw size={13} /> {l('Refresh', '刷新')}</button></div>
    {!artifacts && !error && <div className="artifact-feedback" role="status">{l('Loading artifacts…', '正在加载产物…')}</div>}
    {error && <div className="artifact-feedback">
      <div className="fact-error" role="alert"><CircleAlert size={14} /><span>{l('Unable to load artifacts.', '产物加载失败。')} {error}</span></div>
      <button className="button subtle artifact-button" onClick={() => setRetry((value) => value + 1)}><RotateCcw size={13} /> {l('Retry', '重试')}</button>
    </div>}
    {list && <>
      <div className="artifact-summary">{l(`${checkpoints.length} checkpoints`, `${checkpoints.length} 个检查点`)} <span>{formatBytes(list.total_size_bytes)}{list.unknown_size_count > 0 && l(' known · some sizes unknown', ' 已知 · 部分大小未知')}</span></div>
      {checkpoints.length ? <ul className="artifact-list">{checkpoints.map((item) => {
        const name = item.path.split('/').pop()
        const role = item.metadata?.checkpoint_role
        return <li key={`${item.kind}:${item.path}`}>
          <span className="status-marker" />
          <span title={item.path}>{name}{role === 'best' ? ` · ${l('Best', '最佳')}` : role === 'last' ? ` · ${l('Last', '末次')}` : ''}</span>
          <small>{item.size_bytes == null ? l('Unknown size', '大小未知') : formatBytes(item.size_bytes)}</small>
          <div className="artifact-actions">
            <button className="button subtle artifact-button" aria-label={l(`Copy path for ${name}`, `复制 ${name} 的路径`)} onClick={() => copyPath(item.path)}><Copy size={13} /> {l('Copy path', '复制路径')}</button>
            {item.resume_allowed && !run.config?.script_path && !ACTIVE_STATUSES.has(run.status) && <button className="button subtle artifact-button" aria-label={l(`Resume from ${name}`, `从 ${name} 恢复`)} disabled={resuming || deleting !== null} onClick={() => onResume(item.path)}><RotateCcw size={13} /> {l('Resume', '恢复')}</button>}
            {item.delete_allowed && <button className="button subtle artifact-button" type="button" aria-label={l(`Delete checkpoint ${name}`, `删除检查点 ${name}`)} disabled={deleting !== null || resuming} onClick={() => void deleteCheckpoint(item.path)}>{l('Delete', '删除')}</button>}
          </div>
        </li>
      })}</ul> : <div className="artifact-feedback">{l('No indexed checkpoints', '暂无已索引的检查点')}</div>}
      <PreviewGallery images={imageArtifacts(list.artifacts)} copyPath={copyPath} />
      <ReportGallery runId={run.id} reports={reportArtifacts(list.artifacts)} projectId={projectId} revision={revision} copyPath={copyPath} />
    </>}
    {deleteNotice?.scope === scope && <div className="artifact-feedback" role={deleteNotice.error ? 'alert' : 'status'}>{deleteNotice.message}</div>}
    {copyMessage && <div className="artifact-feedback" role="status">{copyMessage}</div>}
  </section>
}

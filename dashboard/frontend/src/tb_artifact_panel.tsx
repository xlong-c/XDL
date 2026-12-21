import { useEffect, useState } from 'preact/hooks'
import { api, type Artifact } from './api'
import { useI18n } from './i18n'
import { PreviewGallery } from './preview_gallery'

export function TbArtifactPanel({ dir, runs }: { dir: string; runs: string[] }) {
  const { l } = useI18n()
  const [picked, setPicked] = useState('')
  const run = runs.includes(picked) ? picked : runs[0]
  return <section aria-label={l('TensorBoard artifacts', 'TensorBoard 产物')}>
    <div className="eyebrow">{l('ARTIFACTS', '产物')}</div>
    {run ? <>
      {runs.length > 1 && <select className="cw-status" value={run} onChange={(event) => setPicked(event.currentTarget.value)} aria-label={l('Artifact run', '产物所属运行')}>
        {runs.map((name) => <option key={name} value={name}>{name}</option>)}
      </select>}
      <TbImageList key={run} dir={dir} run={run} />
    </> : <div className="artifact-feedback">{l('Select a run to view its images.', '选择运行以查看图像。')}</div>}
  </section>
}

function TbImageList({ dir, run }: { dir: string; run: string }) {
  const { l } = useI18n()
  const [result, setResult] = useState<{ artifacts: Artifact[]; truncated: boolean }>()
  const [failed, setFailed] = useState(false)
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    api.tbImages(dir, run, controller.signal).then((response) => {
      if (!controller.signal.aborted) setResult(response)
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true)
    })
    return () => controller.abort()
  }, [dir, run, refresh])

  const retry = () => { setFailed(false); setResult(undefined); setRefresh((current) => current + 1) }
  if (failed) return <div className="artifact-feedback" role="status">
    {l('Unable to list TensorBoard images.', '无法列出 TensorBoard 图像。')}{' '}
    <button type="button" className="button subtle artifact-button" onClick={retry}>{l('Retry', '重试')}</button>
  </div>
  if (!result) return <div className="artifact-feedback" role="status">{l('Loading TensorBoard images…', '正在加载 TensorBoard 图像…')}</div>
  return <>
    {result.truncated && <div className="artifact-feedback" role="status">{l('Showing a limited subset of image summaries.', '仅显示部分图像记录。')}</div>}
    <PreviewGallery images={result.artifacts} describeImage={(image) => {
      const { global_step: step, width, height } = image.metadata ?? {}
      return `${l('Step', '步数')} ${step} · ${width}×${height}`
    }} />
    <button type="button" className="button subtle artifact-button" onClick={retry}>{l('Refresh images', '刷新图像')}</button>
  </>
}

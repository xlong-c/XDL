import { useEffect, useRef, useState } from 'preact/hooks'
import type { Artifact } from './api'
import { comparableImages, imageCaption, imageURL, sampleId } from './run_artifacts'
import { useI18n } from './i18n'

const filename = (image: Artifact) => image.path.split('/').pop() ?? image.path

export function PreviewGallery({ images, copyPath, describeImage }: {
  images: Artifact[]
  copyPath?: (path: string) => void
  describeImage?: (image: Artifact) => string
}) {
  const { l, language } = useI18n()
  const caption = describeImage ?? ((image: Artifact) => imageCaption(image, language))
  const [activePath, setActivePath] = useState('')
  const [comparePath, setComparePath] = useState('')
  const [shown, setShown] = useState(8)
  const dialog = useRef<HTMLDialogElement>(null)
  const active = images.find((item) => item.path === activePath)
  const options = active ? comparableImages(active, images) : []
  const compare = options.find((item) => item.path === comparePath)
  useEffect(() => {
    const node = dialog.current
    if (active && node && !node.open) node.showModal()
    if (!active && node?.open) node.close()
  }, [active])

  return <section className="preview-gallery" aria-label={l('Preview images', '预览图像')}>
    <header><h4>{l('Images', '图像')}</h4><span>{images.length}</span></header>
    {!images.length && <div className="artifact-feedback">{l('No completed images', '暂无已完成的图像')}</div>}
    <div className="preview-grid">
      {images.slice(0, shown).map((image) => <figure key={image.path} className="preview-card">
        <PreviewImage image={image} onOpen={() => { setComparePath(''); setActivePath(image.path) }} />
        <figcaption>
          <strong title={image.path}>{filename(image)}</strong>
          <span>{caption(image)}</span>
          {sampleId(image) && <span>{l('Sample', '样本')} {sampleId(image)}</span>}
          {copyPath && <button className="button subtle artifact-button" type="button" onClick={() => copyPath(image.path)} aria-label={l(`Copy path for ${filename(image)}`, `复制 ${filename(image)} 的路径`)}>{l('Copy path', '复制路径')}</button>}
        </figcaption>
      </figure>)}
    </div>
    {shown < images.length && <button type="button" className="button subtle artifact-button" onClick={() => setShown((value) => value + 8)}>{l('Show more images', '显示更多图像')}</button>}
    <dialog className="preview-dialog" ref={dialog} aria-labelledby="preview-title" onClose={() => setActivePath('')}>
      {active && <>
        <header>
          <div><h3 id="preview-title">{filename(active)}</h3><small>{sampleId(active) ? `${l('Sample', '样本')} ${sampleId(active)}` : caption(active)}</small></div>
          <button className="button subtle" type="button" onClick={() => dialog.current?.close()}>{l('Close', '关闭')}</button>
        </header>
        {options.length > 0 && <label className="preview-compare">{l('Compare same sample', '对比同一样本')} <select value={comparePath} onChange={(event) => setComparePath(event.currentTarget.value)}>
          <option value="">{l('Single image', '单张图像')}</option>
          {options.map((item) => <option value={item.path} key={item.path}>{caption(item)} · {filename(item)}</option>)}
        </select></label>}
        <div className={`preview-large-grid${compare ? ' comparing' : ''}`}>
          {[active, ...(compare ? [compare] : [])].map((image) => <figure key={image.path}>
            <PreviewImage image={image} />
            <figcaption><strong>{filename(image)}</strong><span>{caption(image)}</span>
              {copyPath && <button className="button subtle artifact-button" type="button" onClick={() => copyPath(image.path)}>{l('Copy path', '复制路径')}</button>}
            </figcaption>
          </figure>)}
        </div>
      </>}
    </dialog>
  </section>
}

function PreviewImage({ image, onOpen }: { image: Artifact; onOpen?: () => void }) {
  const { l } = useI18n()
  const [attempt, setAttempt] = useState(0)
  const [failedURL, setFailedURL] = useState('')
  const url = imageURL(image, attempt)
  if (!url || failedURL === url) return <div className="preview-image-error" role="status">
    <span>{l('Image unavailable', '图像不可用')}</span><button type="button" onClick={() => setAttempt(Date.now())}>{l('Retry image', '重试加载图像')}</button>
  </div>
  const picture = <img src={url} loading={onOpen ? 'lazy' : 'eager'} alt={filename(image)} onError={() => setFailedURL(url)} />
  return onOpen ? <button className="preview-open" type="button" aria-label={l(`Open ${filename(image)}`, `打开 ${filename(image)}`)} onClick={onOpen}>{picture}</button> : picture
}

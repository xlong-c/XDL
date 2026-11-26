import { useEffect, useRef, useState } from 'preact/hooks'
import type { Artifact } from './api'
import { comparableImages, imageCaption, imageURL, sampleId } from './run_artifacts'

const filename = (image: Artifact) => image.path.split('/').pop() ?? image.path

export function PreviewGallery({ images, copyPath }: { images: Artifact[]; copyPath: (path: string) => void }) {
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

  return <section className="preview-gallery" aria-label="Preview images">
    <header><h4>Images</h4><span>{images.length}</span></header>
    {!images.length && <div className="artifact-feedback">No completed images</div>}
    <div className="preview-grid">
      {images.slice(0, shown).map((image) => <figure key={image.path} className="preview-card">
        <PreviewImage image={image} onOpen={() => { setComparePath(''); setActivePath(image.path) }} />
        <figcaption>
          <strong title={image.path}>{filename(image)}</strong>
          <span>{imageCaption(image)}</span>
          {sampleId(image) && <span>Sample {sampleId(image)}</span>}
          <button className="button subtle artifact-button" type="button" onClick={() => copyPath(image.path)} aria-label={`Copy path for ${filename(image)}`}>Copy path</button>
        </figcaption>
      </figure>)}
    </div>
    {shown < images.length && <button type="button" className="button subtle artifact-button" onClick={() => setShown((value) => value + 8)}>Show more images</button>}
    <dialog className="preview-dialog" ref={dialog} aria-labelledby="preview-title" onClose={() => setActivePath('')}>
      {active && <>
        <header>
          <div><h3 id="preview-title">{filename(active)}</h3><small>{sampleId(active) ? `Sample ${sampleId(active)}` : imageCaption(active)}</small></div>
          <button className="button subtle" type="button" onClick={() => dialog.current?.close()}>Close</button>
        </header>
        {options.length > 0 && <label className="preview-compare">Compare same sample <select value={comparePath} onChange={(event) => setComparePath(event.currentTarget.value)}>
          <option value="">Single image</option>
          {options.map((item) => <option value={item.path} key={item.path}>{imageCaption(item)} · {filename(item)}</option>)}
        </select></label>}
        <div className={`preview-large-grid${compare ? ' comparing' : ''}`}>
          {[active, ...(compare ? [compare] : [])].map((image) => <figure key={image.path}>
            <PreviewImage image={image} />
            <figcaption><strong>{filename(image)}</strong><span>{imageCaption(image)}</span>
              <button className="button subtle artifact-button" type="button" onClick={() => copyPath(image.path)}>Copy path</button>
            </figcaption>
          </figure>)}
        </div>
      </>}
    </dialog>
  </section>
}

function PreviewImage({ image, onOpen }: { image: Artifact; onOpen?: () => void }) {
  const [attempt, setAttempt] = useState(0)
  const [failedURL, setFailedURL] = useState('')
  const url = imageURL(image, attempt)
  if (!url || failedURL === url) return <div className="preview-image-error" role="status">
    <span>Image unavailable</span><button type="button" onClick={() => setAttempt(Date.now())}>Retry image</button>
  </div>
  const picture = <img src={url} loading={onOpen ? 'lazy' : 'eager'} alt={filename(image)} onError={() => setFailedURL(url)} />
  return onOpen ? <button className="preview-open" type="button" aria-label={`Open ${filename(image)}`} onClick={onOpen}>{picture}</button> : picture
}

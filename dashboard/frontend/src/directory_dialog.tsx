import { useEffect, useLayoutEffect, useRef, useState } from 'preact/hooks'
import { ArrowUp, ChevronRight, Folder, FolderPlus, HardDrive, LoaderCircle, X } from 'lucide-preact'
import { api, DirectoryEntry, DirectoryListing } from './api'
import { useI18n } from './i18n'

type DirectoryDialogProps = {
  title: string
  value?: string
  onSelect: (path: string) => void
  onClose: () => void
}

export function DirectoryDialog({ title, value, onSelect, onClose }: DirectoryDialogProps) {
  const { l } = useI18n()
  const [listing, setListing] = useState<DirectoryListing | null>(null)
  const [path, setPath] = useState(value ?? '')
  const [selected, setSelected] = useState(value ?? '')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [creating, setCreating] = useState(false)
  const [folderName, setFolderName] = useState('')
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

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError('')
    api.directories(path).then((response) => {
      if (cancelled) return
      setListing(response)
      setPath(response.path)
      if (!selected && response.path) setSelected(response.path)
    }).catch((reason) => {
      if (!cancelled) setError(reason instanceof Error ? reason.message : l('Failed to read directory', '目录读取失败'))
    }).finally(() => {
      if (!cancelled) setLoading(false)
    })
    return () => { cancelled = true }
  }, [path])

  const navigate = (target: string) => {
    setSelected(target)
    setPath(target)
  }

  const createFolder = async () => {
    const name = folderName.trim()
    if (!name || !path) return
    setCreating(true)
    setError('')
    try {
      const response = await api.createDirectory(path, name)
      setFolderName('')
      setSelected(response.path)
      setPath(response.path)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : l('Failed to create directory', '新建目录失败'))
    } finally {
      setCreating(false)
    }
  }

  const crumbs = path.split('/').filter(Boolean)
  return <div className="modal-backdrop directory-backdrop" onClick={(event) => { if (event.target === event.currentTarget) onClose() }}>
    <section className="directory-dialog" role="dialog" aria-modal="true" aria-label={title}>
      <header className="dialog-head">
        <div><div className="eyebrow">{l('DIRECTORY', '目录')}</div><h2>{title}</h2></div>
        <button ref={closeRef} className="icon-button" onClick={onClose} aria-label={l('Close directory picker', '关闭目录选择')}><X size={17} /></button>
      </header>
      <div className="directory-roots">
        {(listing?.roots ?? []).map((root) => <button type="button" key={root.path} className={`root-chip ${path === root.path ? 'active' : ''}`} onClick={() => navigate(root.path)}>
          <HardDrive size={13} /> {root.name || root.path}
        </button>)}
      </div>
      <div className="directory-breadcrumb" aria-label={l('Current location', '当前位置')}>
        <button type="button" className="crumb-root" onClick={() => navigate('')}>{l('Root', '根目录')}</button>
        {crumbs.map((crumb, index) => {
          const target = '/' + crumbs.slice(0, index + 1).join('/')
          return <span key={target}><ChevronRight size={12} /><button type="button" onClick={() => navigate(target)}>{crumb}</button></span>
        })}
      </div>
      {error && <div className="form-error" role="alert">{error}</div>}
      <div className="directory-list" role="listbox" aria-label={l('Subdirectories', '子目录')}>
        {loading && <div className="directory-empty"><LoaderCircle size={16} className="spin" /> {l('Reading directory…', '正在读取目录…')}</div>}
        {!loading && listing && listing.parent && <button type="button" className="directory-row up" onClick={() => navigate(listing.parent!)}><ArrowUp size={14} /><span>{l('Parent directory', '上一级')}</span></button>}
        {!loading && listing?.entries.map((entry: DirectoryEntry) => <button
          type="button"
          role="option"
          aria-selected={selected === entry.path}
          className={`directory-row ${selected === entry.path ? 'selected' : ''}`}
          key={entry.path}
          onClick={() => setSelected(entry.path)}
          onDblClick={() => navigate(entry.path)}
        >
          <Folder size={15} /><span>{entry.name}</span>{entry.project_id && <em>{l('bound project', '已绑定项目')}</em>}
        </button>)}
        {!loading && listing && !listing.entries.length && <div className="directory-empty">{l('No subdirectories. You can create one here.', '没有子目录。可以在这里新建一个。')}</div>}
      </div>
      <div className="directory-new">
        <input value={folderName} aria-label={l('New directory name', '新目录名称')} placeholder={l('New subdirectory', '新建子目录')} onInput={(event) => setFolderName((event.target as HTMLInputElement).value)} />
        <button type="button" className="button subtle" disabled={!path || !folderName.trim() || creating} onClick={() => void createFolder()}><FolderPlus size={14} /> {l('Create', '新建')}</button>
      </div>
      <footer className="dialog-foot">
        <div className="directory-selected" title={selected}>{selected || l('No directory selected', '尚未选择目录')}{listing?.free_bytes ? <small>{formatFree(listing.free_bytes)} {l('free', '可用')}</small> : null}</div>
        <div>
          <button type="button" className="button subtle" onClick={onClose}>{l('Cancel', '取消')}</button>
          <button type="button" className="button primary" disabled={!selected} onClick={() => { onSelect(selected); onClose() }}>{l('Choose this directory', '选择此目录')}</button>
        </div>
      </footer>
    </section>
  </div>
}

function formatFree(bytes: number): string {
  if (bytes >= 1 << 30) return `${(bytes / (1 << 30)).toFixed(1)} GB`
  return `${Math.max(1, Math.round(bytes / (1 << 20)))} MB`
}
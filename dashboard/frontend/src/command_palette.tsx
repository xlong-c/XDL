import { useEffect, useLayoutEffect, useRef, useState } from 'preact/hooks'
import { useI18n } from './i18n'
import './command_palette.css'

export type DashboardView = 'overview' | 'projects' | 'scripts' | 'workflow' | 'archive' | 'host' | 'compare'
export type PaletteCommand = { id: string; label: string; keywords?: string; action: () => void }

export function editingText(target: EventTarget | null): boolean {
  return target instanceof Element && Boolean(target.closest('input:not([type="checkbox"]):not([type="radio"]), textarea, select, [contenteditable]:not([contenteditable="false"]), [role="textbox"]'))
}

export function useCommandShortcut(open: () => void, blocked: boolean) {
  // Apply modal blocking at commit, before focus is used for the next key.
  useLayoutEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (blocked || event.defaultPrevented || event.isComposing || event.repeat || editingText(event.target)) return
      if (event.key.toLowerCase() !== 'k' || (!event.ctrlKey && !event.metaKey) || event.shiftKey || event.altKey) return
      event.preventDefault()
      open()
    }
    document.addEventListener('keydown', keydown)
    return () => document.removeEventListener('keydown', keydown)
  }, [open, blocked])
}

export function CommandPalette({ commands, onClose }: { commands: PaletteCommand[]; onClose: () => void }) {
  const { l } = useI18n()
  const dialog = useRef<HTMLDialogElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState(0)
  const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const visible = commands.filter(({ label, keywords }) =>
    tokens.every((token) => `${label} ${keywords ?? ''}`.toLowerCase().includes(token))).slice(0, 40)
  const active = Math.min(selected, visible.length - 1)

  useEffect(() => {
    const node = dialog.current
    if (!node) return
    node.showModal()
    input.current?.focus()
    return () => { if (node.open) node.close() }
  }, [])

  const close = () => {
    dialog.current?.close()
    onClose()
  }
  const execute = (item: PaletteCommand) => {
    close()
    item.action()
  }

  return <dialog className="command-dialog" ref={dialog} aria-labelledby="command-title" onCancel={(event) => { event.preventDefault(); close() }}>
    <header><h2 id="command-title">{l('Command palette', '命令面板')}</h2><button className="button subtle" type="button" onClick={close}>{l('Close', '关闭')}</button></header>
    <input ref={input} type="search" value={query} aria-label={l('Find a command or run', '查找命令或运行')} onInput={(event) => { setQuery(event.currentTarget.value); setSelected(0) }} onKeyDown={(event) => {
      if (event.isComposing || active < 0) return
      if (event.key === 'Enter') { event.preventDefault(); execute(visible[active]); return }
      if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
      event.preventDefault()
      const next = (active + (event.key === 'ArrowDown' ? 1 : -1) + visible.length) % visible.length
      setSelected(next)
      dialog.current?.querySelectorAll<HTMLButtonElement>('.command-item')[next]?.scrollIntoView({ block: 'nearest' })
    }} />
    <div className="command-results">
      {visible.map((item, index) => <button key={item.id} type="button" className={`command-item ${index === active ? 'is-active' : ''}`} onClick={() => execute(item)}>{item.label}</button>)}
      {!visible.length && <p role="status">{l('No matching commands', '没有匹配的命令')}</p>}
    </div>
  </dialog>
}

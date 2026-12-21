import { useEffect, useRef, useState } from 'preact/hooks'
import { api, ApiRequestError, type Template } from './api'
import { templateLabel, useI18n } from './i18n'
import './template_defaults_editor.css'

export function TemplateDefaultsEditor() {
  const { l, language } = useI18n()
  const [templates, setTemplates] = useState<Template[]>([])
  const [selected, setSelected] = useState<Template | undefined>()
  const [draft, setDraft] = useState('')
  const [preview, setPreview] = useState('')
  const [error, setError] = useState('')
  const [catalogError, setCatalogError] = useState('')
  const [saved, setSaved] = useState(false)
  const [conflict, setConflict] = useState(false)
  const [busy, setBusy] = useState(false)
  const pending = useRef(false)
  const mounted = useRef(true)

  const select = (template?: Template) => {
    setSelected(template)
    setDraft(template?.editable_defaults_yaml ?? '')
    setPreview('')
    setError('')
    setSaved(false)
    setConflict(false)
  }

  const reload = async (id?: string) => {
    if (pending.current) return
    pending.current = true
    setBusy(true)
    setError('')
    try {
      const response = await api.templates()
      if (!mounted.current) return
      setTemplates(response.templates)
      setCatalogError(response.reload_error ?? '')
      select(response.templates.find((item) => item.id === id) ?? response.templates[0])
    } catch (reason) {
      if (mounted.current) setError(reason instanceof Error ? reason.message : l('Could not load templates', '无法加载模板'))
    } finally {
      pending.current = false
      if (mounted.current) setBusy(false)
    }
  }

  useEffect(() => {
    mounted.current = true
    void reload()
    return () => { mounted.current = false }
  }, [])

  const apply = async (save: boolean) => {
    if (!selected?.revision || pending.current || conflict) return
    pending.current = true
    setBusy(true)
    setError('')
    setPreview('')
    setSaved(false)
    try {
      const request = save ? api.saveTemplateDefaults : api.validateTemplateDefaults
      const result = await request(selected.id, selected.revision, draft)
      if (!mounted.current) return
      if (save) {
        const template = { ...result.template, editable_defaults_yaml: result.yaml }
        setTemplates((items) => items.map((item) => item.id === template.id ? template : item))
        select(template)
        setSaved(true)
      } else {
        setPreview(result.yaml)
      }
    } catch (reason) {
      if (!mounted.current) return
      if (reason instanceof ApiRequestError && reason.code === 'template_changed') {
        setConflict(true)
        setError(l('The template changed on disk. Copy your draft if needed, then reload before editing again.', '磁盘上的模板已更改。请按需复制草稿，重新加载后再编辑。'))
      } else {
        setError(reason instanceof Error ? reason.message : l('Template validation failed', '模板校验失败'))
      }
    } finally {
      pending.current = false
      if (mounted.current) setBusy(false)
    }
  }

  const locked = busy || conflict || Boolean(catalogError) || !selected?.revision || !draft.trim()
  return <section className="experiment-detail template-defaults-editor" aria-label={l('Template defaults', '模板默认值')} aria-busy={busy}>
    <header className="experiment-head">
      <div><div className="eyebrow">{l('REGISTERED TEMPLATES', '已注册模板')}</div><h2>{l('Edit template defaults', '编辑模板默认值')}</h2></div>
      <button className="button subtle" type="button" disabled={busy} onClick={() => void reload(selected?.id)}>{l('Reload and discard draft', '重新加载并丢弃草稿')}</button>
    </header>
    <p>{l('These server-wide defaults apply to future template runs. Edit only the listed keys and their scalar values. The source training config is not editable here.', '这些服务端全局默认值会应用于后续的模板运行。只可编辑列出的键及其标量值，不能修改源训练配置。')}</p>
    <label className="field"><span>{l('Registered template', '已注册模板')}</span>
      <select value={selected?.id ?? ''} disabled={busy || !templates.length} onChange={(event) => {
        const id = event.currentTarget.value
        select(templates.find((item) => item.id === id))
      }}>
        {!templates.length && <option value="">{l('No templates', '没有模板')}</option>}
        {templates.map((template) => <option key={template.id} value={template.id}>{templateLabel(template.id, template.label, language)}</option>)}
      </select>
    </label>
    {catalogError && <p className="form-error" role="alert">{catalogError}</p>}
    {error && <p className="form-error" role="alert">{error}</p>}
    {selected && <>
      <label className="field"><span>{l('Default values (YAML)', '默认值 (YAML)')} · <code>{selected.revision?.slice(0, 8)}</code></span>
        <textarea rows={12} spellcheck={false} readOnly={busy || conflict || Boolean(catalogError)} value={draft} onInput={(event) => {
          setDraft(event.currentTarget.value)
          setPreview('')
          setSaved(false)
        }} />
      </label>
      <div className="experiment-actions">
        <button className="button subtle" type="button" disabled={locked} onClick={() => void apply(false)}>{l('Validate and preview', '校验并预览')}</button>
        <button className="button primary" type="button" disabled={locked || draft === selected.editable_defaults_yaml} onClick={() => void apply(true)}>{l('Save defaults', '保存默认值')}</button>
      </div>
    </>}
    {saved && <p role="status">{l('Saved and reloaded.', '已保存并热重载。')}</p>}
    {preview && <div role="status" className="template-defaults-preview">
      <h3>{l('Validated defaults (no files written)', '已校验默认值 (未写入文件)')}</h3><pre>{preview}</pre>
    </div>}
  </section>
}

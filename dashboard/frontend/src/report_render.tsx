import { h } from 'preact'
import type { ComponentChildren, VNode } from 'preact'
import { useI18n } from './i18n'

// Underscore emphasis is intentionally not parsed: identifiers and literal
// HTML such as window.__report_xss must survive as plain text.
const INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[[^\]\n]+\]\([^)\s]+\))/g
const LINK = /^\[([^\]]+)\]\(([^)\s]+)\)$/

function safeLink(href: string): string | null {
  const trimmed = href.trim()
  if (!/^https?:\/\//i.test(trimmed)) return null
  try {
    const parsed = new URL(trimmed)
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? trimmed : null
  } catch {
    return null
  }
}

/**
 * Inline Markdown rendered only as Preact text nodes. Raw HTML in a report is
 * shown as literal text, and links are limited to http(s) URLs.
 */
export function renderInline(text: string, keyPrefix = ''): ComponentChildren[] {
  const out: ComponentChildren[] = []
  const pattern = new RegExp(INLINE.source, 'g')
  let last = 0
  let match: RegExpExecArray | null
  while ((match = pattern.exec(text))) {
    if (match.index > last) out.push(text.slice(last, match.index))
    const token = match[0]
    const key = `${keyPrefix}i${match.index}`
    if (token.startsWith('`')) {
      out.push(<code key={key}>{token.slice(1, -1)}</code>)
    } else if (token.startsWith('**')) {
      out.push(<strong key={key}>{renderInline(token.slice(2, -2), key)}</strong>)
    } else if (token.startsWith('[')) {
      const link = LINK.exec(token)
      const href = link ? safeLink(link[2]) : null
      if (link && href) {
        out.push(<a key={key} href={href} target="_blank" rel="noopener noreferrer">{renderInline(link[1], key)}</a>)
      } else if (link) {
        out.push(<span key={key}>{renderInline(link[1], key)}</span>)
      } else {
        out.push(token)
      }
    } else {
      out.push(<em key={key}>{renderInline(token.slice(1, -1), key)}</em>)
    }
    last = match.index + token.length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/
const HORIZONTAL = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/
const LIST_ITEM = /^\s{0,3}([-*+]|\d+[.)])\s+(.*)$/
const FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([^`\s]*)\s*$/
const TABLE_DELIMITER = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/

function tableCells(line: string): string[] {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim())
}

function isTableStart(lines: string[], index: number): boolean {
  return lines[index].includes('|') && index + 1 < lines.length && TABLE_DELIMITER.test(lines[index + 1])
}

function isBlockStart(lines: string[], index: number): boolean {
  const line = lines[index]
  return HEADING.test(line) || HORIZONTAL.test(line) || FENCE.test(line)
    || /^\s{0,3}>\s?/.test(line) || LIST_ITEM.test(line) || isTableStart(lines, index)
}

/** Parse the subset of Markdown used by evaluation reports without any HTML injection. */
// Heading tags are created dynamically, so keep the generic open to avoid
// reusing one narrow Preact VNode props type for every node kind.
export function parseMarkdown(source: string): VNode<any>[] {
  const lines = source.replace(/\r\n?/g, '\n').split('\n')
  const nodes: VNode<any>[] = []
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    if (!line.trim()) { i += 1; continue }
    const key = `md-${i}`
    const fence = FENCE.exec(line)
    if (fence) {
      const marker = fence[1]
      const lang = fence[2].replace(/[^A-Za-z0-9_+-]/g, '')
      const body: string[] = []
      i += 1
      while (i < lines.length && !lines[i].trim().startsWith(marker.slice(0, 3))) { body.push(lines[i]); i += 1 }
      if (i < lines.length) i += 1
      nodes.push(<pre key={key}><code class={lang ? `language-${lang}` : undefined}>{body.join('\n')}</code></pre>)
      continue
    }
    const heading = HEADING.exec(line)
    if (heading) {
      const content = renderInline(heading[2], key)
      const level = `h${heading[1].length}` as 'h1' | 'h2' | 'h3' | 'h4' | 'h5' | 'h6'
      nodes.push(<div key={key} class="report-heading">{h(level, null, content)}</div>)
      i += 1
      continue
    }
    if (HORIZONTAL.test(line)) {
      nodes.push(<hr key={key} />)
      i += 1
      continue
    }
    if (/^\s{0,3}>\s?/.test(line)) {
      const quoted: string[] = []
      while (i < lines.length && /^\s{0,3}>\s?/.test(lines[i])) {
        quoted.push(lines[i].replace(/^\s{0,3}>\s?/, ''))
        i += 1
      }
      nodes.push(<blockquote key={key}>{parseMarkdown(quoted.join('\n'))}</blockquote>)
      continue
    }
    if (isTableStart(lines, i)) {
      const header = tableCells(line)
      const rows: string[][] = []
      i += 2
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        rows.push(tableCells(lines[i]))
        i += 1
      }
      nodes.push(<div key={key} class="report-table-wrap"><table class="report-table">
        <thead><tr>{header.map((cell, column) => <th key={column} scope="col">{renderInline(cell, `${key}h${column}`)}</th>)}</tr></thead>
        <tbody>{rows.map((row, rowIndex) => <tr key={rowIndex}>{header.map((_, column) => <td key={column}>{renderInline(row[column] ?? '', `${key}r${rowIndex}c${column}`)}</td>)}</tr>)}</tbody>
      </table></div>)
      continue
    }
    const item = LIST_ITEM.exec(line)
    if (item) {
      const ordered = /\d/.test(item[1])
      const items: string[] = []
      while (i < lines.length) {
        const current = LIST_ITEM.exec(lines[i])
        if (current && /\d/.test(current[1]) === ordered) {
          items.push(current[2])
          i += 1
        } else if (!lines[i].trim() && i + 1 < lines.length && LIST_ITEM.test(lines[i + 1])) {
          i += 1
        } else {
          break
        }
      }
      const listItems = items.map((text, index) => <li key={index}>{renderInline(text, `${key}l${index}`)}</li>)
      nodes.push(ordered ? <ol key={key}>{listItems}</ol> : <ul key={key}>{listItems}</ul>)
      continue
    }
    const paragraph: string[] = [line]
    i += 1
    while (i < lines.length && lines[i].trim() && !isBlockStart(lines, i)) { paragraph.push(lines[i]); i += 1 }
    nodes.push(<p key={key}>{renderInline(paragraph.join(' '), key)}</p>)
  }
  return nodes
}

export function MarkdownReport({ source }: { source: string }) {
  return <div class="report-markdown">{parseMarkdown(source)}</div>
}

type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }

function isRecord(value: unknown): value is Record<string, JsonValue> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function cellText(value: JsonValue | undefined): string {
  if (value === undefined) return ''
  if (value === null) return 'null'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

const MAX_ROWS = 200
const MAX_COLUMNS = 50

function StructuredTable({ rows, columns }: { rows: Record<string, JsonValue>[]; columns: string[] }) {
  const { l } = useI18n()
  const shownColumns = columns.slice(0, MAX_COLUMNS)
  const shownRows = rows.slice(0, MAX_ROWS)
  return <>
    <div class="report-table-wrap"><table class="report-table">
      <thead><tr>{shownColumns.map((column) => <th key={column} scope="col">{column}</th>)}</tr></thead>
      <tbody>{shownRows.map((row, rowIndex) => <tr key={rowIndex}>{shownColumns.map((column) => <td key={column}>{cellText(row[column])}</td>)}</tr>)}</tbody>
    </table></div>
    {(rows.length > MAX_ROWS || columns.length > MAX_COLUMNS) && <p class="report-note">
      {l(`Showing ${Math.min(rows.length, MAX_ROWS)} of ${rows.length} rows and ${shownColumns.length} of ${columns.length} columns.`,
        `仅显示 ${rows.length} 行中的前 ${Math.min(rows.length, MAX_ROWS)} 行、${columns.length} 列中的前 ${shownColumns.length} 列。`)}
    </p>}
  </>
}

/** Render top-level JSON objects and record arrays as tables; fall back to preformatted text. */
export function JsonReport({ source }: { source: string }) {
  const { l } = useI18n()
  let value: JsonValue
  try {
    value = JSON.parse(source) as JsonValue
  } catch (error) {
    return <div class="report-error" role="alert">{l('Report is not valid JSON', '报告不是有效的 JSON')}: {error instanceof Error ? error.message : ''}</div>
  }
  if (Array.isArray(value)) {
    if (!value.length) return <p class="report-note">{l('Empty list', '空列表')}</p>
    if (value.every(isRecord)) {
      const columns: string[] = []
      for (const row of value) for (const key of Object.keys(row)) if (!columns.includes(key)) columns.push(key)
      return <StructuredTable rows={value} columns={columns} />
    }
    return <pre class="report-json">{JSON.stringify(value, null, 2)}</pre>
  }
  if (isRecord(value)) {
    const columns = Object.keys(value)
    if (!columns.length) return <p class="report-note">{l('Empty object', '空对象')}</p>
    return <div class="report-table-wrap"><table class="report-table">
      <thead><tr><th scope="col">{l('Field', '字段')}</th><th scope="col">{l('Value', '值')}</th></tr></thead>
      <tbody>{columns.map((column) => <tr key={column}><th scope="row">{column}</th><td>{cellText(value[column])}</td></tr>)}</tbody>
    </table></div>
  }
  return <pre class="report-json">{JSON.stringify(value, null, 2)}</pre>
}

// @vitest-environment happy-dom
import { cleanup, render, screen } from '@testing-library/preact'
import { afterEach, expect, it } from 'vitest'
import { JsonReport, MarkdownReport } from './report_render'

afterEach(cleanup)

it('renders Markdown headings, lists, tables, inline formatting and safe links', () => {
  const source = [
    '# Evaluation',
    '',
    'Accuracy is **0.92** with `lr=0.001` and *stable* training.',
    '',
    '- first item',
    '- second item',
    '',
    '1. step one',
    '2. step two',
    '',
    '| Name | Value |',
    '| --- | --- |',
    '| acc | 0.92 |',
    '| loss | 0.1 |',
    '',
    '[details](https://example.com/report?x=1&y=2)',
    '',
    '> quoted line',
    '',
    '```python',
    'print("ok")',
    '```',
    '',
    '---',
  ].join('\n')
  const { container } = render(<MarkdownReport source={source} />)
  expect(container.querySelector('h1')?.textContent).toBe('Evaluation')
  expect(container.querySelector('strong')?.textContent).toBe('0.92')
  expect(container.querySelector('p code')?.textContent).toBe('lr=0.001')
  expect(container.querySelector('p em')?.textContent).toBe('stable')
  expect(container.querySelectorAll('ul > li').length).toBe(2)
  expect(container.querySelectorAll('ol > li').length).toBe(2)
  expect(container.querySelectorAll('thead th').length).toBe(2)
  expect(container.querySelectorAll('tbody tr').length).toBe(2)
  expect(container.querySelector('tbody td')?.textContent).toBe('acc')
  expect(container.querySelector('blockquote')?.textContent).toBe('quoted line')
  expect(container.querySelector('pre code.language-python')?.textContent).toBe('print("ok")')
  expect(container.querySelector('hr')).not.toBeNull()
  const link = container.querySelector('a')
  expect(link?.getAttribute('href')).toBe('https://example.com/report?x=1&y=2')
  expect(link?.getAttribute('target')).toBe('_blank')
  expect(link?.getAttribute('rel')).toBe('noopener noreferrer')
  expect(link?.textContent).toBe('details')
})

it('keeps raw HTML as literal text and drops non-http(s) links', () => {
  const source = [
    '<script>window.reportXss = true</script>',
    '',
    '<img src=x onerror="window.reportXss = true">',
    '',
    '[click](javascript:alert(1)) and [file](file:///etc/passwd) and [mail](mailto:a@b.c)',
  ].join('\n')
  const { container } = render(<MarkdownReport source={source} />)
  expect(container.querySelector('script')).toBeNull()
  expect(container.querySelector('img')).toBeNull()
  expect(container.querySelector('a')).toBeNull()
  expect((window as unknown as { reportXss?: boolean }).reportXss).toBeUndefined()
  expect(container.textContent).toContain('<script>window.reportXss = true</script>')
  expect(container.textContent).toContain('<img src=x onerror="window.reportXss = true">')
  expect(container.textContent).toContain('click')
  expect(container.textContent).not.toContain('javascript:')
})

it('renders JSON objects as key/value rows and record arrays as tables', () => {
  const object = render(<JsonReport source={JSON.stringify({ accuracy: 0.9, nested: { a: 1 }, ok: true, empty: null })} />)
  const rows = object.container.querySelectorAll('tbody tr')
  expect(rows.length).toBe(4)
  expect(rows[0].textContent).toBe('accuracy0.9')
  expect(rows[1].textContent).toBe('nested{"a":1}')
  expect(rows[2].textContent).toBe('oktrue')
  expect(rows[3].textContent).toBe('emptynull')
  object.unmount()

  const array = render(<JsonReport source={JSON.stringify([{ name: 'a', value: 1 }, { value: 2, extra: 'x' }])} />)
  expect([...array.container.querySelectorAll('thead th')].map((node) => node.textContent)).toEqual(['name', 'value', 'extra'])
  expect(array.container.querySelectorAll('tbody tr').length).toBe(2)
  expect(array.container.querySelectorAll('tbody tr')[1].textContent).toBe('2x')
  array.unmount()

  const scalars = render(<JsonReport source="[1, 2] " />)
  expect(scalars.container.querySelector('pre.report-json')?.textContent).toContain('1')
  scalars.unmount()
})

it('handles empty JSON structures and invalid JSON', () => {
  const emptyArray = render(<JsonReport source="[]" />)
  expect(emptyArray.container.textContent).toContain('Empty list')
  emptyArray.unmount()
  const emptyObject = render(<JsonReport source="{}" />)
  expect(emptyObject.container.textContent).toContain('Empty object')
  emptyObject.unmount()
  const invalid = render(<JsonReport source="{oops" />)
  expect(invalid.container.querySelector('[role="alert"]')?.textContent).toContain('Report is not valid JSON')
})

it('truncates oversized JSON tables with a visible note', () => {
  const rows = Array.from({ length: 201 }, (_, index) => ({ index }))
  const { container } = render(<JsonReport source={JSON.stringify(rows)} />)
  expect(container.querySelectorAll('tbody tr').length).toBe(200)
  expect(container.querySelector('.report-note')?.textContent).toContain('Showing 200 of 201 rows')
  expect(screen.getByText(/Showing 200 of 201 rows/)).toBeTruthy()
})

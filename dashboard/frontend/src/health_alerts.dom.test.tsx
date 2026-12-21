// @vitest-environment happy-dom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/preact'
import { afterEach, expect, it, vi } from 'vitest'
import { AlertBanner, AlertBell, useHealthAlerts, type HealthAlert } from './health_alerts'

function alert(id: number): HealthAlert {
  return { id, run_id: `run-${id}`, type: 'alert', created_at: '2026-12-01T08:00:00Z', reliable: true, payload: {
    rule: 'non_finite_loss', message: 'Non-finite loss detected', non_finite_metrics: { train_loss: 'NaN' },
  } }
}

function Fixture({ projectId }: { projectId: string }) {
  const feed = useHealthAlerts(projectId)
  return <><AlertBell feed={feed} onOpenRun={() => {}} /><AlertBanner alert={feed.alerts[0]} onOpenRun={() => {}} /></>
}

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

it('loads scoped history, asks permission only on click and delivers live alerts once', async () => {
  const instances: Source[] = []
  class Source extends EventTarget {
    close = vi.fn()
    constructor(public url: string) { super(); instances.push(this) }
  }
  const desktop = vi.fn()
  class FakeNotification {
    static permission = 'default'
    static requestPermission = vi.fn(async () => {
      FakeNotification.permission = 'granted'
      return 'granted'
    })
    constructor(title: string, options: NotificationOptions) { desktop(title, options) }
  }
  vi.stubGlobal('EventSource', Source)
  vi.stubGlobal('Notification', FakeNotification)
  vi.stubGlobal('fetch', vi.fn(async (url: string) => Response.json({ alerts: url.includes('project+A') ? [alert(1)] : [], next_before: 0 })))
  const view = render(<Fixture projectId="project A" />)
  expect((await screen.findByRole('status')).textContent).toContain('train_loss = NaN')
  expect(instances[0].url).toBe('/api/alerts/stream?after=1&project_id=project+A')
  expect(FakeNotification.requestPermission).not.toHaveBeenCalled()
  expect(desktop).not.toHaveBeenCalled()
  fireEvent.click(screen.getByLabelText('Health alerts'))
  fireEvent.click(screen.getByText('Enable desktop notifications'))
  await waitFor(() => expect(FakeNotification.requestPermission).toHaveBeenCalledOnce())
  act(() => {
    for (let i = 0; i < 2; i++) instances[0].dispatchEvent(new MessageEvent('alert', { data: JSON.stringify(alert(2)) }))
  })
  expect(desktop).toHaveBeenCalledOnce()
  expect(desktop.mock.calls[0][1].tag).toBe('xdl-alert-2')
  view.rerender(<Fixture projectId="B" />)
  await waitFor(() => expect(instances[1]?.url).toBe('/api/alerts/stream?after=0&project_id=B'))
  expect(instances[0].close).toHaveBeenCalledOnce()
  expect(screen.queryByRole('status')).toBeNull()
})

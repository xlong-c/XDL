import { Bell, CircleAlert, X } from 'lucide-preact'
import { useEffect, useRef, useState } from 'preact/hooks'
import { api, subscribe, type DashboardEvent } from './api'
import { useI18n } from './i18n'
import './health_alerts.css'

export type HealthAlert = DashboardEvent & {
  type: 'alert'
  payload: {
    rule: string
    message: string
    non_finite_metrics?: Record<string, string>
    global_step?: number
    gpu_index?: number
    temperature_c?: number
    threshold_seconds?: number
  }
}

export function mergeAlerts(current: HealthAlert[], incoming: HealthAlert[]): HealthAlert[] {
  return [...new Map([...current, ...incoming].map((item) => [item.id, item])).values()]
    .sort((a, b) => b.id - a.id)
}

function desktopPermission() {
  return typeof window.Notification === 'function' ? window.Notification.permission : 'unsupported'
}

export function useHealthAlerts(projectId?: string) {
  const [state, setState] = useState({ projectId, alerts: [] as HealthAlert[], nextBefore: 0, failed: false })
  const [permission, setPermission] = useState(desktopPermission)
  const [reload, setReload] = useState(0)
  const active = useRef<AbortController>()
  const { l } = useI18n()

  useEffect(() => {
    setState({ projectId, alerts: [], nextBefore: 0, failed: false })
    if (!projectId) return
    const controller = new AbortController()
    active.current = controller
    let stream: EventSource | undefined
    void api.alerts(projectId, 0, controller.signal).then((page) => {
      if (controller.signal.aborted) return
      let latest = page.alerts[0]?.id ?? 0
      setState({ projectId, alerts: page.alerts, nextBefore: page.next_before, failed: false })
      stream = subscribe(api.alertStream(projectId, latest), {
        alert: (item) => {
          if (controller.signal.aborted || item.type !== 'alert' || item.id <= latest) return
          latest = item.id
          const alert = item as HealthAlert
          setState((current) => ({ ...current, alerts: mergeAlerts(current.alerts, [alert]) }))
          if (desktopPermission() === 'granted') {
            try {
              new window.Notification(l('XDL training alert', 'XDL 训练告警'), {
                body: alertText(alert, l), tag: `xdl-alert-${alert.id}`,
              })
            } catch {
              // A platform may not support desktop notifications despite granting permission.
            }
          }
        },
      })
    }).catch(() => {
      if (!controller.signal.aborted) setState((current) => ({ ...current, failed: true }))
    })
    return () => { controller.abort(); stream?.close() }
  }, [projectId, reload, l])

  const current = state.projectId === projectId ? state : { projectId, alerts: [], nextBefore: 0, failed: false }
  return {
    ...current, permission,
    retry: () => setReload((attempt) => attempt + 1),
    enable: async () => {
      if (desktopPermission() !== 'default') return
      try { setPermission(await window.Notification.requestPermission()) } catch { /* Permission stays unchanged. */ }
    },
    more: async () => {
      const controller = active.current
      if (!controller || !projectId || !current.nextBefore) return
      try {
        const page = await api.alerts(projectId, current.nextBefore, controller.signal)
        if (!controller.signal.aborted) setState((prev) => ({ ...prev, alerts: mergeAlerts(prev.alerts, page.alerts), nextBefore: page.next_before, failed: false }))
      } catch {
        if (!controller.signal.aborted) setState((prev) => ({ ...prev, failed: true }))
      }
    },
  }
}

type AlertFeed = ReturnType<typeof useHealthAlerts>
type Translate = (en: string, zh: string) => string

function alertText(alert: HealthAlert, l: Translate): string {
  const payload = alert.payload
  switch (payload.rule) {
    case 'non_finite_loss':
      return `${l('Non-finite loss detected', '发现非有限损失')}: ${Object.entries(payload.non_finite_metrics ?? {}).map(([key, value]) => `${key} = ${value}`).join(', ')}`
    case 'oom': return l('Out of memory detected', '发现内存或显存不足')
    case 'gpu_temperature': return l(`GPU ${payload.gpu_index}: ${payload.temperature_c} °C`, `GPU ${payload.gpu_index} 温度过高: ${payload.temperature_c} °C`)
    case 'stall': return l(`No training step advanced in ${payload.threshold_seconds} seconds`, `训练步数已停滞 ${payload.threshold_seconds} 秒`)
    default: return payload.message
  }
}

export function AlertBell({ feed, onOpenRun }: { feed: AlertFeed; onOpenRun: (id: string) => void }) {
  const { l } = useI18n()
  if (!feed.projectId) return null
  return <details className="health-alert-bell" key={feed.projectId}>
    <summary className="icon-button" aria-label={l('Health alerts', '健康告警')} title={l('Health alerts', '健康告警')}>
      <Bell size={16} />{feed.alerts.length > 0 && <span className="health-alert-dot" />}
    </summary>
    <div className="health-alert-menu">
      <strong>{l('Health alerts', '健康告警')}</strong>
      {feed.permission === 'default' && <button type="button" className="button subtle" onClick={() => void feed.enable()}>{l('Enable desktop notifications', '启用桌面通知')}</button>}
      {feed.permission === 'denied' && <small>{l('Desktop notifications are blocked by the browser.', '桌面通知已被浏览器阻止。')}</small>}
      {feed.failed && <button type="button" className="button subtle" onClick={feed.retry}>{l('Could not load alerts. Retry', '无法加载告警。重试')}</button>}
      {!feed.failed && !feed.alerts.length && <small>{l('No alerts recorded', '没有告警记录')}</small>}
      {feed.alerts.length > 0 && <ul>{feed.alerts.map((alert) => <li key={alert.id}>
        <button type="button" onClick={(event) => {
          event.currentTarget.closest('details')?.removeAttribute('open')
          onOpenRun(alert.run_id)
        }}>{alertText(alert, l)}</button>
        <small><time dateTime={alert.created_at}>{new Date(alert.created_at).toLocaleString()}</time> · {alert.run_id.slice(0, 8)}</small>
      </li>)}</ul>}
      {feed.nextBefore > 0 && <button type="button" className="button subtle" onClick={() => void feed.more()}>{l('Older alerts', '较早的告警')}</button>}
    </div>
  </details>
}

export function AlertBanner({ alert, onOpenRun }: { alert?: HealthAlert; onOpenRun: (id: string) => void }) {
  const { l } = useI18n()
  const [dismissed, setDismissed] = useState(0)
  if (!alert || alert.id === dismissed) return null
  return <div className="notice health-alert-banner" role="status">
    <CircleAlert size={16} />
    <span>{alertText(alert, l)}</span>
    <button type="button" className="button subtle" onClick={() => onOpenRun(alert.run_id)}>{l('Open run', '打开运行')}</button>
    <button type="button" className="icon-button" aria-label={l('Dismiss alert banner', '关闭告警横幅')} onClick={() => setDismissed(alert.id)}><X size={15} /></button>
  </div>
}

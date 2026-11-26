import { useEffect, useState } from 'preact/hooks'
import { api, formatBytes, GpuHistoryWindow, HostHistory, HostHistoryField, SystemSnapshot } from './api'
import { GPU_WINDOWS } from './gpu_telemetry'

/** 字节速率人性化: 1.2 MB/s. */
export function formatRate(bytesPerSec: number | undefined): string {
  if (bytesPerSec == null || !Number.isFinite(bytesPerSec)) return '—'
  return `${formatBytes(bytesPerSec)}/s`
}

/** 通用折线路径, 纵轴 [min, max] 夹紧. */
export function pathFor(values: number[], width: number, height: number, min: number, max: number): string {
  if (!values.length) return ''
  const span = max - min || 1
  return values.map((value, index) => {
    const x = values.length === 1 ? width / 2 : (index / (values.length - 1)) * width
    const y = height - ((Math.min(max, Math.max(min, value)) - min) / span) * height
    return `${index ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`
  }).join('')
}

function statText(field: HostHistoryField | undefined, unit: 'percent' | 'rate'): string {
  if (!field) return 'collecting…'
  const fmt = (value: number) => (unit === 'percent' ? `${Math.round(value)}%` : formatRate(value))
  return `min ${fmt(field.stats.min)} · avg ${fmt(field.stats.avg)} · max ${fmt(field.stats.max)}`
}

function HostChart({ title, unit, primary, secondary, primaryLabel, secondaryLabel }: {
  title: string
  unit: 'percent' | 'rate'
  primary?: HostHistoryField
  secondary?: HostHistoryField
  primaryLabel: string
  secondaryLabel?: string
}) {
  const primaryValues = (primary?.points ?? []).map((point) => point[1])
  const secondaryValues = (secondary?.points ?? []).map((point) => point[1])
  const max = unit === 'percent' ? 100 : Math.max(1, ...primaryValues, ...secondaryValues)
  return <div className="console-box host-chart">
    <div className="box-title"><span>{title}</span><span className="box-aux">{primaryLabel}{secondaryLabel ? ` + ${secondaryLabel}` : ''}</span></div>
    <svg viewBox="0 0 300 80" preserveAspectRatio="none" aria-label={`${title} history`}>
      {[0.25, 0.5, 0.75].map((frac) => <line key={frac} x1="0" x2="300" y1={80 * frac} y2={80 * frac} stroke="var(--line)" stroke-width="0.5" />)}
      {primaryValues.length > 1 && <path d={pathFor(primaryValues, 300, 80, 0, max)} fill="none" stroke="var(--orange)" stroke-width="1.3" />}
      {secondaryValues.length > 1 && <path d={pathFor(secondaryValues, 300, 80, 0, max)} fill="none" stroke="var(--cyan)" stroke-width="1.3" />}
    </svg>
    <div className="host-chart-stats"><span>{statText(primary, unit)}</span>{secondary && <span className="cyan">{statText(secondary, unit)}</span>}</div>
  </div>
}

export function HostSignals({ system, online }: { system: SystemSnapshot; online: boolean }) {
  const [historyWindow, setHistoryWindow] = useState<GpuHistoryWindow>('5m')
  const [history, setHistory] = useState<HostHistory | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    let timer = 0
    const refreshMs = GPU_WINDOWS.find((item) => item.id === historyWindow)?.refreshMs ?? 15_000
    const load = async () => {
      try {
        const response = await api.hostHistory(historyWindow, controller.signal)
        if (!controller.signal.aborted) setHistory(response)
      } catch {
        // 历史不可用时保留 live 卡.
      }
      if (!controller.signal.aborted) timer = window.setTimeout(load, refreshMs)
    }
    load()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [historyWindow])

  const fields = history?.fields ?? {}
  return <section className="host-view" aria-label="Host signals">
    <div className="host-toolbar">
      <div className="window-seg" role="group" aria-label="Host history window">
        {GPU_WINDOWS.map((item) => <button key={item.id} type="button" aria-pressed={historyWindow === item.id} onClick={() => setHistoryWindow(item.id)}>{item.id}</button>)}
      </div>
      <span className="host-sample-count">{history ? `${history.sample_count} samples in window` : 'loading history…'}{online ? '' : ' · telemetry offline'}</span>
    </div>
    <div className="host-cards">
      <div className="console-box host-card"><div className="box-title"><span>CPU</span></div><strong>{Math.round(system.cpu_percent ?? 0)}%</strong><small>host aggregate</small></div>
      <div className="console-box host-card"><div className="box-title"><span>MEMORY</span></div><strong>{Math.round(system.memory?.percent ?? 0)}%</strong><small>{system.memory ? `${formatBytes(system.memory.used)} / ${formatBytes(system.memory.total)}` : '—'}</small></div>
      <div className="console-box host-card"><div className="box-title"><span>DISK</span></div><strong>{Math.round(system.disk?.percent ?? 0)}%</strong><small>{system.disk ? `${formatBytes(system.disk.free)} free` : '—'}</small></div>
      <div className="console-box host-card"><div className="box-title"><span>PROCESSES</span></div><strong>{system.processes?.count ?? 0}</strong><small>{system.processes ? `${formatBytes(system.processes.rss_bytes)} rss · ${Math.round(system.processes.cpu_percent)}% cpu` : '—'}</small></div>
      <div className="console-box host-card"><div className="box-title"><span>DISK IO</span></div><strong>{formatRate(system.disk_io?.read_bytes_per_sec)}</strong><small>read · write {formatRate(system.disk_io?.write_bytes_per_sec)}</small></div>
      <div className="console-box host-card"><div className="box-title"><span>NETWORK</span></div><strong>{formatRate(system.network?.bytes_sent_per_sec)}</strong><small>sent · recv {formatRate(system.network?.bytes_recv_per_sec)}</small></div>
    </div>
    <div className="host-charts">
      <HostChart title="CPU %" unit="percent" primary={fields.cpu_percent} primaryLabel="cpu" />
      <HostChart title="MEMORY %" unit="percent" primary={fields.memory_percent} primaryLabel="memory" />
      <HostChart title="DISK IO" unit="rate" primary={fields.disk_read} secondary={fields.disk_write} primaryLabel="read" secondaryLabel="write" />
      <HostChart title="NETWORK" unit="rate" primary={fields.net_sent} secondary={fields.net_recv} primaryLabel="sent" secondaryLabel="recv" />
    </div>
  </section>
}
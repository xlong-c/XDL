import { useEffect, useState } from 'preact/hooks'
import { api, GpuHistory, GpuHistorySeries, GpuHistoryWindow, SystemSnapshot } from './api'
import { useI18n } from './i18n'

export type LiveGpu = NonNullable<SystemSnapshot['gpus']>[number]

/** 历史窗口与重取节奏: 窗口越长, 刷新越稀疏. */
export const GPU_WINDOWS: { id: GpuHistoryWindow; refreshMs: number }[] = [
  { id: '60s', refreshMs: 5_000 },
  { id: '5m', refreshMs: 15_000 },
  { id: '30m', refreshMs: 60_000 },
  { id: '6h', refreshMs: 120_000 },
]

/** 块字符电平表的点亮段数, fraction 超出 [0,1] 时夹紧. */
export function meterSegments(fraction: number, segments: number): boolean[] {
  const clamped = Math.min(1, Math.max(0, Number.isFinite(fraction) ? fraction : 0))
  const lit = Math.round(clamped * segments)
  return Array.from({ length: segments }, (_, index) => index < lit)
}

/** 1-4 卡单列宽行, 5-8 卡双列紧凑卡, 更多卡双列限高滚动兜底. */
export function gpuLayoutClass(count: number): string {
  if (count <= 4) return 'gpu-single'
  if (count <= 8) return 'gpu-double'
  return 'gpu-double gpu-scroll'
}

/** 利用率 sparkline 路径, 纵轴固定 0-100%. */
export function sparkPath(values: number[], width: number, height: number): string {
  if (!values.length) return ''
  return values
    .map((value, index) => {
      const x = values.length === 1 ? width / 2 : (index / (values.length - 1)) * width
      const y = height - (Math.min(100, Math.max(0, value)) / 100) * height
      return `${index ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join('')
}

function BlockMeter({ fraction, segments, tone }: { fraction: number; segments: number; tone: 'util' | 'vram' }) {
  const lit = meterSegments(fraction, segments)
  return <span className={`block-meter ${tone}`} aria-hidden="true">{lit.map((on, index) => <span key={index} className={on ? (index >= segments - 3 ? 'on hi' : 'on') : 'off'}>{on ? '█' : '░'}</span>)}</span>
}

export type GpuOwner = { id: string; name: string; color: string }

function GpuCard({ gpu, series, compact, owner, onSelect }: { gpu: LiveGpu; series?: GpuHistorySeries; compact: boolean; owner?: GpuOwner; onSelect?: (id: string) => void }) {
  const { l } = useI18n()
  const segments = compact ? 12 : 22
  const memoryFraction = (gpu.memory_total_mib ?? 0) > 0 && gpu.memory_used_mib !== undefined ? gpu.memory_used_mib / gpu.memory_total_mib! : 0
  const values = (series?.points ?? []).map((point) => point[1])
  const stats = series?.stats.utilization
  const hot = (gpu.temperature_c ?? 0) >= 80
  const name = gpu.name ?? `${(gpu.accelerator ?? 'cuda').toUpperCase()} ${gpu.index}`
  return <div className="gpu-card">
    <div className="gpu-card-head">
      <strong>{name}</strong>
      {owner
        ? <button type="button" className="gpu-owner" style={{ borderColor: owner.color, color: owner.color }} title={l(`Focus ${owner.name}`, `聚焦 ${owner.name}`)} onClick={() => onSelect?.(owner.id)}>{owner.name}</button>
        : <span className="gpu-owner idle" title={l('No active run owns this GPU', '没有活跃运行占用此 GPU')}>{l('unassigned', '未分配')}</span>}
      <span className={`gpu-chips ${hot ? 'hot' : ''}`}>{gpu.temperature_c === undefined ? '—' : `${Math.round(gpu.temperature_c)}°C`} · {gpu.power_w === undefined ? '—' : `${Math.round(gpu.power_w)}W`}</span>
    </div>
    <div className="gpu-meter-row"><span className="meter-key">UTIL</span><BlockMeter fraction={(gpu.utilization ?? 0) / 100} segments={segments} tone="util" /><b>{gpu.utilization === undefined ? '—' : `${Math.round(gpu.utilization)}%`}</b></div>
    <div className="gpu-meter-row"><span className="meter-key">VRAM</span><BlockMeter fraction={memoryFraction} segments={segments} tone="vram" /><b>{gpu.memory_used_mib === undefined ? '—' : `${(gpu.memory_used_mib / 1024).toFixed(1)}/${gpu.memory_total_mib === undefined ? '—' : (gpu.memory_total_mib / 1024).toFixed(1)}G`}</b></div>
    <div className="gpu-history">
      <svg viewBox="0 0 100 24" preserveAspectRatio="none" aria-label={l(`${name} utilization history`, `${name} 利用率历史`)}>
        {values.length > 1 && <path d={sparkPath(values, 100, 24)} fill="none" stroke="currentColor" stroke-width="1.2" />}
      </svg>
      <span className="gpu-stats">{stats ? l(`min ${Math.round(stats.min)} · avg ${Math.round(stats.avg)} · max ${Math.round(stats.max)}`, `最小 ${Math.round(stats.min)} · 平均 ${Math.round(stats.avg)} · 最大 ${Math.round(stats.max)}`) : l('collecting…', '采集中…')}</span>
    </div>
  </div>
}

export function GpuTelemetry({ gpus, owners, onSelect }: { gpus: LiveGpu[]; owners?: Record<number, GpuOwner>; onSelect?: (id: string) => void }) {
  const { l } = useI18n()
  const [historyWindow, setHistoryWindow] = useState<GpuHistoryWindow>('5m')
  const [history, setHistory] = useState<GpuHistory | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    let timer = 0
    const refreshMs = GPU_WINDOWS.find((item) => item.id === historyWindow)?.refreshMs ?? 15_000
    const load = async () => {
      try {
        const response = await api.gpuHistory(historyWindow, controller.signal)
        if (!controller.signal.aborted) setHistory(response)
      } catch {
        // 历史暂不可用时保留 live 电平表, 不打断监控.
      }
      if (!controller.signal.aborted) timer = window.setTimeout(load, refreshMs)
    }
    load()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [historyWindow])

  const compact = gpus.length > 4
  return <section className="console-box gpu-telemetry" aria-label="GPU telemetry">
    <div className="box-title"><span>{l('GPU TELEMETRY', 'GPU 遥测')}</span><span className="box-aux">{l(`${gpus.length} ${gpus.length === 1 ? 'device' : 'devices'}`, `${gpus.length} 张卡`)}</span></div>
    <div className="window-seg" role="group" aria-label={l('GPU history window', 'GPU 历史窗口')}>
      {GPU_WINDOWS.map((item) => <button key={item.id} type="button" aria-pressed={historyWindow === item.id} onClick={() => setHistoryWindow(item.id)}>{item.id}</button>)}
    </div>
    {gpus.length ? <div className={`gpu-grid ${gpuLayoutClass(gpus.length)}`}>
       {gpus.map((gpu) => <GpuCard key={`${gpu.accelerator ?? 'cuda'}:${gpu.index}`} gpu={gpu} compact={compact} owner={owners?.[gpu.index]} onSelect={onSelect} series={history?.gpus.find((item) => item.index === gpu.index && (item.accelerator ?? 'cuda') === (gpu.accelerator ?? 'cuda'))} />)}
     </div> : <div className="console-empty">{l('no accelerator sample', '暂无加速器采样')}</div>}
  </section>
}

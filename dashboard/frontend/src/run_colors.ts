import type { Theme } from './theme'

/** run 级配色: 矩阵占卡 chip, GPU owner chip, overlay 序列与对比表共用同一来源. */
export const RUN_PALETTE: Record<Theme, string[]> = {
  light: ['#ac5031', '#087477', '#4d4a8a', '#507137', '#8b5b15', '#934467', '#39586e', '#696154'],
  dark: ['#f08a4b', '#4fc3c7', '#a9a3e8', '#9fcf7f', '#e0b45a', '#e88ab0', '#8fc0e8', '#cfc4a8'],
}

export const CHART_AXIS: Record<Theme, { stroke: string; grid: string }> = {
  light: { stroke: '#756c60', grid: '#ebe7df' },
  dark: { stroke: '#9aa4b2', grid: '#262d37' },
}

export const CHART_FONT = '11px "Cascadia Mono", Consolas, monospace'

/** 按 active run 顺序取色, 越界回绕, 负索引安全. */
export function runColor(index: number, theme: Theme): string {
  const palette = RUN_PALETTE[theme]
  return palette[((index % palette.length) + palette.length) % palette.length]
}

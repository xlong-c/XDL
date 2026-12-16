import { createContext } from 'preact'
import { useContext } from 'preact/hooks'

export type Language = 'zh' | 'en'

export const LANGUAGE_STORAGE_KEY = 'xdl-dashboard-language'

/** 显式保存的语言优先; 否则跟随浏览器语言, 非中文环境默认英文. */
export function resolveLanguage(stored: string | null, browser: string | undefined): Language {
  if (stored === 'zh' || stored === 'en') return stored
  return (browser ?? '').toLowerCase().startsWith('zh') ? 'zh' : 'en'
}

export function initialLanguage(): Language {
  let stored: string | null = null
  try {
    stored = window.localStorage.getItem(LANGUAGE_STORAGE_KEY)
  } catch {
    // Storage may be unavailable in private mode; fall back to the browser language.
  }
  return resolveLanguage(stored, window.navigator.language)
}

export type I18n = {
  language: Language
  setLanguage: (language: Language) => void
  /** 轻量内联词典: l(英文, 中文). */
  l: (en: string, zh: string) => string
}

export const I18nContext = createContext<I18n>({
  language: 'en',
  setLanguage: () => undefined,
  l: (en) => en,
})

export const useI18n = (): I18n => useContext(I18nContext)

export function translate(language: Language, en: string, zh: string): string {
  return language === 'zh' ? zh : en
}

const STATUS_ZH: Record<string, string> = {
  queued: '排队中',
  validating: '校验中',
  starting: '启动中',
  running: '运行中',
  pause_requested: '等待暂停',
  paused: '已暂停',
  stopping: '停止中',
  checkpoint_pausing: '保存并暂停',
  checkpoint_paused: '已保存并暂停',
  stopped: '已停止',
  succeeded: '成功',
  failed: '失败',
  error: '错误',
  tfevents: 'TFEvents',
}

/** 状态枚举的展示文本; 中文给出本地化标签, 英文保留原始状态名. */
export function statusLabel(status: string, language: Language): string {
  if (language === 'zh') return STATUS_ZH[status] ?? status.replaceAll('_', ' ')
  return status.replaceAll('_', ' ')
}

/** 启动方式展示: none 在中文界面写成更易读的"单进程". */
export function launcherLabel(launcher: string, language: Language): string {
  if (language === 'zh' && launcher === 'none') return '单进程'
  return launcher
}

const TEMPLATE_LABELS_EN: Record<string, string> = {
  'classification-cifar10': 'CIFAR-10 VGG demo',
  'classification-cifar10-demo': 'CIFAR-10 VGG local demo',
  'classification-cifar100': 'CIFAR-100 VGG classification',
  'polyp-seg-unet': 'Polyp segmentation (U-Net, Kvasir-SEG)',
  'synthetic-classification': 'Synthetic classification',
}

/** 模板名来自服务端 catalog; 英文界面下映射已知模板, 未知模板保持原始配置. */
export function templateLabel(templateId: string, original: string, language: Language): string {
  if (language === 'en') return TEMPLATE_LABELS_EN[templateId] ?? original
  return original
}

const TEMPLATE_FIELD_LABELS_EN: Record<string, string> = {
  '实验名称': 'Experiment name',
  '实验名': 'Experiment name',
  'Epoch 数': 'Epochs',
  'epochs': 'Epochs',
  'batch size': 'Batch size',
  'num workers': 'DataLoader workers',
  '数据目录': 'Data directory',
  '数据集目录 (相对 data_root)': 'Dataset directory (relative to data_root)',
  '缺失时下载 CIFAR-10': 'Download CIFAR-10 if missing',
  '缺失时下载 CIFAR-100': 'Download CIFAR-100 if missing',
  '学习率': 'Learning rate',
  '训练样本数': 'Training samples',
  '验证样本数': 'Validation samples',
}

export function templateFieldLabel(original: string, language: Language): string {
  if (language === 'en') return TEMPLATE_FIELD_LABELS_EN[original] ?? original
  return original
}

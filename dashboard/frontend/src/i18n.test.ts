import { describe, expect, it } from 'vitest'
import { resolveLanguage, statusLabel, templateFieldLabel, templateLabel, translate } from './i18n'

describe('language resolution', () => {
  it('lets an explicit stored choice win over the browser language', () => {
    expect(resolveLanguage('zh', 'en-US')).toBe('zh')
    expect(resolveLanguage('en', 'zh-CN')).toBe('en')
  })
  it('follows Chinese browser locales and defaults other locales to English', () => {
    expect(resolveLanguage(null, 'zh-CN')).toBe('zh')
    expect(resolveLanguage(null, 'zh-Hant-TW')).toBe('zh')
    expect(resolveLanguage(null, 'en-US')).toBe('en')
    expect(resolveLanguage('invalid', undefined)).toBe('en')
  })
})

describe('translations', () => {
  it('picks the requested language and localizes known statuses', () => {
    expect(translate('zh', 'Refresh', '刷新')).toBe('刷新')
    expect(translate('en', 'Refresh', '刷新')).toBe('Refresh')
    expect(statusLabel('checkpoint_paused', 'zh')).toBe('已保存并暂停')
    expect(statusLabel('pause_requested', 'en')).toBe('pause requested')
    expect(statusLabel('custom_state', 'zh')).toBe('custom state')
  })
  it('maps built-in template metadata for English while keeping raw unknown values', () => {
    expect(templateLabel('polyp-seg-unet', 'Polyp 分割 (U-Net, Kvasir-SEG)', 'en')).toBe('Polyp segmentation (U-Net, Kvasir-SEG)')
    expect(templateLabel('custom', '自定义模板', 'en')).toBe('自定义模板')
    expect(templateLabel('polyp-seg-unet', 'Polyp 分割 (U-Net, Kvasir-SEG)', 'zh')).toBe('Polyp 分割 (U-Net, Kvasir-SEG)')
    expect(templateFieldLabel('数据目录', 'en')).toBe('Data directory')
    expect(templateFieldLabel('自定义字段', 'en')).toBe('自定义字段')
  })
})

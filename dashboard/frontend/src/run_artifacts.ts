import type { Artifact } from './api'
import type { Language } from './i18n'

export function imageArtifacts(artifacts: Artifact[]): Artifact[] {
  return artifacts.filter((item) => (item.kind === 'preview' || item.kind === 'image') && item.url)
}

export function sampleId(artifact: Artifact): string | undefined {
  const value = artifact.metadata?.sample_id
  return typeof value === 'string' && value.length ? value : undefined
}

export function comparableImages(artifact: Artifact, images: Artifact[]): Artifact[] {
  const sample = sampleId(artifact)
  if (!sample) return []
  return images.filter((other) => other.path !== artifact.path && sampleId(other) === sample)
}

export function imageCaption(artifact: Artifact, language: Language = 'en'): string {
  const step = artifact.metadata?.global_step
  const epoch = artifact.metadata?.epoch
  const stepText = typeof step === 'number' ? String(step) : language === 'zh' ? '未知' : 'unknown'
  const epochText = typeof epoch === 'number' ? String(epoch) : language === 'zh' ? '未知' : 'unknown'
  return language === 'zh' ? `步数 ${stepText} · 轮次 ${epochText}` : `Step ${stepText} · epoch ${epochText}`
}

export function imageURL(artifact: Artifact, attempt: number): string {
  if (!artifact.url) return ''
  const params = new URLSearchParams()
  const modified = artifact.metadata?.modified_at
  if (typeof modified === 'string') params.set('v', modified)
  if (attempt > 0) params.set('retry', String(attempt))
  return params.size ? `${artifact.url}?${params}` : artifact.url
}

import type { Artifact } from './api'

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

export function imageCaption(artifact: Artifact): string {
  const step = artifact.metadata?.global_step
  const epoch = artifact.metadata?.epoch
  return `Step ${typeof step === 'number' ? step : 'unknown'} · epoch ${typeof epoch === 'number' ? epoch : 'unknown'}`
}

export function imageURL(artifact: Artifact, attempt: number): string {
  if (!artifact.url) return ''
  const params = new URLSearchParams()
  const modified = artifact.metadata?.modified_at
  if (typeof modified === 'string') params.set('v', modified)
  if (attempt > 0) params.set('retry', String(attempt))
  return params.size ? `${artifact.url}?${params}` : artifact.url
}

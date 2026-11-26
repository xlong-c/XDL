import { describe, expect, it } from 'vitest'
import { GPU_WINDOWS, gpuLayoutClass, meterSegments, sparkPath } from './gpu_telemetry'

describe('meterSegments', () => {
  it('lights proportional segments', () => {
    expect(meterSegments(0.5, 22).filter(Boolean)).toHaveLength(11)
    expect(meterSegments(1, 14).every(Boolean)).toBe(true)
    expect(meterSegments(0, 14).some(Boolean)).toBe(false)
  })
  it('clamps out-of-range and non-finite fractions', () => {
    expect(meterSegments(1.4, 10).filter(Boolean)).toHaveLength(10)
    expect(meterSegments(-2, 10).some(Boolean)).toBe(false)
    expect(meterSegments(Number.NaN, 10).some(Boolean)).toBe(false)
  })
})

describe('gpuLayoutClass', () => {
  it('keeps 1-4 cards in a single column', () => {
    for (const count of [1, 2, 3, 4]) expect(gpuLayoutClass(count)).toBe('gpu-single')
  })
  it('switches to two columns for 5-8 cards', () => {
    for (const count of [5, 6, 7, 8]) expect(gpuLayoutClass(count)).toBe('gpu-double')
  })
  it('caps taller layouts with scrolling beyond 8 cards', () => {
    expect(gpuLayoutClass(9)).toBe('gpu-double gpu-scroll')
    expect(gpuLayoutClass(16)).toBe('gpu-double gpu-scroll')
  })
})

describe('sparkPath', () => {
  it('returns empty path without samples', () => {
    expect(sparkPath([], 100, 24)).toBe('')
  })
  it('maps 0-100% onto the box height', () => {
    expect(sparkPath([0, 100], 100, 24)).toBe('M0.0,24.0L100.0,0.0')
  })
  it('clamps values and centers a single sample', () => {
    expect(sparkPath([150], 100, 24)).toBe('M50.0,0.0')
    expect(sparkPath([-5], 100, 24)).toBe('M50.0,24.0')
  })
})

describe('GPU_WINDOWS', () => {
  it('covers the backend windows with slowing refresh', () => {
    expect(GPU_WINDOWS.map((item) => item.id)).toEqual(['60s', '5m', '30m', '6h'])
    const rates = GPU_WINDOWS.map((item) => item.refreshMs)
    expect([...rates].sort((a, b) => a - b)).toEqual(rates)
  })
})
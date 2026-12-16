import { describe, expect, it } from 'vitest'
import type { ProjectFileEntry } from './api'
import { filterProjectEntries, isGeneratedDir, visibleTreeRows } from './project_tree'

const entry = (path: string, kind: ProjectFileEntry['kind'] = 'file'): ProjectFileEntry => ({
  name: path.split('/').pop() ?? path, path, kind, ...(kind === 'file' ? { size: 10 } : {}),
})

describe('project tree filtering', () => {
  it('recognizes generated directories without hiding source directories', () => {
    expect(isGeneratedDir('build')).toBe(true)
    expect(isGeneratedDir('dist')).toBe(true)
    expect(isGeneratedDir('xdl.egg-info')).toBe(true)
    expect(isGeneratedDir('bdist.linux-x86_64')).toBe(true)
    expect(isGeneratedDir('__pycache__')).toBe(true)
    expect(isGeneratedDir('train')).toBe(false)
    expect(isGeneratedDir('building')).toBe(false)
  })

  it('drops build outputs and every descendant but keeps real sources', () => {
    const entries = [
      entry('build', 'directory'), entry('build/lib/xdl/__init__.py'),
      entry('dist', 'directory'), entry('dist/app.js'),
      entry('xdl.egg-info', 'directory'), entry('xdl.egg-info/PKG-INFO'),
      entry('bdist.linux-x86_64', 'directory'), entry('bdist.linux-x86_64/lib'),
      entry('train', 'directory'), entry('train/core', 'directory'),
      entry('train/core/train_x.py'), entry('README.md'),
    ]
    expect(filterProjectEntries(entries).map((item) => item.path)).toEqual([
      'train', 'train/core', 'train/core/train_x.py', 'README.md',
    ])
  })

  it('renders only top-level rows until directories are explicitly expanded', () => {
    const entries = [
      entry('train', 'directory'), entry('train/core', 'directory'),
      entry('train/core/train_x.py'), entry('README.md'),
    ]
    expect(visibleTreeRows(entries, new Set()).map((item) => item.path)).toEqual(['train', 'README.md'])
    expect(visibleTreeRows(entries, new Set(['train'])).map((item) => item.path)).toEqual(['train', 'train/core', 'README.md'])
    expect(visibleTreeRows(entries, new Set(['train', 'train/core'])).map((item) => item.path)).toEqual([
      'train', 'train/core', 'train/core/train_x.py', 'README.md',
    ])
  })
})

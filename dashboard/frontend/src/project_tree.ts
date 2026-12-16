import type { ProjectFileEntry } from './api'

const GENERATED_DIR = /^(?:build|dist|__pycache__|node_modules|venv|\.venv|\.tox|htmlcov|coverage|\.pytest_cache|\.ruff_cache|\.mypy_cache|\.xdl|eggs)$/

/** 生成目录和构建产物不属于项目源码树, 不应挤占文件浏览与训练脚本选择. */
export function isGeneratedDir(name: string): boolean {
  return GENERATED_DIR.test(name) || name.startsWith('bdist.') || name.endsWith('.egg-info')
}

/** 过滤生成目录本身以及其中的所有文件, 保留项目真实源码. */
export function filterProjectEntries(entries: ProjectFileEntry[]): ProjectFileEntry[] {
  return entries.filter((entry) => {
    const parts = entry.path.split('/')
    const dirs = entry.kind === 'directory' ? parts : parts.slice(0, -1)
    return !dirs.some(isGeneratedDir)
  })
}

/** 把后端扁平清单折叠成树: 只返回顶层项和已展开目录的直接子项. */
export function visibleTreeRows(entries: ProjectFileEntry[], expanded: ReadonlySet<string>): ProjectFileEntry[] {
  const children = new Map<string, ProjectFileEntry[]>()
  for (const entry of entries) {
    const slash = entry.path.lastIndexOf('/')
    const parent = slash < 0 ? '' : entry.path.slice(0, slash)
    const siblings = children.get(parent)
    if (siblings) siblings.push(entry)
    else children.set(parent, [entry])
  }
  const rows: ProjectFileEntry[] = []
  const walk = (parent: string) => {
    for (const entry of children.get(parent) ?? []) {
      rows.push(entry)
      if (entry.kind === 'directory' && expanded.has(entry.path)) walk(entry.path)
    }
  }
  walk('')
  return rows
}

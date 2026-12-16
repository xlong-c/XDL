import { DRAFT_STORAGE_KEY } from './workflow/serialization'

export type WorkflowScope = {
  projectId: string
  experimentId?: string
  revision?: number
}

/** 草稿按项目与实验隔离; 默认项目且未选实验时沿用旧键, 只迁移一次. */
export function workflowDraftKey(scope?: WorkflowScope): string {
  if (!scope || (scope.projectId === 'default' && !scope.experimentId)) return DRAFT_STORAGE_KEY
  return `xdl.dashboard.workflow.v3.${scope.projectId}.${scope.experimentId ?? 'project'}`
}

/** 切换项目/实验时用它作 React key, 保证旧请求和草稿不串写. */
export function workflowScopeKey(scope?: WorkflowScope): string {
  return `${scope?.projectId ?? 'default'}:${scope?.experimentId ?? ''}`
}
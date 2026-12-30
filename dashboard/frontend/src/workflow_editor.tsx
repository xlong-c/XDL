import { useCallback, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState } from 'preact/hooks'
import { createPortal } from 'preact/compat'
import {
  AlertCircle,
  Check,
  CircleDot,
  Copy,
  Ellipsis,
  GitBranch,
  Play,
  Plus,
  Redo2,
  Save,
  Search,
  SlidersHorizontal,
  Trash2,
  Undo2,
  Unplug,
  WandSparkles,
  X,
} from 'lucide-preact'
import { api, type ComponentMetadata, type Experiment, Run, SystemSnapshot, WorkflowRequestError } from './api'
import { workflowDraftKey, workflowScopeKey, type WorkflowScope } from './project_scope'
import { useI18n } from './i18n'
import {
  CatalogIndex,
  ParamSpec,
  checkParam,
  canonicalType,
  defaultParams,
  indexCatalog,
  indexStepCatalog,
  inputPorts,
  kindColor,
  kindIcon,
  kindOf,
  newEdgeId,
  newNodeId,
  nodeLabel,
  outputPorts,
  targetOf,
} from './workflow/catalog'
import { issuesBySeverity, nodesWithIssues, validateLocally } from './workflow/validation'
import { editHistory, positionNode, preservesNativeKeys, reduceEditHistory } from './workflow/editor_history'
import { layoutGraph } from './workflow/layout'
import {
  DRAFT_STORAGE_KEY,
  emptyState,
  parseDraft,
  restoreSnapshot,
  serializeDraft,
  starterState,
  toSnapshot,
} from './workflow/serialization'
import type {
  EditorState,
  Graph,
  JsonValue,
  NodePosition,
  WorkflowIssue,
  WorkflowNode,
  WorkflowRecord,
  WorkflowSnapshot,
} from './workflow/types'

type WorkflowEditorProps = {
  gpus: NonNullable<SystemSnapshot['gpus']>
  onQueued: (run: Run) => void
  onNotice: (message: string) => void
  scope?: WorkflowScope
  initialSnapshot?: WorkflowSnapshot
  onExperimentSaved?: (experiment: Experiment) => void
}

type Panel = 'library' | 'settings'
type Phase = 'draft' | 'checking' | 'queued' | 'failed'

type DragState = { id: string; pointerId: number; originX: number; originY: number; position: NodePosition }
type DragPreview = { id: string; position: NodePosition }
type NodeMenu = { nodeId: string; x: number; y: number; trigger: HTMLElement }

type LinkState = { node: string; port: string; x: number; y: number }

const NODE_DRAG_TYPE = 'application/x-xdl-workflow-node'
const NODE_WIDTH = 196
const HEAD_HEIGHT = 44
const PORT_ROW = 22
const PORT_TOP = HEAD_HEIGHT + 68
const CANVAS_PADDING = 60
const ASSEMBLY_LAYOUT_ORDER = new Map([
  'transform', 'dataset', 'dataset_split', 'collate', 'dataloader', 'model', 'optimizer', 'loss',
].map((kind, rank) => [kind, rank]))
const EMPTY_GRAPH: Graph = { nodes: [], edges: [] }
type GraphLayer = 'assembly' | 'step'

function portOffset(list: { name: string }[], name: string): number {
  const index = list.findIndex((item) => item.name === name)
  return PORT_TOP + (index < 0 ? 0 : index) * PORT_ROW
}

function nodeHeight(index: CatalogIndex, kind: string): number {
  const rows = Math.max(inputPorts(index, kind).length, outputPorts(index, kind).length, 1)
  return PORT_TOP + rows * PORT_ROW + 6
}

function nodeRuntimeState(node: WorkflowNode, graph: Graph, flagged: Set<string>): 'error' | 'ready' | 'idle' | 'stale' | 'disabled' {
  if (node.mode === 'disabled') return 'disabled'
  if (flagged.has(node.id)) return 'error'
  const hasIncoming = graph.edges.some((edge) => edge.to.node === node.id)
  const hasOutgoing = graph.edges.some((edge) => edge.from.node === node.id)
  if (hasIncoming && !hasOutgoing) return 'ready'
  if (hasIncoming) return 'stale'
  return 'idle'
}

export function WorkflowEditor({ gpus, onQueued, onNotice, scope, initialSnapshot, onExperimentSaved }: WorkflowEditorProps) {
  const { l } = useI18n()
  const [assemblyIndex, setIndex] = useState<CatalogIndex | null>(null)
  const [componentInfo, setComponentInfo] = useState<ComponentMetadata[]>([])
  const [componentStatus, setComponentStatus] = useState<'loading' | 'ready' | 'unavailable'>('loading')
  const [catalogError, setCatalogError] = useState('')
  const [edits, dispatchEdit] = useReducer(reduceEditHistory, undefined, () => editHistory('', emptyState()))
  const state = edits.present
  const [layer, setLayer] = useState<GraphLayer>('assembly')
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null)
  const [panel, setPanel] = useState<Panel>('library')
  const [query, setQuery] = useState('')
  const [phase, setPhase] = useState<Phase>('draft')
  const [preflightOpen, setPreflightOpen] = useState(true)
  const [serverIssues, setServerIssues] = useState<WorkflowIssue[] | null>(null)
  const [history, setHistory] = useState<WorkflowRecord[]>([])
  const [link, setLink] = useState<LinkState | null>(null)
  const [nodeMenu, setNodeMenu] = useState<NodeMenu | null>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const inspectorRef = useRef<HTMLElement>(null)
  const drag = useRef<DragState | null>(null)
  const [dragPreview, setDragPreview] = useState<DragPreview | null>(null)
  const canvasRef = useRef<HTMLDivElement>(null)
  const libraryDrag = useRef<{ kind: string; layer: GraphLayer } | null>(null)
  const [canvasDropActive, setCanvasDropActive] = useState(false)
  const draftKey = workflowDraftKey(scope)
  const revisionRef = useRef(scope?.revision ?? 0)
  const scopeKey = workflowScopeKey(scope)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    revisionRef.current = scope?.revision ?? 0
  }, [scope?.revision, scope?.experimentId])

  useEffect(() => {
    let cancelled = false
    api.workflowCatalog()
      .then((response) => {
        if (cancelled) return
        const catalogIndex = indexCatalog(response.catalog)
        setIndex(catalogIndex)
      })
      .catch((error: unknown) => {
        if (cancelled) return
        setCatalogError(error instanceof Error ? error.message : l('Failed to load node catalog', '节点目录加载失败'))
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    api.workflowComponents(scope?.projectId, controller.signal).then(({ components }) => {
      if (controller.signal.aborted) return
      setComponentInfo(components)
      setComponentStatus('ready')
    }).catch(() => {
      if (!controller.signal.aborted) setComponentStatus('unavailable')
    })
    return () => controller.abort()
  }, [scope?.projectId])

  useEffect(() => {
    api.workflows(scope?.projectId)
      .then((response) => setHistory(response.workflows))
      .catch(() => undefined)
  }, [scope?.projectId])

  useEffect(() => {
    if (edits.draftKey !== draftKey) return
    window.localStorage.setItem(draftKey, serializeDraft(state))
  }, [edits.draftKey, draftKey, state])

  useEffect(() => {
    // Changing the saved revision does not change the local draft or its undo history.
    if (!assemblyIndex || edits.draftKey === draftKey) return
    const stored = window.localStorage.getItem(draftKey)
      ?? (scopeKey === 'default:' ? window.localStorage.getItem(DRAFT_STORAGE_KEY) : null)
    let draft = parseDraft(stored, assemblyIndex)
    if (!draft && initialSnapshot) {
      try {
        draft = restoreSnapshot(initialSnapshot, assemblyIndex)
      } catch {
        // 落回标准图, 与无草稿时一致.
      }
    }
    dispatchEdit({ type: 'reset', draftKey, state: draft ?? starterState(assemblyIndex) })
    drag.current = null
    setDragPreview(null)
    setLink(null)
    setNodeMenu(null)
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setServerIssues(null)
  }, [assemblyIndex, draftKey, edits.draftKey, initialSnapshot, scopeKey])

  const stepIndex = useMemo(() => assemblyIndex && indexStepCatalog(assemblyIndex), [assemblyIndex])
  const index = layer === 'step' ? stepIndex : assemblyIndex
  const committedGraph = layer === 'step' ? state.stepGraph ?? EMPTY_GRAPH : state
  const graph = dragPreview ? positionNode(committedGraph, dragPreview.id, dragPreview.position) : committedGraph

  const cancelDrag = useCallback(() => {
    drag.current = null
    setDragPreview(null)
  }, [])

  const switchLayer = useCallback((next: GraphLayer) => {
    setLayer(next)
    libraryDrag.current = null
    setCanvasDropActive(false)
    setNodeMenu(null)
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setQuery('')
    setLink(null)
    cancelDrag()
  }, [cancelDrag])

  const localIssues = useMemo(() => assemblyIndex ? validateLocally(state, assemblyIndex) : [], [assemblyIndex, state])
  const issues = serverIssues ?? localIssues
  const { errors, warnings } = issuesBySeverity(issues)
  const flagged = nodesWithIssues(errors.filter((issue) => issue.path?.split("/")[0] === "step_graph" ? layer === "step" : layer === "assembly"))
  const selectedNode = graph.nodes.find((node) => node.id === selectedNodeId) ?? null
  const menuNode = nodeMenu && graph.nodes.find((node) => node.id === nodeMenu.nodeId)
  const menuEdgeCount = menuNode ? graph.edges.filter((edge) => edge.from.node === menuNode.id || edge.to.node === menuNode.id).length : 0
  const linkedCount = graph.edges.length

  const update = useCallback((updater: (current: EditorState) => EditorState) => {
    dispatchEdit({ type: 'edit', draftKey, update: updater })
    setServerIssues(null)
  }, [draftKey])

  const updateGraph = useCallback((updater: (current: Graph) => Graph) => {
    update((current) => {
      const previous = layer === 'step' ? current.stepGraph ?? EMPTY_GRAPH : current
      const next = updater(previous)
      if (next === previous) return current
      return layer === 'step'
        ? { ...current, stepGraph: next, executionProfile: 'dag-runtime' }
        : { ...current, nodes: next.nodes, edges: next.edges }
    })
  }, [layer, update])

  const canUndo = edits.draftKey === draftKey && edits.past.length > 0
  const canRedo = edits.draftKey === draftKey && edits.future.length > 0
  const changeHistory = (type: 'undo' | 'redo') => {
    if (type === 'undo' ? !canUndo : !canRedo) return
    cancelDrag()
    setLink(null)
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setServerIssues(null)
    dispatchEdit({ type, draftKey })
  }

  const addNode = useCallback(
    (kind: string, position?: WorkflowNode['position']) => {
      if (!index) return
      const kindSpec = kindOf(index, kind)
      if (!kindSpec) return
      const target = kind === 'callback'
        ? kindSpec.targets.find((option) => !componentInfo.some(
          (entry) => entry.kind === kind && entry.target === option.target && !entry.available,
        ))
        : kindSpec.targets[0]
      if (!target) {
        if (kind === 'callback') onNotice(l('No usable training callback in this Python environment', '当前 Python 环境没有可用的训练回调'))
        return
      }
      const node: WorkflowNode = {
        id: newNodeId(kind),
        kind,
        target: target.target,
        params: defaultParams(target),
        position: position ?? nextFreePosition(graph.nodes),
        metadata: { label: target.label },
        type: canonicalType(kind, index ?? undefined),
        version: 1,
        fields: Object.fromEntries(Object.entries(defaultParams(target)).map(([name, value]) => [name, { source: 'literal', value }])),
        mode: 'active',
      }
      updateGraph((current) => ({ ...current, nodes: [...current.nodes, node] }))
      setSelectedNodeId(node.id)
      setSelectedEdgeId(null)
      if (!position) setPanel('settings')
      onNotice(l(`Added ${target.label} node`, `已添加 ${target.label} 节点`))
    },
    [index, onNotice, graph.nodes, updateGraph, componentInfo],
  )

  const deleteNode = useCallback(
    (id: string) => {
      updateGraph((current) => ({
        ...current,
        nodes: current.nodes.filter((node) => node.id !== id),
        edges: current.edges.filter((edge) => edge.from.node !== id && edge.to.node !== id),
      }))
      setSelectedNodeId(null)
      onNotice(l('Node deleted; related edges were removed', '节点已删除, 相关连线已清理'))
    },
    [onNotice, updateGraph],
  )

  const duplicateNode = useCallback(
    (id: string) => {
      const source = graph.nodes.find((node) => node.id === id)
      if (!source) return
      const copy: WorkflowNode = {
        ...source,
        id: newNodeId(source.kind),
        params: { ...source.params },
        position: { x: source.position.x + 24, y: source.position.y + 24 },
        metadata: source.metadata ? { ...source.metadata } : undefined,
        fields: source.fields ? { ...source.fields } : undefined,
      }
      updateGraph((current) => ({ ...current, nodes: [...current.nodes, copy] }))
      setSelectedNodeId(copy.id)
      onNotice(l('Node duplicated with its parameters', '节点已复制, 参数一并复制'))
    },
    [onNotice, graph.nodes, updateGraph],
  )

  const patchNode = useCallback(
    (id: string, patch: Partial<WorkflowNode>) => {
      updateGraph((current) => ({
        ...current,
        nodes: current.nodes.map((node) => (node.id === id ? { ...node, ...patch } : node)),
      }))
    },
    [updateGraph],
  )

  const setParam = useCallback(
    (id: string, name: string, value: JsonValue) => {
      updateGraph((current) => ({
        ...current,
        nodes: current.nodes.map((node) =>
          node.id === id ? {
            ...node,
            params: changedParams(node, name, value),
            fields: { ...(node.fields ?? {}), [name]: { source: 'literal', value } },
          } : node,
        ),
      }))
    },
    [updateGraph],
  )

  const deleteEdge = useCallback(
    (id: string) => {
      updateGraph((current) => ({ ...current, edges: current.edges.filter((edge) => edge.id !== id) }))
      setSelectedEdgeId(null)
      onNotice(l('Edge deleted', '连线已删除'))
    },
    [onNotice, updateGraph],
  )

  const connect = useCallback(
    (from: { node: string; port: string }, to: { node: string; port: string }) => {
      if (!index) return
      if (from.node === to.node) {
        onNotice(l('A node cannot connect to itself', '不能连接节点自身'))
        return
      }
      const source = graph.nodes.find((node) => node.id === from.node)
      const target = graph.nodes.find((node) => node.id === to.node)
      if (!source || !target) return
      const sourcePort = outputPorts(index, source.kind).find((port) => port.name === from.port)
      const targetPort = inputPorts(index, target.kind).find((port) => port.name === to.port)
      if (!sourcePort || !targetPort) return
      if (!typesCompatible(sourcePort.type, targetPort.type)) {
        onNotice(l(`Incompatible port types: ${sourcePort.type} cannot connect to ${targetPort.type}`, `端口类型不兼容: ${sourcePort.type} 不能连到 ${targetPort.type}`))
        return
      }
      if (target.kind === 'callback' && (source.kind !== 'trainer' || from.port !== 'run')) {
        onNotice(l('A training callback must connect directly to the trainer run output', '训练回调必须直接连接训练循环的 run 输出'))
        return
      }
      const occupied = graph.edges.find(
        (edge) => edge.to.node === to.node && edge.to.port === to.port,
      )
      if (occupied && !targetPort.multi) {
        onNotice(l(`Input port ${targetPort.name} already has a source; disconnect it first`, `输入端口 ${targetPort.name} 已有来源, 请先断开`))
        return
      }
      const duplicate = graph.edges.some(
        (edge) =>
          edge.from.node === from.node &&
          edge.from.port === from.port &&
          edge.to.node === to.node &&
          edge.to.port === to.port,
      )
      if (duplicate) return
      const edge = { id: newEdgeId(), from, to }
      updateGraph((current) => ({
        ...current,
        edges: [...current.edges, edge],
      }))
    },
    [index, onNotice, graph.edges, graph.nodes, updateGraph],
  )

  const autoLayout = useCallback(() => {
    if (!index) return
    cancelDrag()
    setLink(null)
    updateGraph((current) => layoutGraph(current, {
      padding: CANVAS_PADDING,
      columnWidth: NODE_WIDTH + 90,
      rowHeight: (node) => Math.max(150, nodeHeight(index, node.kind) + 30),
      rank: layer === 'assembly' ? (node) => ASSEMBLY_LAYOUT_ORDER.get(node.kind) ?? ASSEMBLY_LAYOUT_ORDER.size : undefined,
    }))
  }, [cancelDrag, index, layer, updateGraph])

  const clearCanvas = useCallback(() => {
    cancelDrag()
    setLink(null)
    updateGraph((current) => current.nodes.length || current.edges.length ? EMPTY_GRAPH : current)
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setPreflightOpen(true)
    onNotice(l('Canvas cleared', '画布已清空'))
  }, [cancelDrag, onNotice, updateGraph])

  const loadStarter = useCallback(() => {
    if (!assemblyIndex) return
    cancelDrag()
    setLink(null)
    if (layer === 'step' && stepIndex) {
      const stepGraph = starterStepGraph(stepIndex, state)
      updateGraph(() => stepGraph)
    } else {
      update(() => starterState(assemblyIndex))
    }
    setSelectedNodeId(null)
    setSelectedEdgeId(null)
    setServerIssues(null)
    onNotice(layer === 'step' ? l('Inserted classification training step', '已插入分类训练步') : l('Inserted standard training graph', '已插入标准训练图'))
  }, [assemblyIndex, cancelDrag, layer, stepIndex, state, update, updateGraph, onNotice])

  const loadSavedWorkflow = useCallback(
    async (id: string) => {
      if (!assemblyIndex) return
      try {
        const record = await api.workflow(id, scope?.projectId)
        if (!record.snapshot) {
          onNotice(l('This workflow record has no snapshot', '该 workflow 记录没有快照内容'))
          return
        }
        const restored = restoreSnapshot(record.snapshot, assemblyIndex)
        update(() => restored)
        switchLayer('assembly')
        onNotice(l(`Loaded workflow ${record.name}`, `已载入 workflow ${record.name}`))
      } catch (error) {
        onNotice(error instanceof Error ? error.message : l('Failed to load workflow', '载入 workflow 失败'))
      }
    },
    [assemblyIndex, onNotice, scope?.projectId, switchLayer, update],
  )

  const persistExperiment = useCallback(async (snapshot: WorkflowSnapshot) => {
    if (!scope?.experimentId) throw new Error(l('No experiment selected', '未选择实验'))
    const saved = await api.updateExperiment(scope.experimentId, scope.projectId, {
      expected_revision: revisionRef.current,
      workflow: snapshot,
    })
    revisionRef.current = saved.revision
    onExperimentSaved?.(saved)
    return saved
  }, [onExperimentSaved, scope?.experimentId, scope?.projectId])

  const saveExperiment = useCallback(async () => {
    if (!index || !scope?.experimentId) return
    setSaving(true)
    try {
      const saved = await persistExperiment(toSnapshot(state, index))
      onNotice(l(`Experiment saved as revision ${saved.revision}`, `实验已保存为修订 ${saved.revision}`))
      setPhase('draft')
    } catch (error) {
      if (error instanceof WorkflowRequestError) setServerIssues(error.issues)
      onNotice(error instanceof Error ? error.message : l('Failed to save experiment', '保存实验失败'))
    } finally {
      setSaving(false)
    }
  }, [index, onNotice, persistExperiment, scope?.experimentId, state])

  const checkAndQueue = useCallback(async () => {
    if (!index) return
    setPreflightOpen(true)
    setPhase('checking')
    const snapshot = toSnapshot(state, index)
    try {
      const validated = await api.validateWorkflow(snapshot, scope?.projectId)
      if (!validated.valid) {
        setServerIssues(validated.issues)
        setPhase('failed')
        onNotice(l('Preflight failed; resolve blocking errors first', '预检未通过, 请先处理阻断错误'))
        return
      }
      setServerIssues(validated.issues)
      const run = scope?.experimentId
        ? await (async () => {
          const saved = await persistExperiment(snapshot)
          if (!saved.workflow_id) throw new Error(l('The experiment has no workflow snapshot after saving', '实验保存后没有工作流快照'))
          return api.submitExperimentRun(scope.experimentId!, scope.projectId, {
            name: snapshot.name,
            launcher: state.settings.launcher ?? 'none',
            accelerator: state.settings.accelerator ?? ((state.settings.devices?.length ?? 0) > 0 ? 'cuda' : 'cpu'),
            devices: state.settings.devices ?? [],
          })
        })()
        : await (async () => {
          const record = await api.createWorkflow(snapshot, scope?.projectId)
          setHistory((current) => [record, ...current].slice(0, 50))
          return api.submitWorkflow(record.id, {
            name: snapshot.name,
            launcher: state.settings.launcher ?? 'none',
            accelerator: state.settings.accelerator ?? ((state.settings.devices?.length ?? 0) > 0 ? 'cuda' : 'cpu'),
            devices: state.settings.devices ?? [],
          }, scope?.projectId)
        })()
      setPhase('queued')
      onQueued(run)
      onNotice(l('Workflow passed preflight and was queued for training', '工作流已通过预检并加入训练队列'))
    } catch (error) {
      setPhase('failed')
      if (error instanceof WorkflowRequestError) {
        setServerIssues(error.issues)
      }
      onNotice(error instanceof Error ? error.message : l('Failed to queue workflow', '工作流加入队列失败'))
    }
  }, [index, onNotice, onQueued, persistExperiment, scope?.experimentId, scope?.projectId, state])

  const openNodeMenu = (nodeId: string, trigger: HTMLElement, x: number, y: number) => {
    cancelDrag()
    setLink(null)
    setSelectedNodeId(nodeId)
    setSelectedEdgeId(null)
    setNodeMenu({ nodeId, trigger, x, y })
  }

  const closeNodeMenu = (restoreFocus = false) => {
    if (restoreFocus) nodeMenu?.trigger.focus({ preventScroll: true })
    setNodeMenu(null)
  }

  useLayoutEffect(() => {
    const menu = menuRef.current
    if (!nodeMenu || !menu) return
    const margin = 8
    menu.style.left = `${Math.max(margin, Math.min(nodeMenu.x, document.documentElement.clientWidth - menu.offsetWidth - margin))}px`
    menu.style.top = `${Math.max(margin, Math.min(nodeMenu.y, document.documentElement.clientHeight - menu.offsetHeight - margin))}px`
    menu.querySelector('button')?.focus({ preventScroll: true })
  }, [nodeMenu])

  useEffect(() => {
    if (!nodeMenu) return
    const dismiss = () => setNodeMenu(null)
    const outside = (event: PointerEvent) => {
      if (event.target instanceof Node && !menuRef.current?.contains(event.target)) dismiss()
    }
    const onScroll = (event: Event) => {
      if (event.target instanceof Node && !menuRef.current?.contains(event.target)) dismiss()
    }
    window.addEventListener('pointerdown', outside, true)
    window.addEventListener('scroll', onScroll, true)
    window.addEventListener('resize', dismiss)
    window.addEventListener('blur', dismiss)
    return () => {
      window.removeEventListener('pointerdown', outside, true)
      window.removeEventListener('scroll', onScroll, true)
      window.removeEventListener('resize', dismiss)
      window.removeEventListener('blur', dismiss)
    }
  }, [nodeMenu])

  const onEditorKeyDown = (event: KeyboardEvent) => {
    if (nodeMenu || preservesNativeKeys(event)) return
    if ((event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === 'z') {
      event.preventDefault()
      changeHistory(event.shiftKey ? 'redo' : 'undo')
      return
    }
    if (event.key === 'Escape') {
      if (drag.current || link) event.preventDefault()
      cancelDrag()
      setLink(null)
      return
    }
    if (event.key !== 'Delete' && event.key !== 'Backspace') return
    if (selectedNode) {
      event.preventDefault()
      cancelDrag()
      deleteNode(selectedNode.id)
    } else if (selectedEdgeId && graph.edges.some((edge) => edge.id === selectedEdgeId)) {
      event.preventDefault()
      deleteEdge(selectedEdgeId)
    }
  }

  const onNodePointerDown = (event: PointerEvent, node: WorkflowNode) => {
    if (event.button !== 0 || drag.current) return
    const target = event.target as HTMLElement
    if (target.closest('button, input, select, [data-port]')) return
    const canvas = canvasRef.current
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    drag.current = {
      id: node.id,
      pointerId: event.pointerId,
      originX: event.clientX - rect.left,
      originY: event.clientY - rect.top,
      position: node.position,
    }
    setSelectedNodeId(node.id)
    setSelectedEdgeId(null)
    setLink(null)
    event.preventDefault()
    canvas.focus({ preventScroll: true })
    ;(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId)
  }

  const dragPosition = (event: PointerEvent, current: DragState, canvas: HTMLDivElement): NodePosition => {
    const rect = canvas.getBoundingClientRect()
    const dx = event.clientX - rect.left - current.originX
    const dy = event.clientY - rect.top - current.originY
    if (!dx && !dy) return current.position
    return {
      x: Math.max(0, current.position.x + dx),
      y: Math.max(0, current.position.y + dy),
    }
  }

  const onCanvasPointerMove = (event: PointerEvent) => {
    const current = drag.current
    const canvas = canvasRef.current
    if (current) {
      if (event.pointerId === current.pointerId && canvas) {
        setDragPreview({ id: current.id, position: dragPosition(event, current, canvas) })
      }
      return
    }
    if (link && canvas) {
      const rect = canvas.getBoundingClientRect()
      setLink({ ...link, x: event.clientX - rect.left, y: event.clientY - rect.top })
    }
  }

  const onCanvasPointerUp = (event: PointerEvent) => {
    const current = drag.current
    if (current) {
      if (event.pointerId !== current.pointerId) return
      const canvas = canvasRef.current
      cancelDrag()
      if (canvas) {
        const position = dragPosition(event, current, canvas)
        updateGraph((currentGraph) => positionNode(currentGraph, current.id, position))
      }
      return
    }
    if (!link) return
    const pending = link
    setLink(null)
    const element = document.elementFromPoint(event.clientX, event.clientY) as HTMLElement | null
    let portElement = element?.closest('[data-port-direction="in"]') as HTMLElement | null
    if (!portElement) {
      // 端口名称与整行都是可接受的落点, 不要求精确命中 11px 圆点.
      const row = element?.closest('.workflow-port-row.in')
      portElement = row?.querySelector<HTMLElement>('[data-port-direction="in"]') ?? null
    }
    const canvas = canvasRef.current
    if (!portElement && canvas) {
      // 就近吸附: 释放点距输入端口圆心 24px 内视为命中.
      let best: HTMLElement | null = null
      let bestDistance = 24
      for (const candidate of Array.from(canvas.querySelectorAll<HTMLElement>('[data-port-direction="in"]'))) {
        const rect = candidate.getBoundingClientRect()
        const distance = Math.hypot(
          event.clientX - (rect.left + rect.width / 2),
          event.clientY - (rect.top + rect.height / 2),
        )
        if (distance <= bestDistance) {
          best = candidate
          bestDistance = distance
        }
      }
      portElement = best
    }
    if (!portElement) {
      // 在源端口上原地点击不算拖拽失败, 静默取消.
      const sourcePort = canvas?.querySelector<HTMLElement>(
        `[data-node="${pending.node}"][data-port-direction="out"][data-port="${pending.port}"]`,
      )
      const sourceRect = sourcePort?.getBoundingClientRect()
      const onSource = sourceRect
        && event.clientX >= sourceRect.left - 8 && event.clientX <= sourceRect.right + 8
        && event.clientY >= sourceRect.top - 8 && event.clientY <= sourceRect.bottom + 8
      if (!onSource) onNotice(l('Not connected: drag the edge to a target input port dot or label', '未连接: 请把连线拖到目标输入端口圆点或端口名称上'))
      return
    }
    const node = portElement.dataset.node
    const port = portElement.dataset.port
    if (!node || !port) return
    connect({ node: pending.node, port: pending.port }, { node, port })
  }

  // 释放可能发生在画布外 (侧栏, 导航, 甚至视口外). 用 window 监听保证
  // 任何位置的 pointerup 都能结束节点拖动或待连接状态.
  const pointerReleaseRef = useRef(onCanvasPointerUp)
  pointerReleaseRef.current = onCanvasPointerUp
  useEffect(() => {
    const release = (event: PointerEvent) => pointerReleaseRef.current(event)
    const cancel = (event: PointerEvent) => {
      if (drag.current?.pointerId === event.pointerId) cancelDrag()
    }
    window.addEventListener('pointerup', release)
    window.addEventListener('pointercancel', cancel)
    window.addEventListener('blur', cancelDrag)
    return () => {
      window.removeEventListener('pointerup', release)
      window.removeEventListener('pointercancel', cancel)
      window.removeEventListener('blur', cancelDrag)
    }
  }, [cancelDrag])

  const startLink = (event: PointerEvent, node: WorkflowNode, port: string) => {
    event.stopPropagation()
    if (event.button !== 0) return
    const canvas = canvasRef.current
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    setLink({
      node: node.id,
      port,
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
    })
  }

  const canvasSize = useMemo(() => {
    const maxX = graph.nodes.reduce((value, node) => Math.max(value, node.position.x), 0)
    const maxY = graph.nodes.reduce(
      (value, node) => Math.max(value, node.position.y + (index ? nodeHeight(index, node.kind) : 120)),
      0,
    )
    return {
      width: Math.max(1180, maxX + NODE_WIDTH + CANVAS_PADDING),
      height: Math.max(560, maxY + CANVAS_PADDING),
    }
  }, [index, graph.nodes])

  if (catalogError) {
    return (
      <section className="workflow-editor">
        <div className="workflow-stage">
          <div className="workflow-preflight error">
            <AlertCircle size={14} />
            <b>{l('Node catalog unavailable', '节点目录不可用')}</b>
            <span>{catalogError}</span>
          </div>
          <div className="workflow-empty">
            <div className="workflow-empty-mark">
              <AlertCircle size={22} />
            </div>
            <strong>{l('Cannot edit workflow', '无法编辑工作流')}</strong>
            <p>{l('The node catalog comes from xdl/workflow/node_catalog.json. Check that the dashboard backend loaded it correctly.', '节点目录来自 xdl/workflow/node_catalog.json, 请确认 dashboard 后端已正确加载。')}</p>
          </div>
        </div>
      </section>
    )
  }

  if (!index || edits.draftKey !== draftKey) {
    return (
      <section className="workflow-editor">
        <div className="workflow-stage">
          <div className="workflow-preflight">
            <CircleDot size={14} />
            <b>{l('Loading node catalog…', '加载节点目录…')}</b>
          </div>
        </div>
      </section>
    )
  }

  const visibleKinds = index.catalog.kinds.filter((kind) =>
    `${kind.label} ${kind.summary} ${kind.kind}`.toLowerCase().includes(query.toLowerCase()),
  )
  const starterLabel = layer === 'step' ? l('Insert classification training step', '插入分类训练步') : l('Insert standard training graph', '插入标准训练图')
  const groups = Array.from(new Set(index.catalog.kinds.map((kind) => kind.group)))
  const phaseLabels: Record<Phase, string> = {
    draft: l('Draft', '草稿'),
    checking: l('Checking', '预检中'),
    queued: l('Queued', '已排队'),
    failed: l('Preflight failed', '预检失败'),
  }

  return (
    <section className="workflow-editor" onKeyDown={onEditorKeyDown}>
      <aside className="workflow-sidebar">
        <div className="workflow-sidebar-head">
          <div>
            <h2>{l('Workflow builder', '工作流构建器')}</h2>
            <small>
              {graph.nodes.length
                ? `${graph.nodes.length} nodes · ${linkedCount} edges`
                : l('empty canvas', '空白画布')}
            </small>
          </div>
          <button className="workflow-clear" type="button" onClick={clearCanvas}>
            {l('Clear', '清空')}
          </button>
        </div>
        <div className="workflow-tabs" role="group" aria-label={l('Canvas layer', '画布层')}>
          <button type="button" aria-pressed={layer === 'assembly'} onClick={() => switchLayer('assembly')}>
            {l('Assembly graph', '装配图')}
          </button>
          <button type="button" aria-pressed={layer === 'step'} onClick={() => switchLayer('step')}
            disabled={!stepIndex?.kindNames.length}>
            {l('Training step', '训练步')}{state.stepGraph ? ` · ${state.stepGraph.nodes.length}` : ''}
          </button>
        </div>
        <div className="workflow-tabs">
          <button type="button" aria-pressed={panel === 'library'} onClick={() => setPanel('library')}>
            {l('Node library', '节点库')}
          </button>
          <button type="button" aria-pressed={panel === 'settings'} onClick={() => setPanel('settings')}>
            {l('Workflow settings', '流程设置')}
          </button>
        </div>
        {panel === 'library' ? (
          <>
            <label className="workflow-search">
              <Search size={14} />
              <input
                placeholder={l('Search node types', '搜索节点类型')}
                value={query}
                onInput={(event) => setQuery((event.currentTarget as HTMLInputElement).value)}
              />
            </label>
            {groups.map((group) => {
              const items = visibleKinds.filter((kind) => kind.group === group)
              if (!items.length) return null
              return (
                <section className="workflow-library-group" key={group}>
                  <span>{group}</span>
                  {items.map((kind) => (
                    <button
                      className="workflow-library-item"
                      type="button"
                      key={kind.kind}
                      style={{ '--node-color': kindColor(kind.kind) } as Record<string, string>}
                      title={`${kind.summary} (${kind.profiles.join(' / ')})`}
                      draggable={Boolean(kind.targets.length)}
                      onDragStart={(event) => {
                        if (!event.dataTransfer) return
                        event.dataTransfer.effectAllowed = 'copy'
                        event.dataTransfer.setData(NODE_DRAG_TYPE, kind.kind)
                        libraryDrag.current = { kind: kind.kind, layer }
                      }}
                      onDragEnd={() => {
                        libraryDrag.current = null
                        setCanvasDropActive(false)
                      }}
                      onClick={() => addNode(kind.kind)}
                    >
                      <i>{kindIcon(kind.kind)}</i>
                      <span>
                        <b>{kind.label}</b>
                        <small>{kind.summary}</small>
                      </span>
                      <Plus size={14} />
                    </button>
                  ))}
                </section>
              )
            })}
            <button className="workflow-library-action" type="button" onClick={loadStarter}>
              <WandSparkles size={14} /> {starterLabel}
            </button>
            <p className="workflow-hint">
              {l('Click or drag to add a node to the canvas, drag nodes to rearrange them. Drag from an output port on the right to a target input port to connect; click an edge to delete it.', '点击或拖到画布添加节点, 拖动已有节点重新排布。从右侧输出端口拖到目标输入端口即可连线, 点击连线可删除。')}
            </p>
          </>
        ) : (
          <WorkflowSettings
            state={state}
            history={history}
            gpus={gpus}
            onPatch={(patch) => update((current) => ({ ...current, ...patch }))}
            onLoad={loadSavedWorkflow}
          />
        )}
      </aside>

      <main className="workflow-stage">
        <header className="workflow-toolbar">
          <div className="workflow-title">
            <input
              value={state.name}
              aria-label={l('Pipeline name', '流水线名称')}
              onInput={(event) => {
                const name = event.currentTarget.value
                update((current) => name === current.name ? current : { ...current, name })
              }}
            />
            <small>
              {phaseLabels[phase]} · {state.executionProfile}
            </small>
          </div>
          <div className="workflow-state-pills">
            <span>PROFILE</span>
            <button
              type="button"
              aria-pressed={state.executionProfile === 'schema-v1'}
              disabled={Boolean(state.stepGraph)}
              onClick={() => update((current) => current.executionProfile === 'schema-v1' ? current : { ...current, executionProfile: 'schema-v1' })}
            >
              schema-v1
            </button>
            <button
              type="button"
              aria-pressed={state.executionProfile === 'dag-runtime'}
              onClick={() => update((current) => current.executionProfile === 'dag-runtime' ? current : { ...current, executionProfile: 'dag-runtime' })}
            >
              dag-runtime
            </button>
          </div>
          <button className="button subtle" type="button" disabled={!canUndo} onClick={() => changeHistory('undo')}
            aria-label={l('Undo', '撤销')} title={l('Undo (Ctrl/Cmd+Z)', '撤销 (Ctrl/Cmd+Z)')}>
            <Undo2 size={14} />
          </button>
          <button className="button subtle" type="button" disabled={!canRedo} onClick={() => changeHistory('redo')}
            aria-label={l('Redo', '重做')} title={l('Redo (Ctrl/Cmd+Shift+Z)', '重做 (Ctrl/Cmd+Shift+Z)')}>
            <Redo2 size={14} />
          </button>
          <button className="button subtle" type="button" onClick={autoLayout} disabled={!graph.nodes.length}
            aria-description={l('Rearrange this graph. You can undo this in one step.', '重新排布当前图, 可一步撤销。')}
            title={l('Rearrange this graph. You can undo this in one step.', '重新排布当前图, 可一步撤销。')}>
            <WandSparkles size={14} /> {l('Auto layout', '自动排布')}
          </button>
          <button
            className="button subtle"
            type="button"
            onClick={() => setPreflightOpen((value) => !value)}
          >
            <AlertCircle size={14} /> {l('Preflight', '预检')} {issues.length || <Check size={13} />}
          </button>
          {scope?.experimentId && (
            <button className="button subtle" type="button" disabled={saving} onClick={() => void saveExperiment()}>
              <Save size={14} /> {saving ? l('Saving…', '保存中…') : l('Save experiment', '保存实验')}
            </button>
          )}
          <button
            className="button primary"
            type="button"
            disabled={phase === 'checking'}
            onClick={() => void checkAndQueue()}
          >
            <Play size={14} /> {phase === 'checking' ? l('Checking…', '预检中…') : l('Validate and queue', '校验并排队')}
          </button>
        </header>

        <div
          className={`workflow-preflight ${errors.length ? 'error' : warnings.length ? 'warn' : 'ok'}`}
        >
          <span>PREFLIGHT</span>
          <b>
            {errors.length
              ? l(`${errors.length} errors`, `${errors.length} 个错误`)
              : warnings.length
                ? l(`${warnings.length} warnings`, `${warnings.length} 个提醒`)
                : l('All passed', '全部通过')}
          </b>
          <span>·</span>
          <span>
            {graph.nodes.length ? l(`${graph.nodes.length} nodes / ${linkedCount} edges`, `${graph.nodes.length} 个节点 / ${linkedCount} 条连线`) : l('Not built yet', '尚未开始搭建')}
          </span>
          <button type="button" onClick={() => setPreflightOpen((value) => !value)}>
            {preflightOpen ? l('Hide details', '收起详情') : l('View details', '查看详情')}
          </button>
        </div>

        {preflightOpen && (
          <div className="workflow-preflight-panel">
            {issues.length ? (
              issues.map((item, position) => (
                <button
                  className={`workflow-issue ${item.level}`}
                  type="button"
                  key={`${item.code}-${item.path ?? position}-${position}`}
                  onClick={() => {
                    const next = item.path?.split('/')[0] === 'step_graph' ? 'step' : 'assembly'
                    if (next !== layer) switchLayer(next)
                    if (item.node_id) {
                      setSelectedNodeId(item.node_id)
                      setSelectedEdgeId(null)
                    } else if (item.edge_id) {
                      setSelectedNodeId(null)
                      setSelectedEdgeId(item.edge_id)
                    }
                  }}
                >
                  <i>{item.level === 'error' ? '!' : 'i'}</i>
                  <span>{item.message}</span>
                  {item.path && <em>{item.path}</em>}
                </button>
              ))
            ) : (
              <div className="workflow-issue ok">
                <i>✓</i>
                <span>{l('Structure and semantic preflight passed; ready to queue for training.', '结构与语义预检通过, 可以加入训练队列。')}</span>
              </div>
            )}
          </div>
        )}

        {layer === 'step' && state.stepGraph && (
          <div className="workflow-preflight">
            <span>{l('Training and validation share this compute graph', '训练与验证复用此计算图')}</span>
            <button type="button" onClick={() => {
              update((current) => ({ ...current, stepGraph: undefined }))
              switchLayer('assembly')
            }}>{l('Disable training step graph', '停用训练步图')}</button>
          </div>
        )}
        <div className="workflow-main">
          <section className="workflow-canvas-panel">
            <div className="workflow-canvas-head">
              <div>
                <h3>{layer === 'step' ? l('Training step · runs every batch', '训练步 · 每批执行') : l('Assembly graph · built before running', '装配图 · 运行前构建')}</h3>
                <span>
                  {graph.nodes.length} nodes · {linkedCount} edges · {state.executionProfile}
                  {layer === 'assembly' && l(' · arrows show component assembly dependencies', ' · 箭头表示组件装配依赖')}
                </span>
              </div>
              <span className="workflow-zoom">{l('Drag ports to connect / Delete to remove', '拖端口连线 / Delete 删除')}</span>
            </div>
            <div
              className={`workflow-canvas-scroll${canvasDropActive ? ' drop-active' : ''}`}
              onDragOver={(event) => {
                if (libraryDrag.current?.layer !== layer || !event.dataTransfer?.types.includes(NODE_DRAG_TYPE)) return
                event.preventDefault()
                event.dataTransfer.dropEffect = 'copy'
                setCanvasDropActive(true)
              }}
              onDragLeave={(event) => {
                const next = event.relatedTarget
                if (next instanceof Node && event.currentTarget.contains(next)) return
                setCanvasDropActive(false)
              }}
              onDrop={(event) => {
                const pending = libraryDrag.current
                const canvas = canvasRef.current
                if (!canvas || !pending || pending.layer !== layer || event.dataTransfer?.getData(NODE_DRAG_TYPE) !== pending.kind) return
                event.preventDefault()
                libraryDrag.current = null
                setCanvasDropActive(false)
                const bounds = canvas.getBoundingClientRect()
                addNode(pending.kind, {
                  x: Math.max(0, Math.round(event.clientX - bounds.left)),
                  y: Math.max(0, Math.round(event.clientY - bounds.top)),
                })
              }}
            >
              <div
                className={`workflow-canvas ${graph.nodes.length ? '' : 'empty'}`}
                ref={canvasRef}
                tabIndex={0}
                style={{ width: canvasSize.width, height: canvasSize.height }}
                onPointerMove={onCanvasPointerMove}
                onLostPointerCapture={(event) => {
                  if (drag.current?.pointerId === event.pointerId) cancelDrag()
                }}
              >
                <svg className="workflow-links" width={canvasSize.width} height={canvasSize.height}>
                  <defs>
                    <marker
                      id="workflow-arrow"
                      viewBox="0 0 8 8"
                      refX="7"
                      refY="4"
                      markerWidth="6"
                      markerHeight="6"
                      orient="auto"
                    >
                      <path d="M0 0 L8 4 L0 8 z" fill="var(--wf-link)" />
                    </marker>
                  </defs>
                  {graph.edges.map((edge) => {
                    const source = graph.nodes.find((node) => node.id === edge.from.node)
                    const target = graph.nodes.find((node) => node.id === edge.to.node)
                    if (!source || !target) return null
                    const sourcePorts = outputPorts(index, source.kind)
                    const targetPorts = inputPorts(index, target.kind)
                    const y1 = source.position.y + portOffset(sourcePorts, edge.from.port)
                    const y2 = target.position.y + portOffset(targetPorts, edge.to.port)
                    const x1 = source.position.x + NODE_WIDTH
                    const x2 = target.position.x
                    const curve = Math.max(40, Math.abs(x2 - x1) * 0.4)
                    const selected = selectedEdgeId === edge.id
                    return (
                      <g key={edge.id}>
                        <path
                          className="workflow-link-hit"
                          d={`M${x1} ${y1} C${x1 + curve} ${y1}, ${x2 - curve} ${y2}, ${x2} ${y2}`}
                          onClick={() => deleteEdge(edge.id)}
                        >
                          <title>{`${edge.from.node}.${edge.from.port} → ${edge.to.node}.${edge.to.port} ${l('(click to delete)', '(点击删除)')}`}</title>
                        </path>
                        <path
                          className={`workflow-link ${selected ? 'selected' : ''}`}
                          d={`M${x1} ${y1} C${x1 + curve} ${y1}, ${x2 - curve} ${y2}, ${x2} ${y2}`}
                        />
                      </g>
                    )
                  })}
                  {link && (
                    <path
                      className="workflow-link pending"
                      d={(() => {
                        const source = graph.nodes.find((node) => node.id === link.node)
                        if (!source) return ''
                        const sourcePorts = outputPorts(index, source.kind)
                        const x1 = source.position.x + NODE_WIDTH
                        const y1 = source.position.y + portOffset(sourcePorts, link.port)
                        const curve = Math.max(40, Math.abs(link.x - x1) * 0.4)
                        return `M${x1} ${y1} C${x1 + curve} ${y1}, ${link.x - curve} ${link.y}, ${link.x} ${link.y}`
                      })()}
                    />
                  )}
                </svg>

                {graph.nodes.map((node) => {
                  const kindSpec = kindOf(index, node.kind)
                  if (!kindSpec) return null
                  const color = kindColor(node.kind)
                   const flaggedNode = flagged.has(node.id)
                   const runtimeState = nodeRuntimeState(node, graph, flagged)
                  return (
                    <article
                      key={node.id}
                       className={`workflow-node ${selectedNodeId === node.id ? 'selected' : ''} ${flaggedNode ? 'invalid' : ''} state-${runtimeState}`}
                      style={{
                        left: node.position.x,
                        top: node.position.y,
                        width: NODE_WIDTH,
                        height: nodeHeight(index, node.kind),
                        '--node-color': color,
                      } as Record<string, string | number>}
                      onContextMenu={(event) => {
                        event.preventDefault()
                        const trigger = event.currentTarget.querySelector<HTMLButtonElement>('.workflow-node-actions')
                        if (trigger) openNodeMenu(node.id, trigger, event.clientX, event.clientY)
                      }}
                      onClick={() => {
                        setSelectedNodeId(node.id)
                        setSelectedEdgeId(null)
                      }}
                      onPointerDown={(event) =>
                        onNodePointerDown(event as unknown as PointerEvent, node)
                      }
                    >
                      <div className="workflow-node-head">
                        <span className="workflow-node-icon">{kindIcon(node.kind)}</span>
                        <span>{kindSpec.label}</span>
                        <button
                          className="workflow-node-actions"
                          type="button"
                          aria-label={l(`${nodeLabel(node, index)} actions`, `${nodeLabel(node, index)}的操作`)}
                          aria-haspopup="menu"
                          aria-expanded={nodeMenu?.nodeId === node.id}
                          onClick={(event) => {
                            event.stopPropagation()
                            const rect = event.currentTarget.getBoundingClientRect()
                            openNodeMenu(node.id, event.currentTarget, rect.left, rect.bottom + 4)
                          }}
                        >
                          <Ellipsis size={14} />
                        </button>
                        <button
                          className="workflow-node-delete"
                          type="button"
                          aria-label={l(`Delete ${nodeLabel(node, index)}`, `删除${nodeLabel(node, index)}`)}
                          onClick={(event) => {
                            event.stopPropagation()
                            deleteNode(node.id)
                          }}
                        >
                          <X size={13} />
                        </button>
                      </div>
                       <strong>{nodeLabel(node, index)}</strong>
                       <span className="workflow-node-state"><i />{runtimeState}</span>
                      <small title={node.target}>{node.target}</small>
                      {kindSpec.inputs.map((port) => {
                        const connected = graph.edges.find(
                          (edge) => edge.to.node === node.id && edge.to.port === port.name,
                        )
                        return (
                          <span
                            key={`in-${port.name}`}
                            className={`workflow-port-row in ${connected ? 'connected' : ''} ${port.required && !connected ? 'missing' : ''}`}
                            style={{ top: portOffset(kindSpec.inputs, port.name) - 7 }}
                          >
                            <i
                              className="workflow-port workflow-port-in"
                              data-port-direction="in"
                              data-node={node.id}
                              data-port={port.name}
                            />
                            <em>{port.name}</em>
                          </span>
                        )
                      })}
                      {kindSpec.outputs.map((port) => (
                        <span
                          key={`out-${port.name}`}
                          className="workflow-port-row out"
                          style={{ top: portOffset(kindSpec.outputs, port.name) - 7 }}
                        >
                          <em>{port.name}</em>
                          <i
                            className="workflow-port workflow-port-out"
                            data-port-direction="out"
                            data-node={node.id}
                            data-port={port.name}
                            onPointerDown={(event) =>
                              startLink(event as unknown as PointerEvent, node, port.name)
                            }
                          />
                        </span>
                      ))}
                    </article>
                  )
                })}

                {!graph.nodes.length && (
                  <div className="workflow-empty">
                    <div className="workflow-empty-mark">
                      <GitBranch size={22} />
                    </div>
                    <strong>{l('Blank canvas', '空白画布')}</strong>
                    <p>{layer === 'step' ? l('Add nodes or insert the classification template. Editing enables dag-runtime.', '添加节点或插入分类模板。编辑即启用 dag-runtime。') : l('Add nodes from the left, then connect output ports to downstream input ports.', '从左侧添加节点, 再将输出端口连到下游输入端口。')}</p>
                    <button className="button primary" type="button" onClick={loadStarter}>
                      <WandSparkles size={14} /> {starterLabel}
                    </button>
                  </div>
                )}
              </div>
            </div>
          </section>

          <aside className="workflow-inspector" ref={inspectorRef} tabIndex={-1} aria-label={l('Node parameters', '节点参数')}>
            {selectedNode ? (
              <NodeInspector
                key={`${layer}:${selectedNode.id}`}
                index={index}
                componentInfo={componentInfo}
                componentStatus={componentStatus}
                node={selectedNode}
                graph={graph}
                components={layer === 'step' ? componentOptions(state, selectedNode.kind) : []}
                onPatch={(patch) => patchNode(selectedNode.id, patch)}
                onParam={(name, value) => setParam(selectedNode.id, name, value)}
                onDelete={() => deleteNode(selectedNode.id)}
                onDuplicate={() => duplicateNode(selectedNode.id)}
                onDisconnect={(edgeId) => deleteEdge(edgeId)}
              />
            ) : (
              <div className="workflow-inspector-empty">
                <CircleDot size={30} />
                <h3>{l('Select a node', '选择一个节点')}</h3>
                <p>{l('Click a node on the canvas to edit its display name, component target and parameters here.', '点击画布中的节点, 在这里编辑显示名, 组件 target 和参数。')}</p>
                <div className="workflow-shortcuts">
                  <span>
                    <b>{l('Drag', '拖动')}</b> {l('to rearrange', '重新排布')}
                  </span>
                  <span>
                    <b>Delete</b> {l('to remove a node or edge', '删除节点或连线')}
                  </span>
                  <span>
                    <b>Esc</b> {l('to cancel connecting', '取消连线')}
                  </span>
                </div>
              </div>
            )}
          </aside>
        </div>
      </main>
      {menuNode && createPortal(
        <div
          className="workflow-node-menu"
          role="menu"
          aria-label={l(`${nodeLabel(menuNode, index)} actions`, `${nodeLabel(menuNode, index)}的操作`)}
          ref={menuRef}
          onKeyDown={(event) => {
            if (event.key === 'Escape' || event.key === 'Tab') {
              if (event.key === 'Escape') event.preventDefault()
              event.stopPropagation()
              closeNodeMenu(true)
              return
            }
            if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return
            event.preventDefault()
            const items = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button:not(:disabled)'))
            const current = items.indexOf(document.activeElement as HTMLButtonElement)
            let next = event.key === 'ArrowDown' ? (current + 1) % items.length : (current + items.length - 1) % items.length
            if (event.key === 'Home') next = 0
            if (event.key === 'End') next = items.length - 1
            items[next]?.focus()
          }}
        >
          <button type="button" role="menuitem" tabIndex={-1} onClick={() => {
            closeNodeMenu()
            inspectorRef.current?.focus()
          }}><SlidersHorizontal size={14} /> {l('View parameters', '查看参数')}</button>
          <button type="button" role="menuitem" tabIndex={-1} onClick={() => {
            duplicateNode(menuNode.id)
            closeNodeMenu(true)
          }}><Copy size={14} /> {l('Duplicate node', '复制节点')}</button>
          <button type="button" role="menuitem" tabIndex={-1} disabled={!menuEdgeCount} onClick={() => {
            updateGraph((current) => ({
              ...current,
              edges: current.edges.filter((edge) => edge.from.node !== menuNode.id && edge.to.node !== menuNode.id),
            }))
            onNotice(l(`Disconnected ${menuEdgeCount} edges`, `已断开 ${menuEdgeCount} 条连线`))
            closeNodeMenu(true)
          }}><Unplug size={14} /> {l('Disconnect all edges', '断开全部连线')}{menuEdgeCount > 0 && <small>{menuEdgeCount}</small>}</button>
          <button className="danger" type="button" role="menuitem" tabIndex={-1} onClick={() => {
            deleteNode(menuNode.id)
            closeNodeMenu()
            canvasRef.current?.focus({ preventScroll: true })
          }}><Trash2 size={14} /> {l('Delete node', '删除节点')}</button>
        </div>,
        document.body,
      )}
    </section>
  )
}

function NodeInspector({
  index,
  componentInfo,
  componentStatus,
  node,
  graph,
  components,
  onPatch,
  onParam,
  onDelete,
  onDuplicate,
  onDisconnect,
}: {
  index: CatalogIndex
  componentInfo: ComponentMetadata[]
  componentStatus: 'loading' | 'ready' | 'unavailable'
  node: WorkflowNode
  graph: Graph
  components: WorkflowNode[]
  onPatch: (patch: Partial<WorkflowNode>) => void
  onParam: (name: string, value: JsonValue) => void
  onDelete: () => void
  onDuplicate: () => void
  onDisconnect: (edgeId: string) => void
}) {
  const { l } = useI18n()
  const kindSpec = kindOf(index, node.kind)
  const metadataByTarget = new Map(componentInfo.filter((entry) => entry.kind === node.kind).map((entry) => [entry.target, entry]))
  const metadata = metadataByTarget.get(node.target)
  const target = targetOf(index, node.kind, node.target)
  if (!kindSpec) return null
  const color = kindColor(node.kind)
  return (
    <>
      <div className="workflow-inspector-head" style={{ '--node-color': color } as Record<string, string>}>
        <span className="workflow-inspector-icon">{kindIcon(node.kind)}</span>
        <div>
          <small>{kindSpec.label}</small>
          <strong>{nodeLabel(node, index)}</strong>
        </div>
        <button className="workflow-delete" type="button" onClick={onDelete}>
          <Trash2 size={13} /> {l('Delete', '删除')}
        </button>
      </div>
      <div className="workflow-inspector-body">
        <label className="workflow-field">
          <span>{l('Display name', '显示名')}</span>
          <input
            value={typeof node.metadata?.label === 'string' ? node.metadata.label : ''}
            placeholder={target?.label ?? kindSpec.label}
            onInput={(event) =>
              onPatch({
                metadata: { label: (event.currentTarget as HTMLInputElement).value },
              })
            }
          />
        </label>
        <section className="workflow-node-contract">
          <div className="workflow-contract-row"><span>{l('Node type', '节点类型')}</span><code>{node.type ?? canonicalType(node.kind, index ?? undefined)}</code></div>
          <div className="workflow-contract-row"><span>{l('Execution mode', '执行模式')}</span><select value={node.mode ?? 'active'} onChange={(event) => onPatch({ mode: (event.currentTarget as HTMLSelectElement).value as WorkflowNode['mode'] })}><option value="active">active · {l('included in execution', '参与执行')}</option><option value="disabled">disabled · {l('skip node', '跳过节点')}</option></select></div>
          <div className="workflow-contract-row"><span>{l('Field sources', '字段来源')}</span><strong>{Object.values(node.fields ?? {}).filter((field) => field?.source === 'port').length} port · {Object.values(node.fields ?? {}).filter((field) => field?.source === 'literal').length} literal</strong></div>
        </section>
        <label className="workflow-field">
          <span>{l('Component target', '组件 target')}</span>
          <select
            value={node.target}
            onChange={(event) => {
              const next = (event.currentTarget as HTMLSelectElement).value
              const nextTarget = targetOf(index, node.kind, next)
              onPatch({
                target: next,
                params: defaultParams(nextTarget),
                metadata: { label: nextTarget?.label ?? node.metadata?.label ?? '' },
              })
            }}
          >
            {kindSpec.targets.map((option) => (
              <option
                value={option.target}
                key={option.target}
                disabled={option.target !== node.target && metadataByTarget.get(option.target)?.available === false}
              >
                {option.label}{option.target.startsWith('registry:') ? l(' · registry component', ' · 注册组件') : ''}{metadataByTarget.get(option.target)?.available === false ? l(' · unavailable', ' · 不可用') : ''}
              </option>
            ))}
          </select>
        </label>
        {metadata?.available === false && <p className="workflow-hint" role="status">{l('The current Python environment cannot load this component.', '当前 Python 环境无法加载此组件。')}</p>}
        {!node.target.startsWith('builtin:') && componentStatus === 'loading' && <p className="workflow-hint" role="status">{l('Loading component information…', '正在查询组件信息…')}</p>}
        {!node.target.startsWith('builtin:') && componentStatus === 'unavailable' && <p className="workflow-hint" role="status">{l('Component information is temporarily unavailable; catalog configuration fields are still available.', '组件信息暂不可用, 仍可使用目录中的配置字段。')}</p>}
        {metadata?.available && metadata.source !== 'builtin' && (
          <details className="workflow-component-signature" key={node.target}>
            <summary>{l('Python constructor parameters', 'Python 构造参数')}</summary>
            <small>{l('The config form only writes fields declared by the catalog.', '配置表单只写入目录声明的字段。')}</small>
            {metadata.parameters == null ? <p>{l('No readable signature is available for this component.', '当前组件未提供可读取的签名。')}</p> : metadata.parameters.length === 0 ? <p>{l('No constructor parameters.', '无构造参数。')}</p> : (
              <ul>{metadata.parameters.map((param) => (
                <li key={param.name}>
                  <code>{param.kind === 'var_keyword' ? '**' : param.kind === 'var_positional' ? '*' : ''}{param.name}{param.annotation ? `: ${param.annotation}` : ''}</code>
                  {param.required && <span>{l('required', '必填')}</span>}
                  {param.has_default && <span>{'default' in param ? l(`default ${JSON.stringify(param.default)}`, `默认 ${JSON.stringify(param.default)}`) : l('has default', '有默认值')}</span>}
                </li>
              ))}</ul>
            )}
          </details>
        )}
        {target?.params.length ? (
          target.params.map((spec) => (
            spec.name === 'component' && (node.kind === 'LossCall' || node.kind === 'MetricCall') ? (
              <label className="workflow-field" key={`${node.id}:${node.target}:${spec.name}`}>
                <span>{node.kind === 'LossCall' ? l('Reference loss component', '引用损失组件') : l('Reference metric component', '引用指标组件')}</span>
                <select value={String(node.params.component ?? '')}
                  onChange={(event) => onParam('component', event.currentTarget.value)}>
                  <option value="">{l('Choose a node in the assembly graph', '选择装配图中的节点')}</option>
                  {components.map((item) => (
                    <option value={item.id} key={item.id}>{item.metadata?.label ?? item.id} · {item.id}</option>
                  ))}
                </select>
              </label>
            ) : <ParamField
              key={`${node.id}:${node.target}:${spec.name}`}
              spec={spec}
              value={node.params[spec.name] ?? null}
              onChange={(value) => onParam(spec.name, value)}
            />
          ))
        ) : (
          <p className="workflow-hint">{l('This target has no configurable parameters.', '该 target 没有可配置参数。')}</p>
        )}

        <section className="workflow-inputs">
          <div>
            <strong>{l('Input ports', '输入端口')}</strong>
            <small>{l('Drag from another node\'s output port here to connect', '从其他节点的输出端口拖到这里连线')}</small>
          </div>
          {kindSpec.inputs.length ? (
            kindSpec.inputs.map((port) => {
              const connections = graph.edges.filter(
                (item) => item.to.node === node.id && item.to.port === port.name,
              )
              return (
                <div className="workflow-port-status" key={port.name}>
                  <b>{port.name}</b>
                  <em title={index.catalog.port_types[port.type]}>{port.type}</em>
                  {connections.length ? (
                    <div className="workflow-port-connections">
                      {connections.map((edge) => (
                        <button key={edge.id} type="button" onClick={() => onDisconnect(edge.id)}>
                          {edge.from.node}.{edge.from.port}
                          <X size={11} />
                        </button>
                      ))}
                    </div>
                  ) : (
                    <span className={port.required ? 'missing' : ''}>
                      {port.required ? l('required, not connected', '必需, 未连接') : l('optional', '可选')}
                    </span>
                  )}
                </div>
              )
            })
          ) : (
            <i>{l('This node has no input ports', '该节点没有输入端口')}</i>
          )}
        </section>

        <section className="workflow-inputs">
          <div>
            <strong>{l('Output ports', '输出端口')}</strong>
            <small>{l('Can connect to multiple downstream nodes', '可以连到多个下游节点')}</small>
          </div>
          {kindSpec.outputs.length ? (
            kindSpec.outputs.map((port) => {
              const count = graph.edges.filter(
                (item) => item.from.node === node.id && item.from.port === port.name,
              ).length
              return (
                <div className="workflow-port-status" key={port.name}>
                  <b>{port.name}</b>
                  <em title={index.catalog.port_types[port.type]}>{port.type}</em>
                  <span>{count ? l(`${count} downstream`, `${count} 条下游`) : l('not connected', '未连接')}</span>
                </div>
              )
            })
          ) : (
            <i>{l('This node is a terminal node', '该节点是终端节点')}</i>
          )}
        </section>

        <div className="workflow-inspector-actions">
          <button className="button subtle" type="button" onClick={onDuplicate}>
            <Plus size={13} /> {l('Duplicate node', '复制节点')}
          </button>
        </div>
      </div>
    </>
  )
}

function ParamField({
  spec,
  value,
  onChange,
}: {
  spec: ParamSpec
  value: JsonValue
  onChange: (value: JsonValue) => void
}) {
  const { l } = useI18n()
  const [raw, setRaw] = useState(() => rawValue(value))
  useEffect(() => {
    if (value == null) setRaw('')
  }, [value])
  const isNumber = spec.type === 'integer' || spec.type === 'number'
  const isList = spec.type === 'list_integer' || spec.type === 'list_number'
  const parsedRaw = isNumber
    ? raw.trim() === '' ? null : Number(raw)
    : isList
      ? raw.trim() === '' ? null : raw.split(',').map((item) => Number(item.trim()))
      : value
  const rawProblem = isNumber && raw.trim() !== ''
    ? typeof parsedRaw !== 'number' || !Number.isFinite(parsedRaw)
      ? l('Must be a valid number', '必须是有效数字')
      : spec.type === 'integer' && !Number.isInteger(parsedRaw)
        ? l('Must be an integer', '必须是整数')
        : checkParam(spec, parsedRaw)
    : isList && raw.trim() !== ''
      ? (parsedRaw as number[]).some((item) => !Number.isFinite(item) || (spec.type === 'list_integer' && !Number.isInteger(item)))
        ? spec.type === 'list_integer' ? l('Must be an array of integers', '必须是整数数组') : l('Must be an array of numbers', '必须是数字数组')
        : null
      : null
  const problem = rawProblem ?? checkParam(spec, value)
  return (
    <label className={`workflow-field ${problem ? 'invalid' : ''}`}>
      <span>
        {spec.label}
        {spec.required && <em>*</em>}
      </span>
      {spec.type === 'boolean' ? (
        <button
          type="button"
          className={`toggle ${value ? 'on' : ''}`}
          aria-pressed={Boolean(value)}
          onClick={() => onChange(!value)}
        >
          <i />
        </button>
      ) : spec.type === 'enum' ? (
        <select
          value={typeof value === 'string' ? value : ''}
          onChange={(event) => onChange((event.currentTarget as HTMLSelectElement).value)}
        >
          {(spec.options ?? []).map((option) => (
            <option value={option} key={option}>
              {option}
            </option>
          ))}
        </select>
      ) : (
        <input
          value={raw}
          inputMode={isNumber || isList ? 'numeric' : 'text'}
          placeholder={
            isList
              ? l('Comma-separated, e.g. 3,32,32', '逗号分隔, 例如 3,32,32')
              : spec.type === 'data_path'
                ? l('Path relative to data/', '相对于 data/ 的路径')
                : undefined
          }
          onInput={(event) => {
            const text = (event.currentTarget as HTMLInputElement).value
            setRaw(text)
            if (isNumber) {
              const parsed = Number(text)
              if (!text.trim()) onChange(null)
              else if (Number.isFinite(parsed)) onChange(parsed)
              else onChange(text)
              return
            }
            if (isList) {
              const items = text
                .split(',')
                .map((item) => item.trim())
                .filter((item) => item !== '')
                .map(Number)
              if (items.every((item) => Number.isFinite(item))) {
                onChange(items)
              } else {
                onChange(text)
              }
              return
            }
            onChange(text)
          }}
        />
      )}
      {problem ? <em className="workflow-field-error">{problem}</em> : null}
    </label>
  )
}

function rawValue(value: JsonValue): string {
  if (value === null || value === undefined) return ''
  if (Array.isArray(value)) return value.join(',')
  return String(value)
}

function WorkflowSettings({
  state,
  history,
  gpus,
  onPatch,
  onLoad,
}: {
  state: EditorState
  history: WorkflowRecord[]
  gpus: NonNullable<SystemSnapshot['gpus']>
  onPatch: (patch: Partial<EditorState>) => void
  onLoad: (id: string) => void
}) {
  const { l } = useI18n()
  const launcher = state.settings.launcher ?? 'none'
  const devices = state.settings.devices ?? []
  const accelerator = state.settings.accelerator ?? (devices.length > 0 ? 'cuda' : 'cpu')
  const availableDevices = gpus.filter((gpu) => (gpu.accelerator ?? 'cuda') === accelerator)
  const seed = typeof state.settings.runtime?.seed === 'number' ? state.settings.runtime.seed : 42
  return (
    <div className="workflow-settings">
      <div className="workflow-settings-note">
        <Save size={14} />
        <span>{l('Drafts are stored only in this browser. Click \'Validate and queue\' to write a server snapshot.', '草稿只保存在当前浏览器。点击"校验并排队"才会写入服务端快照。')}</span>
      </div>
      <label className="workflow-field">
        <span>{l('Execution profile', '执行 profile')}</span>
        <select
          value={state.executionProfile}
          onChange={(event) =>
            onPatch({
              executionProfile: (event.currentTarget as HTMLSelectElement).value as EditorState['executionProfile'],
            })
          }
        >
          <option value="schema-v1" disabled={Boolean(state.stepGraph)}>schema-v1</option>
          <option value="dag-runtime">dag-runtime</option>
        </select>
      </label>
      <label className="workflow-field">
        <span>Launcher</span>
        <select
          value={launcher}
          onChange={(event) =>
            onPatch({
              settings: {
                ...state.settings,
                launcher: (event.currentTarget as HTMLSelectElement).value,
              },
            })
          }
        >
          <option value="none">{l('Single process', '单进程')}</option>
          <option value="torchrun">torchrun</option>
          <option value="accelerate">accelerate</option>
        </select>
      </label>
      <label className="workflow-field">
        <span>{l('Accelerator', '加速器')}</span>
        <select
          value={accelerator}
          onChange={(event) =>
            onPatch({
              settings: {
                ...state.settings,
                accelerator: (event.currentTarget as HTMLSelectElement).value as 'cpu' | 'cuda' | 'xpu' | 'auto',
                devices: [],
              },
            })
          }
        >
          <option value="cpu">CPU</option>
          <option value="cuda">NVIDIA CUDA</option>
          <option value="xpu">Intel XPU</option>
          <option value="auto">{l('Automatic', '自动选择')}</option>
        </select>
      </label>
      <div className="workflow-field">
        <span>{accelerator === 'xpu' ? 'XPU' : 'GPU'}</span>
        <div className="gpu-select">
          {accelerator === 'cpu' ? (
            <span className="workflow-empty-signal">{l('CPU does not reserve accelerator devices', 'CPU 模式不占用加速器设备')}</span>
          ) : accelerator === 'auto' ? (
            <span className="workflow-empty-signal">{l('The framework will choose a device; this run is exclusive', '框架将自动选择设备, 此运行会独占队列')}</span>
          ) : availableDevices.length ? (
            availableDevices.map((gpu) => (
              <button
                type="button"
                key={`${gpu.accelerator ?? 'cuda'}:${gpu.index}`}
                className={`gpu-choice ${devices.includes(gpu.index) ? 'selected' : ''}`}
                aria-pressed={devices.includes(gpu.index)}
                onClick={() =>
                  onPatch({
                    settings: {
                      ...state.settings,
                      devices: devices.includes(gpu.index)
                        ? devices.filter((item) => item !== gpu.index)
                        : [...devices, gpu.index].sort((left, right) => left - right),
                    },
                  })
                }
              >
                {gpu.name ?? `${accelerator.toUpperCase()} ${gpu.index}`}
              </button>
            ))
          ) : (
            <span className="workflow-empty-signal">{l(`No ${accelerator.toUpperCase()} detected`, `未检测到 ${accelerator.toUpperCase()}`)}</span>
          )}
        </div>
      </div>
      <label className="workflow-field">
        <span>{l('Random seed', '随机种子')}</span>
        <input
          value={String(seed)}
          inputMode="numeric"
          onInput={(event) => {
            const parsed = Number((event.currentTarget as HTMLInputElement).value)
            if (!Number.isFinite(parsed)) return
            onPatch({
              settings: { ...state.settings, runtime: { seed: Math.trunc(parsed) } },
            })
          }}
        />
      </label>
      <div className="workflow-settings-item">
        <span>{l('Nodes / edges', '节点 / 连线')}</span>
        <b>
          {state.nodes.length} / {state.edges.length}
        </b>
      </div>
      <div className="workflow-settings-item">
        <span>{l('Run API', '运行接口')}</span>
        <b>POST /api/workflows/:id/runs</b>
      </div>
      <section className="workflow-history">
        <div>
          <strong>{l('Saved snapshots', '已保存快照')}</strong>
          <small>{l('Click to reload into the canvas', '点击可重新载入到画布')}</small>
        </div>
        {history.length ? (
          history.slice(0, 8).map((record) => (
            <button type="button" key={record.id} onClick={() => onLoad(record.id)}>
              <span>{record.name}</span>
              <em>{record.snapshot_hash.slice(0, 8)}</em>
            </button>
          ))
        ) : (
          <i>{l('No saved snapshots yet', '还没有保存过快照')}</i>
        )}
      </section>
    </div>
  )
}

function nextFreePosition(nodes: WorkflowNode[]): { x: number; y: number } {
  const columns = 4
  const index = nodes.length
  return {
    x: CANVAS_PADDING + (index % columns) * (NODE_WIDTH + 60),
    y: CANVAS_PADDING + Math.floor(index / columns) * 150,
  }
}

function typesCompatible(source: string, target: string): boolean {
  return source === 'any' || target === 'any' || source === target
}

function changedParams(node: WorkflowNode, name: string, value: JsonValue): WorkflowNode['params'] {
  const params = { ...node.params }
  if (value === null || value === '') delete params[name]
  else params[name] = value
  if (node.kind === 'Select' && value !== null && value !== '') {
    if (name === 'key') delete params.index
    if (name === 'index') delete params.key
  }
  return params
}

function componentOptions(state: EditorState, kind: string): WorkflowNode[] {
  if (kind === 'MetricCall') return state.nodes.filter((node) => node.kind === 'metric')
  if (kind !== 'LossCall') return []
  const trainer = state.nodes.find((node) => node.kind === 'trainer')
  const lossIds = new Set(state.edges.filter((edge) =>
    edge.to.node === trainer?.id && edge.to.port === 'loss',
  ).map((edge) => edge.from.node))
  return state.nodes.filter((node) => node.kind === 'loss' && lossIds.has(node.id))
}

function starterStepGraph(index: CatalogIndex, state: EditorState): Graph {
  const [loss] = componentOptions(state, 'LossCall')
  const specs: [string, string, number, number, WorkflowNode['params']][] = [
    ['batch', 'BatchInput', 0, 0, {}],
    ['features', 'Select', 1, 0, { index: 0 }],
    ['labels', 'Select', 1, 1, { index: 1 }],
    ['forward', 'Forward', 2, 0, {}],
    ['loss', 'LossCall', 3, 0, loss ? { component: loss.id } : {}],
    ['output', 'StepOutput', 4, 0, {}],
  ]
  const nodes = specs.flatMap(([id, kind, column, row, params]) => {
    const target = kindOf(index, kind)?.targets[0]
    return target ? [{ id, kind, target: target.target, params,
      position: { x: 32 + column * 240, y: 48 + row * 160 } }] : []
  })
  if (nodes.length !== specs.length) return EMPTY_GRAPH
  const edges = [
    ['batch', 'batch', 'features', 'batch'],
    ['batch', 'batch', 'labels', 'batch'],
    ['features', 'value', 'forward', 'features'],
    ['forward', 'predictions', 'loss', 'predictions'],
    ['labels', 'value', 'loss', 'labels'],
    ['loss', 'loss', 'output', 'loss'],
  ].map(([source, output, target, input]) => ({
    id: newEdgeId(), from: { node: source, port: output }, to: { node: target, port: input },
  }))
  return { nodes, edges }
}

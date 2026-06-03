import type { TaskSummary } from './request'

// Pure aggregation, derivation, search, filter, and sort logic for the History
// page. Kept out of the SFC so it can be unit tested and so the template can
// render precomputed view-model fields instead of calling functions per card.

export type DocMode = 'sub' | 'moe'

export const DOC_MODES: DocMode[] = ['sub', 'moe']

export interface WikiItem {
  owner: string
  repo: string
  platform?: string
  wiki_path: string
  wiki_url: string
  total_files: number
  generated_at: string
  updated_at?: string
  mode: DocMode
  artifact_key?: string
  request_key?: string
}

export interface ModeHistoryState {
  wiki?: WikiItem
  task?: TaskSummary
}

export interface GroupedWikiItem {
  owner: string
  repo: string
  platform: string
  modes: DocMode[]
  selectedMode: DocMode
  currentInfo: WikiItem | null
  allModes: Partial<Record<DocMode, WikiItem>>
  modeStates: Partial<Record<DocMode, ModeHistoryState>>
  updatedAt: string
}

// One of the four filter buckets the UI exposes. Derived from the card's
// displayed status class so the filter always matches what the card shows.
export type StatusBucket = 'active' | 'published' | 'failed'

export type StatusFilter = 'all' | StatusBucket

export type SortKey = 'recent' | 'name'

// Precomputed display fields for a single repo card. Everything here is pure
// given the grouped item; runtime-only state (deleting/retrying spinners) stays
// in the component.
export interface CardView {
  currentTask: TaskSummary | null
  statusClass: string
  statusLabel: string
  statusBucket: StatusBucket
  metaText: string
  hasPublishedDocs: boolean
  canRetry: boolean
  canDelete: boolean
  deleteLabel: string
  deletingLabel: string
  deleteDialogTitle: string
  deleteDialogMessage: string
}

export const repoKey = (platform: string, owner: string, repo: string) =>
  `${platform}:${owner}/${repo}`

const artifactKey = (platform: string, owner: string, repo: string, mode: DocMode) =>
  `${platform}:${owner}/${repo}:${mode}`

const toTimestamp = (value?: string | null) => {
  if (!value) return 0
  const parsed = Date.parse(value)
  return Number.isNaN(parsed) ? 0 : parsed
}

const wikiUpdatedAt = (wiki?: WikiItem) => wiki?.updated_at || wiki?.generated_at || ''

const taskUpdatedAt = (task?: TaskSummary) => task?.runtime_snapshot.updated_at || ''

export const isActiveTask = (task?: TaskSummary | null) => {
  const status = task?.runtime_snapshot.status
  return status === 'queued' || status === 'running'
}

export const isRetryableTask = (task?: TaskSummary | null) => {
  const status = task?.runtime_snapshot.status
  return status === 'failed' || status === 'canceled'
}

const newerTask = (left?: TaskSummary, right?: TaskSummary) => {
  if (!left) return right
  if (!right) return left
  return toTimestamp(right.runtime_snapshot.updated_at) >
    toTimestamp(left.runtime_snapshot.updated_at)
    ? right
    : left
}

const chooseDisplayedTask = (current: TaskSummary | undefined, candidate: TaskSummary) => {
  if (!current) return candidate
  const currentActive = isActiveTask(current)
  const candidateActive = isActiveTask(candidate)
  if (candidateActive && !currentActive) return candidate
  if (currentActive && !candidateActive) return current
  if (candidateActive && currentActive && current.task_id !== candidate.task_id) {
    console.warn('Multiple active generation tasks found for one artifact key.', {
      current_task_id: current.task_id,
      candidate_task_id: candidate.task_id,
      artifact_key: candidate.request_snapshot.artifact_key,
    })
  }
  return newerTask(current, candidate)!
}

const wikiMatchesTask = (wiki: WikiItem | undefined, task: TaskSummary | undefined) => {
  if (!wiki || !task) return false
  const req = task.request_snapshot.normalized_request
  const expectedArtifactKey =
    wiki.artifact_key || artifactKey(req.platform, req.owner, req.repo, req.doc_mode)
  return (
    expectedArtifactKey === task.request_snapshot.artifact_key &&
    (!wiki.request_key || wiki.request_key === task.request_snapshot.request_key)
  )
}

// Aggregate published wikis and generation tasks into one card per repo, with
// per-mode (SUB/MOE) state, a chosen displayed mode, and a latest-updated
// timestamp. Returns cards sorted most-recently-updated first.
export const groupRepoHistory = (wikis: WikiItem[], tasks: TaskSummary[]): GroupedWikiItem[] => {
  const grouped = new Map<string, GroupedWikiItem>()

  const ensureGroup = (platform: string, owner: string, repo: string) => {
    const key = repoKey(platform, owner, repo)
    if (!grouped.has(key)) {
      grouped.set(key, {
        owner,
        repo,
        platform,
        modes: [],
        selectedMode: 'sub',
        currentInfo: null,
        allModes: {},
        modeStates: {},
        updatedAt: '',
      })
    }
    return grouped.get(key)!
  }

  const addMode = (item: GroupedWikiItem, mode: DocMode) => {
    if (!item.modes.includes(mode)) item.modes.push(mode)
  }

  for (const wiki of wikis) {
    if (wiki.total_files <= 0) continue
    if (!DOC_MODES.includes(wiki.mode)) continue
    const platform = wiki.platform || 'github'
    const item = ensureGroup(platform, wiki.owner, wiki.repo)
    addMode(item, wiki.mode)
    item.allModes[wiki.mode] = wiki
    item.modeStates[wiki.mode] = {
      ...(item.modeStates[wiki.mode] || {}),
      wiki,
    }
  }

  for (const task of tasks) {
    const req = task.request_snapshot.normalized_request
    if (!DOC_MODES.includes(req.doc_mode)) continue
    const item = ensureGroup(req.platform, req.owner, req.repo)
    const mode = req.doc_mode

    const state = item.modeStates[mode] || {}
    if (task.runtime_snapshot.status === 'succeeded') {
      if (state.wiki && !wikiMatchesTask(state.wiki, task)) {
        console.warn('Succeeded task does not match published wiki metadata.', {
          task_id: task.task_id,
          artifact_key: task.request_snapshot.artifact_key,
          request_key: task.request_snapshot.request_key,
          wiki_artifact_key: state.wiki?.artifact_key,
          wiki_request_key: state.wiki?.request_key,
        })
        continue
      }
      addMode(item, mode)
      state.task = chooseDisplayedTask(state.task, task)
    } else {
      addMode(item, mode)
      state.task = chooseDisplayedTask(state.task, task)
    }
    item.modeStates[mode] = state
  }

  grouped.forEach((item) => {
    item.modes = DOC_MODES.filter((mode) => item.modes.includes(mode))
    const activeMode = item.modes.find((mode) => isActiveTask(item.modeStates[mode]?.task))
    const publishedMode = item.modes.find((mode) => item.modeStates[mode]?.wiki)
    const taskMode = item.modes.find((mode) => item.modeStates[mode]?.task)
    item.selectedMode = activeMode || publishedMode || taskMode || 'sub'
    item.currentInfo = item.allModes[item.selectedMode] || null

    const latest = item.modes.reduce((max, mode) => {
      const state = item.modeStates[mode]
      return Math.max(
        max,
        toTimestamp(wikiUpdatedAt(state?.wiki)),
        toTimestamp(taskUpdatedAt(state?.task))
      )
    }, 0)
    item.updatedAt = latest ? new Date(latest).toISOString() : ''
  })

  return Array.from(grouped.values())
    .filter((item) => item.modes.length > 0)
    .sort((left, right) => toTimestamp(right.updatedAt) - toTimestamp(left.updatedAt))
}

export const getCurrentTask = (item: GroupedWikiItem): TaskSummary | null =>
  item.modeStates[item.selectedMode]?.task || null

const formatTime = (iso?: string) => {
  if (!iso) return ''
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString()
}

const statusClassOf = (task: TaskSummary | null) => {
  if (task?.runtime_snapshot.status === 'running' && task.runtime_snapshot.cancel_requested) {
    return 'canceling'
  }
  return task?.runtime_snapshot.status || 'published'
}

const statusLabelOf = (item: GroupedWikiItem, task: TaskSummary | null) => {
  if (task?.runtime_snapshot.status === 'running' && task.runtime_snapshot.cancel_requested) {
    return 'canceling'
  }
  if (task?.runtime_snapshot.status === 'queued' && task.runtime_snapshot.queue_position) {
    return `queued #${task.runtime_snapshot.queue_position}`
  }
  if (task && task.runtime_snapshot.status !== 'succeeded') {
    return task.runtime_snapshot.status
  }
  if (
    task?.runtime_snapshot.status === 'succeeded' &&
    !wikiMatchesTask(item.currentInfo || undefined, task)
  ) {
    return 'succeeded'
  }
  return item.currentInfo ? 'published' : 'task'
}

const metaTextOf = (item: GroupedWikiItem, task: TaskSummary | null) => {
  if (task && isActiveTask(task)) {
    const snapshot = task.runtime_snapshot
    return `${snapshot.stage} · ${snapshot.progress}% · ${formatTime(snapshot.updated_at)}`
  }
  if (task && isRetryableTask(task)) {
    const prefix = item.currentInfo
      ? `${item.currentInfo.total_files} files · last task`
      : task.runtime_snapshot.status
    return `${prefix} · ${formatTime(task.runtime_snapshot.updated_at)}`
  }
  if (task?.runtime_snapshot.status === 'succeeded' && !item.currentInfo) {
    return `Succeeded · ${formatTime(task.runtime_snapshot.updated_at)}`
  }
  if (item.currentInfo) {
    return `${item.currentInfo.total_files || 0} files · ${formatTime(wikiUpdatedAt(item.currentInfo))}`
  }
  return formatTime(item.updatedAt)
}

const STATUS_BUCKETS: Record<string, StatusBucket> = {
  running: 'active',
  queued: 'active',
  canceling: 'active',
  published: 'published',
  succeeded: 'published',
  failed: 'failed',
  canceled: 'failed',
}

export const toStatusBucket = (statusClass: string): StatusBucket =>
  STATUS_BUCKETS[statusClass] ?? 'published'

// Precompute everything the card template needs so the template never calls a
// derivation function per render.
export const deriveCardView = (item: GroupedWikiItem): CardView => {
  const task = getCurrentTask(item)
  const hasPublishedDocs = Boolean(item.currentInfo)
  const statusClass = statusClassOf(task)
  const hasTerminalTaskOnly = Boolean(task && !item.currentInfo && !isActiveTask(task))
  return {
    currentTask: task,
    statusClass,
    statusLabel: statusLabelOf(item, task),
    statusBucket: toStatusBucket(statusClass),
    metaText: metaTextOf(item, task),
    hasPublishedDocs,
    canRetry: isRetryableTask(task),
    canDelete: hasPublishedDocs || hasTerminalTaskOnly,
    deleteLabel: hasPublishedDocs ? 'Delete repo' : 'Delete repo history',
    deletingLabel: hasPublishedDocs ? 'Deleting repo' : 'Deleting task history',
    deleteDialogTitle: hasPublishedDocs ? 'Delete repository?' : 'Delete repository history?',
    deleteDialogMessage: hasPublishedDocs
      ? `${item.owner} / ${item.repo} 的本地文档、克隆仓库和索引会被删除。`
      : `${item.owner} / ${item.repo} 的终态任务记录、克隆仓库和缓存会被删除。`,
  }
}

// Case-insensitive substring match on the combined `owner/repo` string. An
// empty query matches everything.
export const matchesSearch = (item: GroupedWikiItem, query: string) => {
  const q = query.trim().toLowerCase()
  if (!q) return true
  return `${item.owner}/${item.repo}`.toLowerCase().includes(q)
}

// Return a new sorted array; never mutate the input. `recent` mirrors the
// default order from groupRepoHistory (updatedAt desc); `name` is a
// case-insensitive ascending sort of `owner/repo`.
export const sortItems = (items: GroupedWikiItem[], sortKey: SortKey): GroupedWikiItem[] => {
  const sorted = items.slice()
  if (sortKey === 'name') {
    sorted.sort((left, right) =>
      `${left.owner}/${left.repo}`
        .toLowerCase()
        .localeCompare(`${right.owner}/${right.repo}`.toLowerCase())
    )
  } else {
    sorted.sort((left, right) => toTimestamp(right.updatedAt) - toTimestamp(left.updatedAt))
  }
  return sorted
}

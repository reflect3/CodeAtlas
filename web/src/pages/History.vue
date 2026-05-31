<template>
  <div class="history-page">
    <TopControls />

    <div class="history-container">
      <header class="history-header">
        <h1 class="title">Which repo would you like to understand?</h1>
        <p class="subtitle">Browse published documentation and recent generation tasks.</p>
      </header>

      <div v-if="loading" class="status-text">Loading history...</div>

      <template v-else>
        <div v-if="error" class="status-text error">{{ error }}</div>
        <div v-if="notice" class="status-text notice">{{ notice }}</div>

        <div class="grid">
          <!-- Add repo tile -->
          <div class="repo-card add-repo-card" @click="goHome" style="animation-delay: 0s">
            <div class="repo-main">
              <div>
                <h2 class="repo-name">Add repo</h2>
              </div>
              <div class="repo-footer add-repo-footer">
                <div class="mode-selector-wrapper">
                  <div class="mode-toggle placeholder-mode-toggle">
                    <button class="mode-btn placeholder-btn">SUB</button>
                    <button class="mode-btn placeholder-btn">MOE</button>
                  </div>
                </div>
                <p class="repo-meta">Paste a new repo link to generate docs</p>
              </div>
            </div>
            <button class="enter-btn add-btn" aria-label="Add repo" @click.stop="goHome">
              <i class="fas fa-plus"></i>
            </button>
          </div>

          <!-- History tiles -->
          <div
            v-for="(item, index) in groupedWikis"
            :key="`${item.platform}:${item.owner}/${item.repo}`"
            class="repo-card"
            :class="`status-${statusClass(item)}`"
            :style="{ animationDelay: `${(index + 1) * 0.05}s` }"
            @click="goDetail(item)"
          >
            <div class="repo-main">
              <div class="repo-title-row">
                <h2 class="repo-name" :title="`${item.owner} / ${item.repo}`">
                  <span class="repo-owner">{{ item.owner }}</span>
                  <span class="repo-sep">/</span>
                  <span class="repo-repo">{{ item.repo }}</span>
                </h2>
                <span class="history-status" :class="statusClass(item)">
                  <span class="status-dot" aria-hidden="true"></span>
                  {{ statusLabel(item) }}
                </span>
              </div>
              <div class="repo-footer">
                <div class="mode-selector-wrapper">
                  <div class="mode-toggle">
                    <button
                      v-for="mode in ['sub', 'moe']"
                      :key="mode"
                      class="mode-btn"
                      :class="{
                        active: item.selectedMode === mode,
                        available: item.modes.includes(mode),
                      }"
                      @click.stop="selectMode(item, mode)"
                      :disabled="!item.modes.includes(mode)"
                    >
                      {{ mode.toUpperCase() }}
                    </button>
                  </div>
                </div>
                <p class="repo-meta">
                  {{ metaText(item) }}
                </p>
              </div>
            </div>
            <div class="card-actions">
              <div class="action-group">
                <button
                  v-if="currentTask(item)"
                  class="enter-btn"
                  aria-label="View task"
                  title="View task"
                  @click.stop="openCurrentTask(item)"
                >
                  <i class="fas fa-list"></i>
                </button>
                <button
                  v-if="canRetry(item)"
                  class="enter-btn"
                  :disabled="isRetrying(item)"
                  aria-label="Retry task"
                  title="Retry task"
                  @click.stop="retryTask(item)"
                >
                  <i :class="isRetrying(item) ? 'fas fa-spinner fa-spin' : 'fas fa-rotate'"></i>
                </button>
                <button
                  v-if="item.currentInfo"
                  class="enter-btn"
                  aria-label="Open repo"
                  title="Open document"
                  @click.stop="openDocument(item)"
                >
                  <i class="fas fa-arrow-right"></i>
                </button>
              </div>
              <button
                v-if="canDelete(item)"
                class="delete-btn"
                :class="{ deleting: isDeleting(item) }"
                :disabled="isDeleting(item)"
                :title="deleteButtonTitle(item)"
                :aria-label="deleteButtonLabel(item)"
                @click.stop="openDeleteConfirm(item)"
              >
                <i :class="isDeleting(item) ? 'fas fa-spinner fa-spin' : 'fas fa-trash'"></i>
              </button>
            </div>
          </div>
        </div>
      </template>
    </div>

    <div v-if="deleteTarget" class="modal-backdrop" @click.self="closeDeleteConfirm">
      <div class="confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-title">
        <h2 id="delete-title">{{ deleteDialogTitle(deleteTarget) }}</h2>
        <p>
          {{ deleteDialogMessage(deleteTarget) }}
        </p>
        <div class="dialog-actions">
          <button
            class="cancel-btn"
            :disabled="isDeleting(deleteTarget)"
            @click="closeDeleteConfirm"
          >
            Cancel
          </button>
          <button
            class="confirm-delete-btn"
            :disabled="isDeleting(deleteTarget)"
            @click="confirmDelete"
          >
            <i :class="isDeleting(deleteTarget) ? 'fas fa-spinner fa-spin' : 'fas fa-trash'"></i>
            Delete
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import TopControls from '../components/TopControls.vue'
import {
  deleteRepoDocs,
  listDocs,
  listGenerationTasks,
  retryGenerationTask,
  type BaseResponse,
  type TaskSummary,
} from '../utils/request'
import { buildRepoDetailLocation } from '../utils/repoRoute'

type DocMode = 'sub' | 'moe'

interface WikiItem {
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

interface ModeHistoryState {
  wiki?: WikiItem
  task?: TaskSummary
}

interface GroupedWikiItem {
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

interface ListData {
  wikis: WikiItem[]
  total_wikis: number
}

const router = useRouter()
const modes: DocMode[] = ['sub', 'moe']
const wikis = ref<WikiItem[]>([])
const tasks = ref<TaskSummary[]>([])
const groupedWikis = ref<GroupedWikiItem[]>([])
const loading = ref(false)
const error = ref('')
const notice = ref('')
const deletingKeys = ref<Set<string>>(new Set())
const retryingTaskId = ref<string | null>(null)
const deleteTarget = ref<GroupedWikiItem | null>(null)

const repoKey = (platform: string, owner: string, repo: string) => `${platform}:${owner}/${repo}`
const artifactKey = (platform: string, owner: string, repo: string, mode: DocMode) =>
  `${platform}:${owner}/${repo}:${mode}`

const toTimestamp = (value?: string | null) => {
  if (!value) return 0
  const parsed = Date.parse(value)
  return Number.isNaN(parsed) ? 0 : parsed
}

const wikiUpdatedAt = (wiki?: WikiItem) => wiki?.updated_at || wiki?.generated_at || ''

const taskUpdatedAt = (task?: TaskSummary) => task?.runtime_snapshot.updated_at || ''

const isActiveTask = (task?: TaskSummary) => {
  const status = task?.runtime_snapshot.status
  return status === 'queued' || status === 'running'
}

const isRetryableTask = (task?: TaskSummary) => {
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

const fetchHistory = async () => {
  loading.value = true
  error.value = ''
  notice.value = ''
  try {
    const [docsRes, tasksRes] = await Promise.all([
      listDocs() as Promise<BaseResponse<ListData>>,
      listGenerationTasks(100),
    ])
    const res = docsRes
    if (res.code !== 200) {
      throw new Error(res.message || 'Failed to load history')
    }
    if (tasksRes.code !== 200) {
      throw new Error(tasksRes.message || 'Failed to load generation tasks')
    }
    wikis.value = res.data?.wikis || []
    tasks.value = tasksRes.data?.tasks || []
    groupWikisByRepo()
  } catch (err) {
    console.error(err)
    error.value = '加载历史仓库失败，请稍后重试。'
  } finally {
    loading.value = false
  }
}

const groupWikisByRepo = () => {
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

  for (const wiki of wikis.value) {
    if (wiki.total_files <= 0) continue
    if (!modes.includes(wiki.mode)) continue
    const platform = wiki.platform || 'github'
    const item = ensureGroup(platform, wiki.owner, wiki.repo)
    addMode(item, wiki.mode)
    item.allModes[wiki.mode] = wiki
    item.modeStates[wiki.mode] = {
      ...(item.modeStates[wiki.mode] || {}),
      wiki,
    }
  }

  for (const task of tasks.value) {
    const req = task.request_snapshot.normalized_request
    if (!modes.includes(req.doc_mode)) continue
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
    item.modes = modes.filter((mode) => item.modes.includes(mode))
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

  groupedWikis.value = Array.from(grouped.values())
    .filter((item) => item.modes.length > 0)
    .sort((left, right) => toTimestamp(right.updatedAt) - toTimestamp(left.updatedAt))
}

const selectMode = (item: GroupedWikiItem, mode: string) => {
  if (mode !== 'sub' && mode !== 'moe') return
  if (!item.modes.includes(mode)) return
  item.selectedMode = mode
  item.currentInfo = item.allModes[mode] || null
}

const goDetail = (item: GroupedWikiItem) => {
  const task = currentTask(item)
  if ((task && isActiveTask(task)) || !item.currentInfo) {
    openCurrentTask(item)
    return
  }
  openDocument(item)
}

const openDocument = (item: GroupedWikiItem) => {
  if (!item.currentInfo) return
  router.push(
    buildRepoDetailLocation({
      owner: item.owner,
      repo: item.repo,
      mode: item.selectedMode,
      platform: item.platform,
      source: 'history',
    })
  )
}

const openTask = (taskId: string) => {
  router.push({ name: 'TaskDetail', params: { taskId } })
}

const openCurrentTask = (item: GroupedWikiItem) => {
  const task = currentTask(item)
  if (task) openTask(task.task_id)
}

const goHome = () => {
  router.push({ name: 'Home' })
}

const formatTime = (iso: string | undefined) => {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString()
}

const isDeleting = (item: GroupedWikiItem) =>
  deletingKeys.value.has(repoKey(item.platform, item.owner, item.repo))

const currentState = (item: GroupedWikiItem) => item.modeStates[item.selectedMode]

const currentTask = (item: GroupedWikiItem) => currentState(item)?.task || null

const hasPublishedDocs = (item: GroupedWikiItem) => Boolean(item.currentInfo)

const canRetry = (item: GroupedWikiItem) => isRetryableTask(currentTask(item) || undefined)

const isRetrying = (item: GroupedWikiItem) => currentTask(item)?.task_id === retryingTaskId.value

const hasTerminalTaskOnly = (item: GroupedWikiItem) => {
  const task = currentTask(item)
  return Boolean(task && !item.currentInfo && !isActiveTask(task))
}

const canDelete = (item: GroupedWikiItem) => hasPublishedDocs(item) || hasTerminalTaskOnly(item)

const deleteButtonLabel = (item: GroupedWikiItem) =>
  hasPublishedDocs(item) ? 'Delete repo' : 'Delete repo history'

const deleteButtonTitle = (item: GroupedWikiItem) =>
  isDeleting(item)
    ? hasPublishedDocs(item)
      ? 'Deleting repo'
      : 'Deleting task history'
    : deleteButtonLabel(item)

const deleteDialogTitle = (item: GroupedWikiItem) =>
  hasPublishedDocs(item) ? 'Delete repository?' : 'Delete repository history?'

const deleteDialogMessage = (item: GroupedWikiItem) =>
  hasPublishedDocs(item)
    ? `${item.owner} / ${item.repo} 的本地文档、克隆仓库和索引会被删除。`
    : `${item.owner} / ${item.repo} 的终态任务记录、克隆仓库和缓存会被删除。`

const statusLabel = (item: GroupedWikiItem) => {
  const task = currentTask(item)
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

const statusClass = (item: GroupedWikiItem) => {
  const task = currentTask(item)
  if (task?.runtime_snapshot.status === 'running' && task.runtime_snapshot.cancel_requested)
    return 'canceling'
  return task?.runtime_snapshot.status || 'published'
}

const metaText = (item: GroupedWikiItem) => {
  const task = currentTask(item)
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

const retryTask = async (item: GroupedWikiItem) => {
  const task = currentTask(item)
  if (!task || retryingTaskId.value) return
  retryingTaskId.value = task.task_id
  error.value = ''
  try {
    const res = await retryGenerationTask(task.task_id)
    if (res.code !== 200) {
      throw new Error(res.message || 'Retry failed')
    }
    router.push({ name: 'TaskDetail', params: { taskId: res.data.task_id } })
  } catch (err) {
    console.error(err)
    error.value = err instanceof Error ? `重试任务失败：${err.message}` : '重试任务失败。'
  } finally {
    retryingTaskId.value = null
  }
}

const openDeleteConfirm = (item: GroupedWikiItem) => {
  if (isDeleting(item)) return
  error.value = ''
  notice.value = ''
  deleteTarget.value = item
}

const closeDeleteConfirm = () => {
  if (deleteTarget.value && isDeleting(deleteTarget.value)) return
  deleteTarget.value = null
}

const setDeleting = (item: GroupedWikiItem, value: boolean) => {
  const next = new Set(deletingKeys.value)
  const key = repoKey(item.platform, item.owner, item.repo)
  if (value) {
    next.add(key)
  } else {
    next.delete(key)
  }
  deletingKeys.value = next
}

const confirmDelete = async () => {
  const target = deleteTarget.value
  if (!target || isDeleting(target)) return

  setDeleting(target, true)
  error.value = ''
  notice.value = ''

  try {
    const res = await deleteRepoDocs(
      target.owner,
      target.repo,
      target.selectedMode,
      target.platform
    )
    if (res.code !== 200) {
      throw new Error(res.message || 'Delete failed')
    }
    await fetchHistory()
    const deletedCount = res.data?.deleted_paths?.length || 0
    const failedCount = res.data?.failed_paths?.length || 0
    const deletedTaskCount = res.data?.deleted_task_ids?.length || 0
    notice.value =
      failedCount > 0
        ? `已从列表移除；还有 ${failedCount} 个本地缓存目录暂时无法清理。`
        : deletedCount > 0 || deletedTaskCount > 0
          ? '本地仓库数据已删除。'
          : '本地仓库数据已不存在，已从列表清理。'
    deleteTarget.value = null
  } catch (err) {
    console.error(err)
    const message = err instanceof Error ? err.message : 'Delete failed'
    error.value = `删除仓库失败：${message}`
  } finally {
    setDeleting(target, false)
  }
}

onMounted(() => {
  void fetchHistory()
})
</script>

<style scoped>
.history-page {
  min-height: 100vh;
  background: var(--container-bg);
  color: var(--text-color);
}

.history-container {
  max-width: var(--page-max);
  margin: 0 auto;
  padding: var(--controls-clearance) var(--page-pad-x) var(--space-10);
}

.title {
  font-size: 24px;
  font-weight: 600;
  margin: 0 0 8px;
}

.subtitle {
  margin: 0;
  font-size: 14px;
  color: var(--subtitle-color);
}

.history-header {
  margin-bottom: 24px;
}

.status-text {
  font-size: 14px;
  color: var(--subtitle-color);
  padding: 40px 0;
}

.status-text.error {
  color: #ff6b6b;
}

.status-text.notice {
  color: #2f9e44;
  padding: 12px 0 20px;
}

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  gap: 20px;
}

@media (max-width: 480px) {
  .grid {
    grid-template-columns: 1fr;
  }
}

@keyframes flyIn {
  from {
    opacity: 0;
    transform: translateY(20px) scale(0.95);
  }
  to {
    opacity: 1;
    transform: translateY(0) scale(1);
  }
}

.repo-card {
  position: relative;
  background: var(--card-bg);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-lg);
  padding: 20px 24px 20px 26px;
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  cursor: pointer;
  transition:
    transform 0.2s ease,
    box-shadow 0.2s ease,
    border-color 0.2s ease,
    background 0.2s ease;
  box-shadow: var(--shadow-card);
  min-height: 120px;
  opacity: 0;
  animation: flyIn 0.4s ease-out forwards;
  overflow: hidden;
}

.repo-card::before {
  content: '';
  position: absolute;
  left: 0;
  top: 14px;
  bottom: 14px;
  width: 3px;
  border-radius: 0 3px 3px 0;
  background: var(--accent-color, transparent);
  opacity: 0.85;
  transition:
    opacity 0.2s ease,
    top 0.2s ease,
    bottom 0.2s ease;
}

.repo-card.status-failed {
  --accent-color: var(--c-danger-accent);
}
.repo-card.status-canceled {
  --accent-color: var(--c-warn-accent);
}
.repo-card.status-running,
.repo-card.status-queued,
.repo-card.status-canceling {
  --accent-color: var(--c-info-accent);
}
.repo-card.status-succeeded,
.repo-card.status-published {
  --accent-color: var(--c-success-accent);
}

.repo-card:hover {
  transform: translateY(-2px);
  border-color: rgba(0, 0, 0, 0.1);
  box-shadow: var(--shadow-card-hover);
}

.repo-card:hover::before {
  top: 8px;
  bottom: 8px;
  opacity: 1;
}

.add-repo-card {
  background: linear-gradient(
    135deg,
    rgba(99, 102, 241, 0.1) 0%,
    rgba(139, 92, 246, 0.1) 50%,
    rgba(59, 130, 246, 0.1) 100%
  );
  border-color: rgba(99, 102, 241, 0.3);
}

.add-repo-card::before {
  display: none;
}

.add-repo-card:hover {
  background: linear-gradient(
    135deg,
    rgba(99, 102, 241, 0.15) 0%,
    rgba(139, 92, 246, 0.15) 50%,
    rgba(59, 130, 246, 0.15) 100%
  );
  border-color: rgba(99, 102, 241, 0.4);
}

.repo-main {
  flex: 1;
  min-width: 0;
  margin-right: 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  justify-content: space-between;
  min-height: 100%;
}

.repo-title-row {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.repo-name {
  font-size: 15px;
  margin: 0;
  padding: 0;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  line-height: 1.4;
  font-weight: 600;
  color: var(--text-color);
  letter-spacing: -0.01em;
}

.repo-owner {
  color: var(--subtitle-color);
  font-weight: 500;
}

.repo-sep {
  color: var(--subtitle-color);
  opacity: 0.5;
  margin: 0 6px;
  font-weight: 400;
}

.repo-repo {
  color: var(--title-color);
  font-weight: 650;
}

.history-status {
  flex-shrink: 0;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid transparent;
  border-radius: var(--radius-pill);
  padding: 3px 10px 3px 8px;
  font-size: 11px;
  line-height: 1.2;
  color: var(--subtitle-color);
  background: rgba(0, 0, 0, 0.04);
  text-transform: capitalize;
  font-weight: 500;
}

.status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.5);
  flex-shrink: 0;
}

.history-status.running,
.history-status.queued,
.history-status.canceling {
  color: var(--c-info);
  background: var(--c-info-soft);
  border-color: var(--c-info-border);
}

.history-status.running .status-dot,
.history-status.queued .status-dot,
.history-status.canceling .status-dot {
  animation: pulseDot 1.4s ease-in-out infinite;
}

.history-status.failed {
  color: var(--c-danger);
  background: var(--c-danger-soft);
  border-color: var(--c-danger-border);
}

.history-status.canceled {
  color: var(--c-warn);
  background: var(--c-warn-soft);
  border-color: var(--c-warn-border);
}

.history-status.succeeded,
.history-status.published {
  color: var(--c-success);
  background: var(--c-success-soft);
  border-color: var(--c-success-border);
}

@keyframes pulseDot {
  0%,
  100% {
    opacity: 1;
    transform: scale(1);
  }
  50% {
    opacity: 0.55;
    transform: scale(0.85);
  }
}

.repo-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  min-height: 24px;
}

.add-repo-footer {
  justify-content: space-between;
}

.placeholder-mode-toggle {
  visibility: hidden;
  pointer-events: none;
  height: 20px;
  display: inline-flex;
  gap: 3px;
  background: var(--input-bg, rgba(0, 0, 0, 0.04));
  border-radius: var(--radius-sm);
  padding: 3px;
  border: 1px solid var(--border-color);
  box-shadow: var(--shadow-sm);
}

.placeholder-btn {
  visibility: hidden;
  pointer-events: none;
}

.repo-meta {
  margin: 0;
  font-size: 12px;
  color: var(--subtitle-color);
  flex-shrink: 0;
  line-height: 1.4;
  display: inline-flex;
  align-items: center;
}

.repo-meta .time {
  opacity: 0.9;
}

.card-actions {
  display: flex;
  flex-direction: column;
  gap: 8px;
  flex-shrink: 0;
  align-self: stretch;
  align-items: center;
}

.action-group {
  display: flex;
  flex-direction: column;
  gap: 8px;
  align-items: center;
}

.enter-btn {
  width: 32px;
  height: 32px;
  min-width: 32px;
  flex-shrink: 0;
  border-radius: 50%;
  border: 1px solid var(--border-color);
  background: transparent;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  color: var(--secondary-text);
  transition: all 0.2s ease;
  margin-top: 0;
  font-size: 12px;
}

.enter-btn:hover:not(:disabled) {
  color: var(--text-color);
  border-color: rgba(0, 0, 0, 0.18);
  background: var(--card-bg);
  transform: translateY(-1px);
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
}

.enter-btn:disabled {
  cursor: not-allowed;
  opacity: 0.65;
}

.delete-btn {
  width: 28px;
  height: 28px;
  margin-top: auto;
  border-radius: 50%;
  border: 1px solid var(--border-color);
  background: transparent;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  color: var(--subtitle-color);
  transition: all 0.2s ease;
}

.delete-btn:hover:not(:disabled) {
  color: var(--c-danger);
  background: var(--c-danger-soft);
  border-color: var(--c-danger-border);
}

.delete-btn:disabled {
  cursor: not-allowed;
  opacity: 0.7;
}

.delete-btn.deleting {
  color: var(--text-color);
}

.repo-card:hover .enter-btn {
  background: var(--card-bg);
}

.add-btn {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  border: 1px solid var(--border-color);
  background: transparent;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  color: var(--text-color);
  transition: all 0.2s ease;
}

.repo-card:hover .add-btn {
  background: var(--card-bg);
}

.mode-selector-wrapper {
  flex-shrink: 0;
}

.mode-toggle {
  display: inline-flex;
  gap: 3px;
  background: var(--input-bg, rgba(0, 0, 0, 0.04));
  border-radius: var(--radius-sm);
  padding: 3px;
  border: 1px solid var(--border-color);
  box-shadow: var(--shadow-sm);
}

.mode-btn {
  flex: 1;
  padding: 4px 12px;
  border: none;
  background: transparent;
  border-radius: 6px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.3px;
  cursor: pointer;
  transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
  color: var(--subtitle-color);
  min-width: 44px;
  text-align: center;
  line-height: 1.4;
  height: 20px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.mode-btn.available {
  color: var(--text-color);
  opacity: 0.65;
}

.mode-btn.active {
  background: var(--card-bg);
  color: var(--text-color);
  opacity: 1;
  font-weight: 700;
  transform: translateY(-0.5px);
}

.mode-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
  color: var(--subtitle-color);
}

.mode-btn:not(:disabled):hover {
  opacity: 0.85;
  background: var(--hover-bg);
  transform: translateY(-0.5px);
}

.mode-btn.active:not(:disabled):hover {
  opacity: 1;
  background: var(--card-bg);
  transform: translateY(-0.5px);
}

.modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1500;
  background: rgba(0, 0, 0, 0.35);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
}

.confirm-dialog {
  width: min(420px, 100%);
  background: var(--card-bg);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-sm);
  box-shadow: var(--shadow-pop);
  padding: 22px;
  color: var(--text-color);
}

.confirm-dialog h2 {
  margin: 0 0 10px;
  font-size: 18px;
  line-height: 1.3;
}

.confirm-dialog p {
  margin: 0;
  font-size: 14px;
  line-height: 1.6;
  color: var(--secondary-text);
}

.dialog-actions {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 22px;
}

.cancel-btn,
.confirm-delete-btn {
  height: 34px;
  padding: 0 14px;
  border-radius: var(--radius-sm);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  border: 1px solid var(--border-color);
}

.cancel-btn {
  background: transparent;
  color: var(--text-color);
}

.confirm-delete-btn {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: var(--c-danger);
  border-color: var(--c-danger);
  color: white;
}

.cancel-btn:disabled,
.confirm-delete-btn:disabled {
  cursor: not-allowed;
  opacity: 0.65;
}
</style>

<template>
  <div class="history-page">
    <TopControls />

    <div class="history-container">
      <header class="history-header">
        <div class="header-text">
          <h1 class="title">Repositories</h1>
          <p class="subtitle">{{ visibleCount }} of {{ totalCount }} shown</p>
        </div>
        <button class="refresh-btn" :disabled="loading" aria-label="Refresh" @click="fetchHistory">
          <i :class="loading ? 'fas fa-spinner fa-spin' : 'fas fa-rotate-right'"></i>
        </button>
      </header>

      <div v-if="loading && !groupedWikis.length" class="status-text">Loading history...</div>

      <template v-else>
        <div v-if="error" class="status-text error">{{ error }}</div>
        <div v-if="notice" class="status-text notice">{{ notice }}</div>

        <!-- Toolbar: search + status filter + sort. Shown whenever history exists. -->
        <div v-if="totalCount > 0" class="toolbar">
          <div class="search-box">
            <i class="fas fa-magnifying-glass" aria-hidden="true"></i>
            <input
              v-model="searchQuery"
              type="search"
              placeholder="Search repositories"
              aria-label="Search repositories"
            />
          </div>
          <div class="toolbar-right">
            <div class="filters" role="tablist" aria-label="Status filters">
              <button
                v-for="filter in statusFilters"
                :key="filter.key"
                class="filter-btn"
                :class="{ active: statusFilter === filter.key }"
                @click="statusFilter = filter.key"
              >
                {{ filter.label }}
              </button>
            </div>
            <select v-model="sortKey" class="sort-select" aria-label="Sort repositories">
              <option value="recent">Recent</option>
              <option value="name">Name</option>
            </select>
          </div>
        </div>

        <!-- Empty state: no history at all (and not an error). -->
        <div v-if="totalCount === 0 && !error" class="empty-state">
          <i class="fas fa-folder-open empty-icon" aria-hidden="true"></i>
          <h2>No repositories yet</h2>
          <p>Generate documentation for a repository and it will show up here.</p>
          <button class="empty-action" @click="goHome">
            <i class="fas fa-plus" aria-hidden="true"></i>
            Add repo
          </button>
        </div>

        <!-- Empty state: history exists but nothing matches the current filters. -->
        <div v-else-if="totalCount > 0 && visibleCount === 0" class="empty-state">
          <i class="fas fa-magnifying-glass empty-icon" aria-hidden="true"></i>
          <h2>No repositories match</h2>
          <p>Try a different search or status filter.</p>
          <button class="empty-action" @click="clearFilters">Clear filters</button>
        </div>

        <!-- Repo grid. -->
        <div v-else-if="totalCount > 0" class="grid">
          <!-- Add repo tile -->
          <div
            class="repo-card add-repo-card"
            :class="{ 'fly-in': animateIn }"
            :style="animateIn ? { animationDelay: '0s' } : undefined"
            @click="goHome"
          >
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
            v-for="(entry, index) in visibleItems"
            :key="entry.key"
            class="repo-card"
            :class="[`status-${entry.view.statusClass}`, { 'fly-in': animateIn }]"
            :style="animateIn ? { animationDelay: `${(index + 1) * 0.05}s` } : undefined"
            @click="goDetail(entry.item)"
          >
            <div class="repo-main">
              <div class="repo-title-row">
                <h2 class="repo-name" :title="`${entry.item.owner} / ${entry.item.repo}`">
                  <span class="repo-owner">{{ entry.item.owner }}</span>
                  <span class="repo-sep">/</span>
                  <span class="repo-repo">{{ entry.item.repo }}</span>
                </h2>
                <span class="history-status" :class="entry.view.statusClass">
                  <span class="status-dot" aria-hidden="true"></span>
                  {{ entry.view.statusLabel }}
                </span>
              </div>
              <div class="repo-footer">
                <div class="mode-selector-wrapper">
                  <div class="mode-toggle">
                    <button
                      v-for="mode in DOC_MODES"
                      :key="mode"
                      class="mode-btn"
                      :class="{
                        active: entry.item.selectedMode === mode,
                        available: entry.item.modes.includes(mode),
                      }"
                      :disabled="!entry.item.modes.includes(mode)"
                      @click.stop="selectMode(entry.item, mode)"
                    >
                      {{ mode.toUpperCase() }}
                    </button>
                  </div>
                </div>
                <p class="repo-meta">
                  {{ entry.view.metaText }}
                </p>
              </div>
            </div>
            <div class="card-actions">
              <div class="action-group">
                <button
                  v-if="entry.view.currentTask"
                  class="enter-btn"
                  aria-label="View task"
                  title="View task"
                  @click.stop="openCurrentTask(entry.item)"
                >
                  <i class="fas fa-list"></i>
                </button>
                <button
                  v-if="entry.view.canRetry"
                  class="enter-btn"
                  :disabled="isRetrying(entry.view)"
                  aria-label="Retry task"
                  title="Retry task"
                  @click.stop="retryTask(entry.item)"
                >
                  <i
                    :class="isRetrying(entry.view) ? 'fas fa-spinner fa-spin' : 'fas fa-rotate'"
                  ></i>
                </button>
                <button
                  v-if="entry.item.currentInfo"
                  class="enter-btn"
                  aria-label="Open repo"
                  title="Open document"
                  @click.stop="openDocument(entry.item)"
                >
                  <i class="fas fa-arrow-right"></i>
                </button>
              </div>
              <button
                v-if="entry.view.canDelete"
                class="delete-btn"
                :class="{ deleting: isDeleting(entry.item) }"
                :disabled="isDeleting(entry.item)"
                :title="isDeleting(entry.item) ? entry.view.deletingLabel : entry.view.deleteLabel"
                :aria-label="entry.view.deleteLabel"
                @click.stop="openDeleteConfirm(entry.item)"
              >
                <i :class="isDeleting(entry.item) ? 'fas fa-spinner fa-spin' : 'fas fa-trash'"></i>
              </button>
            </div>
          </div>
        </div>
      </template>
    </div>

    <div v-if="deleteTarget" class="modal-backdrop" @click.self="closeDeleteConfirm">
      <div class="confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-title">
        <h2 id="delete-title">{{ deleteTargetView?.deleteDialogTitle }}</h2>
        <p>
          {{ deleteTargetView?.deleteDialogMessage }}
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
import { computed, nextTick, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import TopControls from '../components/TopControls.vue'
import {
  deleteRepoDocs,
  listDocs,
  listGenerationTasks,
  retryGenerationTask,
  type BaseResponse,
} from '../utils/request'
import { buildRepoDetailLocation } from '../utils/repoRoute'
import {
  deriveCardView,
  DOC_MODES,
  getCurrentTask,
  groupRepoHistory,
  isActiveTask,
  matchesSearch,
  repoKey,
  sortItems,
  type CardView,
  type DocMode,
  type GroupedWikiItem,
  type SortKey,
  type StatusFilter,
  type WikiItem,
} from '../utils/historyView'

interface ListData {
  wikis: WikiItem[]
  total_wikis: number
}

interface HistoryEntry {
  key: string
  item: GroupedWikiItem
  view: CardView
}

const router = useRouter()
const groupedWikis = ref<GroupedWikiItem[]>([])
const loading = ref(false)
const error = ref('')
const notice = ref('')
const deletingKeys = ref<Set<string>>(new Set())
const retryingTaskId = ref<string | null>(null)
const deleteTarget = ref<GroupedWikiItem | null>(null)
const animateIn = ref(true)

const searchQuery = ref('')
const statusFilter = ref<StatusFilter>('all')
const sortKey = ref<SortKey>('recent')

const statusFilters: Array<{ key: StatusFilter; label: string }> = [
  { key: 'all', label: 'All' },
  { key: 'active', label: 'Active' },
  { key: 'published', label: 'Published' },
  { key: 'failed', label: 'Failed' },
]

const totalCount = computed(() => groupedWikis.value.length)

const visibleItems = computed<HistoryEntry[]>(() => {
  const searched = groupedWikis.value.filter((item) => matchesSearch(item, searchQuery.value))
  const sorted = sortItems(searched, sortKey.value)
  const entries = sorted.map((item) => ({
    key: repoKey(item.platform, item.owner, item.repo),
    item,
    view: deriveCardView(item),
  }))
  return statusFilter.value === 'all'
    ? entries
    : entries.filter((entry) => entry.view.statusBucket === statusFilter.value)
})

const visibleCount = computed(() => visibleItems.value.length)

const deleteTargetView = computed(() =>
  deleteTarget.value ? deriveCardView(deleteTarget.value) : null
)

const fetchHistory = async () => {
  loading.value = true
  error.value = ''
  notice.value = ''
  try {
    const [docsRes, tasksRes] = await Promise.all([
      listDocs() as Promise<BaseResponse<ListData>>,
      listGenerationTasks(100),
    ])
    if (docsRes.code !== 200) {
      throw new Error(docsRes.message || 'Failed to load history')
    }
    if (tasksRes.code !== 200) {
      throw new Error(tasksRes.message || 'Failed to load generation tasks')
    }
    groupedWikis.value = groupRepoHistory(docsRes.data?.wikis || [], tasksRes.data?.tasks || [])
  } catch (err) {
    console.error(err)
    error.value = '加载历史仓库失败，请稍后重试。'
  } finally {
    loading.value = false
  }
}

const selectMode = (item: GroupedWikiItem, mode: DocMode) => {
  if (!item.modes.includes(mode)) return
  item.selectedMode = mode
  item.currentInfo = item.allModes[mode] || null
}

const goDetail = (item: GroupedWikiItem) => {
  const task = getCurrentTask(item)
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
  const task = getCurrentTask(item)
  if (task) openTask(task.task_id)
}

const goHome = () => {
  router.push({ name: 'Home' })
}

const clearFilters = () => {
  searchQuery.value = ''
  statusFilter.value = 'all'
}

const isDeleting = (item: GroupedWikiItem | null) =>
  item ? deletingKeys.value.has(repoKey(item.platform, item.owner, item.repo)) : false

const isRetrying = (view: CardView) => view.currentTask?.task_id === retryingTaskId.value

const retryTask = async (item: GroupedWikiItem) => {
  const task = getCurrentTask(item)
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

onMounted(async () => {
  await fetchHistory()
  await nextTick()
  // Play the fly-in once on first load; later filter/search/sort re-renders
  // must not replay the animation.
  window.setTimeout(() => {
    animateIn.value = false
  }, 600)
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

.history-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: var(--space-4);
  margin-bottom: 18px;
}

.title {
  font-size: 24px;
  font-weight: 600;
  margin: 0 0 4px;
  line-height: 1.3;
}

.subtitle {
  margin: 0;
  font-size: 13px;
  color: var(--subtitle-color);
}

.refresh-btn {
  width: 36px;
  height: 36px;
  flex-shrink: 0;
  border-radius: 50%;
  border: 1px solid var(--border-color);
  background: var(--card-bg);
  color: var(--text-color);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: all 0.2s ease;
}

.refresh-btn:hover:not(:disabled) {
  border-color: rgba(0, 0, 0, 0.18);
  background: var(--hover-bg, var(--card-bg));
  transform: translateY(-1px);
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
}

.refresh-btn:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

.toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 20px;
}

.toolbar-right {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.search-box {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  height: 34px;
  padding: 0 12px;
  border: 1px solid var(--border-color);
  border-radius: var(--radius-sm);
  background: var(--input-bg);
  color: var(--subtitle-color);
  flex: 1 1 220px;
  min-width: 200px;
  max-width: 360px;
}

.search-box i {
  font-size: 12px;
}

.search-box input {
  border: none;
  background: transparent;
  outline: none;
  color: var(--text-color);
  font-size: 13px;
  width: 100%;
}

.search-box input::placeholder {
  color: var(--subtitle-color);
}

.filters {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.filter-btn {
  height: 34px;
  padding: 0 14px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-color);
  background: transparent;
  color: var(--text-color);
  cursor: pointer;
  font-size: 13px;
  transition: all 0.2s ease;
}

.filter-btn:hover:not(.active) {
  background: var(--hover-bg, rgba(0, 0, 0, 0.04));
  border-color: rgba(0, 0, 0, 0.15);
}

.filter-btn.active {
  background: var(--card-bg);
  font-weight: 700;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
}

.sort-select {
  height: 34px;
  padding: 0 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-color);
  background: var(--input-bg);
  color: var(--text-color);
  font-size: 13px;
  cursor: pointer;
}

.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  gap: 12px;
  padding: 64px 24px;
  color: var(--subtitle-color);
}

.empty-icon {
  font-size: 32px;
  opacity: 0.5;
}

.empty-state h2 {
  margin: 0;
  font-size: 18px;
  color: var(--text-color);
}

.empty-state p {
  margin: 0;
  font-size: 14px;
  max-width: 380px;
  line-height: 1.5;
}

.empty-action {
  margin-top: 6px;
  height: 36px;
  padding: 0 16px;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-color);
  background: var(--card-bg);
  color: var(--text-color);
  cursor: pointer;
  font-size: 13px;
  font-weight: 600;
  transition: all 0.2s ease;
}

.empty-action:hover {
  border-color: rgba(0, 0, 0, 0.18);
  transform: translateY(-1px);
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
}

.status-text {
  font-size: 14px;
  color: var(--subtitle-color);
  padding: 40px 0;
}

.status-text.error {
  color: #ff6b6b;
  padding: 12px 0 20px;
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

@media (max-width: 560px) {
  .toolbar {
    flex-direction: column;
    align-items: stretch;
  }

  .search-box {
    max-width: none;
  }

  .toolbar-right {
    justify-content: space-between;
  }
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
  overflow: hidden;
}

.repo-card.fly-in {
  opacity: 0;
  animation: flyIn 0.4s ease-out forwards;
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

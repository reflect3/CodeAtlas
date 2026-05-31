<template>
  <div class="task-detail-page">
    <TopControls />

    <main class="task-detail-container">
      <header class="detail-header">
        <button class="back-btn" title="Back to tasks" @click="goTasks">
          <i class="fas fa-arrow-left"></i>
        </button>
        <div class="header-main">
          <h1>{{ repoTitle }}</h1>
          <p>{{ taskId }}</p>
        </div>
        <span v-if="task" class="status-pill" :class="statusClass">
          <span class="status-dot" aria-hidden="true"></span>
          {{ statusLabel }}
        </span>
      </header>

      <div v-if="error" class="notice error">{{ error }}</div>
      <div v-if="task?.logs_truncated" class="notice">仅展示最近日志</div>

      <section v-if="task" class="overview" :class="`status-${statusClass}`">
        <div class="overview-main">
          <div class="progress-row">
            <strong>{{ task.runtime_snapshot.progress }}%</strong>
            <span>{{ task.runtime_snapshot.stage }}</span>
          </div>
          <div class="progress-track">
            <div
              class="progress-fill"
              :style="{ width: `${task.runtime_snapshot.progress}%` }"
            ></div>
          </div>
          <p class="message">
            {{
              task.runtime_snapshot.error?.message || task.runtime_snapshot.message || 'Waiting.'
            }}
          </p>
          <div class="meta-grid">
            <span>{{ task.request_snapshot.normalized_request.platform }}</span>
            <span>{{ task.request_snapshot.normalized_request.doc_mode.toUpperCase() }}</span>
            <span>{{ task.request_snapshot.normalized_request.quality_mode }}</span>
            <span>{{ formatTime(task.runtime_snapshot.updated_at) }}</span>
          </div>
        </div>

        <div class="actions">
          <button
            v-if="canCancel"
            class="action-btn"
            :disabled="task.runtime_snapshot.cancel_requested || busy"
            @click="cancelTask"
          >
            <i
              :class="
                task.runtime_snapshot.cancel_requested || busy
                  ? 'fas fa-spinner fa-spin'
                  : 'fas fa-ban'
              "
            ></i>
            {{ task.runtime_snapshot.cancel_requested ? '正在取消...' : 'Cancel' }}
          </button>
          <button v-if="canRetry" class="action-btn" :disabled="busy" @click="retryTask">
            <i :class="busy ? 'fas fa-spinner fa-spin' : 'fas fa-rotate'"></i>
            Retry
          </button>
          <button
            v-if="task.runtime_snapshot.status === 'succeeded'"
            class="primary-btn"
            @click="openDocument"
          >
            <i class="fas fa-book-open"></i>
            Open document
          </button>
        </div>
      </section>

      <section v-if="task" class="content-grid">
        <article class="panel logs-panel">
          <header>
            <h2>Logs</h2>
            <span>{{ events.length }} events</span>
          </header>
          <ul class="logs">
            <li v-for="(log, index) in displayLogs" :key="`${index}-${log}`">
              {{ log }}
            </li>
          </ul>
        </article>

        <article class="panel preview-panel">
          <header>
            <h2>Preview</h2>
            <span v-if="partialFiles.length">未发布部分产物</span>
          </header>
          <p v-if="showPartialNotice" class="partial-notice">
            这是未发布的部分产物，生成成功发布后会切换为正式文档。
          </p>
          <div v-if="partialFiles.length" class="file-list">
            <a
              v-for="file in partialFiles"
              :key="file.path"
              :href="resolveBackendStaticUrl(file.url)"
              target="_blank"
              rel="noopener"
            >
              {{ file.path }}
            </a>
          </div>
          <p v-else class="empty-preview">
            {{ isActive ? 'Partial wiki is not available yet.' : 'No partial artifact.' }}
          </p>
        </article>
      </section>
    </main>
  </div>
</template>

<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import TopControls from '../components/TopControls.vue'
import {
  cancelGenerationTask,
  getGenerationTask,
  getPartialWiki,
  resolveBackendStaticUrl,
  retryGenerationTask,
  streamGenerationTaskEvents,
  type FileInfo,
  type GenerationTaskEvent,
  type TaskDetail,
} from '../utils/request'
import { buildRepoDetailLocation } from '../utils/repoRoute'

const route = useRoute()
const router = useRouter()
const taskId = computed(() => String(route.params.taskId || ''))
const task = ref<TaskDetail | null>(null)
const events = ref<GenerationTaskEvent[]>([])
const partialFiles = ref<FileInfo[]>([])
const error = ref('')
const busy = ref(false)
const lastSeq = ref(0)
const streamController = ref<AbortController | null>(null)
const partialTimer = ref<ReturnType<typeof setInterval> | null>(null)
const pollTimer = ref<ReturnType<typeof setInterval> | null>(null)
const streamFailures = ref(0)
let loadToken = 0

const isTerminalStatus = (status?: TaskDetail['runtime_snapshot']['status'] | null) =>
  status === 'succeeded' || status === 'failed' || status === 'canceled'

const stopStream = () => {
  streamController.value?.abort()
  streamController.value = null
}

const stopPartialPolling = () => {
  if (partialTimer.value) {
    clearInterval(partialTimer.value)
    partialTimer.value = null
  }
}

const resetLiveState = () => {
  stopStream()
  stopPartialPolling()
  stopPollingFallback()
  events.value = []
  partialFiles.value = []
  lastSeq.value = 0
  streamFailures.value = 0
}

const stopPollingFallback = () => {
  if (pollTimer.value) {
    clearInterval(pollTimer.value)
    pollTimer.value = null
  }
}

const repoTitle = computed(() => {
  const req = task.value?.request_snapshot.normalized_request
  return req ? `${req.owner} / ${req.repo}` : 'Task detail'
})

const isActive = computed(() => {
  const status = task.value?.runtime_snapshot.status
  return status === 'queued' || status === 'running'
})

const canCancel = computed(() => {
  const status = task.value?.runtime_snapshot.status
  return status === 'queued' || status === 'running'
})

const canRetry = computed(() => {
  const status = task.value?.runtime_snapshot.status
  return status === 'failed' || status === 'canceled'
})

const showPartialNotice = computed(
  () => task.value?.runtime_snapshot.status === 'running' && partialFiles.value.length > 0
)

const statusLabel = computed(() => {
  if (!task.value) return ''
  if (
    task.value.runtime_snapshot.status === 'running' &&
    task.value.runtime_snapshot.cancel_requested
  ) {
    return '正在取消'
  }
  if (
    task.value.runtime_snapshot.status === 'queued' &&
    task.value.runtime_snapshot.queue_position
  ) {
    return `queued #${task.value.runtime_snapshot.queue_position}`
  }
  return task.value.runtime_snapshot.status
})

const statusClass = computed(() => {
  if (!task.value) return ''
  if (
    task.value.runtime_snapshot.status === 'running' &&
    task.value.runtime_snapshot.cancel_requested
  ) {
    return 'canceling'
  }
  return task.value.runtime_snapshot.status
})

const displayLogs = computed(() => {
  const lines = [...(task.value?.recent_logs || [])]
  for (const event of events.value) {
    const message = event.data?.message
    if (typeof message === 'string' && message && !lines.includes(message)) {
      lines.push(message)
    }
  }
  return lines.slice(-80)
})

const fetchTask = async (targetTaskId = taskId.value) => {
  const res = await getGenerationTask(targetTaskId)
  if (res.code !== 200) throw new Error(res.message || 'Failed to load task')
  if (targetTaskId !== taskId.value) return
  task.value = res.data
  lastSeq.value = Math.max(lastSeq.value, res.data.runtime_snapshot.seq || 0)
  if (isTerminalStatus(res.data.runtime_snapshot.status)) {
    stopPartialPolling()
    stopPollingFallback()
  }
}

const applyEvent = (
  event: GenerationTaskEvent | { event: 'ping'; data: Record<string, unknown> }
) => {
  if (event.event === 'ping') return
  const taskEvent = event as GenerationTaskEvent
  if (taskEvent.seq) lastSeq.value = Math.max(lastSeq.value, taskEvent.seq)
  events.value = [...events.value, taskEvent].slice(-300)

  const data = taskEvent.data || {}
  if (taskEvent.event === 'task_snapshot' && data.runtime_snapshot && task.value) {
    task.value = {
      ...task.value,
      runtime_snapshot: data.runtime_snapshot as TaskDetail['runtime_snapshot'],
    }
    if (isTerminalStatus(task.value.runtime_snapshot.status)) {
      stopPartialPolling()
      stopPollingFallback()
    }
  }
  if (
    typeof data.status === 'string' &&
    isTerminalStatus(data.status as TaskDetail['runtime_snapshot']['status'])
  ) {
    stopPartialPolling()
    stopPollingFallback()
  }
  if (['task_update', 'task_progress', 'task_done', 'task_error'].includes(taskEvent.event)) {
    void fetchTask().catch((err) => console.debug('task refresh after event failed', err))
  }
}

const startStream = async () => {
  streamController.value?.abort()
  const streamTaskId = taskId.value
  const controller = new AbortController()
  streamController.value = controller
  try {
    await streamGenerationTaskEvents(
      streamTaskId,
      (event) => {
        if (streamTaskId === taskId.value) applyEvent(event)
      },
      {
        afterSeq: lastSeq.value,
        signal: controller.signal,
      }
    )
    streamFailures.value = 0
  } catch (err) {
    if (controller.signal.aborted) return
    streamFailures.value += 1
    console.debug('task stream disconnected', err)
    if (streamFailures.value >= 3) {
      startPollingFallback()
      return
    }
    window.setTimeout(() => {
      if (isActive.value && streamTaskId === taskId.value) void startStream()
    }, 1000 * streamFailures.value)
  }
}

const startPollingFallback = () => {
  if (pollTimer.value) return
  const fallbackTaskId = taskId.value
  pollTimer.value = setInterval(() => {
    void fetchTask(fallbackTaskId).catch((err) => console.debug('task poll failed', err))
  }, 2500)
}

const fetchPartial = async () => {
  const partialTaskId = taskId.value
  const status = task.value?.runtime_snapshot.status
  if (status !== 'running') {
    if (isTerminalStatus(status)) stopPartialPolling()
    partialFiles.value = []
    return
  }
  try {
    const res = await getPartialWiki(partialTaskId)
    if (partialTaskId !== taskId.value) return
    partialFiles.value = res.data.files || []
    if (isTerminalStatus(res.data.status)) {
      stopPartialPolling()
      void fetchTask().catch((err) =>
        console.debug('task refresh after partial terminal status failed', err)
      )
    }
  } catch (err) {
    console.debug('partial wiki unavailable', err)
    if (partialTaskId === taskId.value) {
      partialFiles.value = []
    }
  }
}

const startPartialPolling = () => {
  if (!isActive.value) return
  if (partialTimer.value) clearInterval(partialTimer.value)
  const pollingTaskId = taskId.value
  partialTimer.value = setInterval(() => {
    if (pollingTaskId === taskId.value) void fetchPartial()
  }, 4000)
}

const loadCurrentTask = async (nextTaskId = taskId.value) => {
  const token = ++loadToken
  resetLiveState()
  task.value = null
  error.value = ''
  if (!nextTaskId) {
    error.value = 'Missing task id.'
    return
  }
  try {
    await fetchTask(nextTaskId)
    if (token !== loadToken || nextTaskId !== taskId.value) return
    if (isActive.value) {
      void startStream()
      startPartialPolling()
      void fetchPartial()
    }
  } catch (err) {
    console.error(err)
    if (token === loadToken && nextTaskId === taskId.value) {
      error.value = err instanceof Error ? err.message : 'Failed to load task.'
    }
  }
}

const cancelTask = async () => {
  busy.value = true
  try {
    const res = await cancelGenerationTask(taskId.value)
    task.value = res.data
  } finally {
    busy.value = false
  }
}

const retryTask = async () => {
  busy.value = true
  try {
    const res = await retryGenerationTask(taskId.value)
    await router.replace({ name: 'TaskDetail', params: { taskId: res.data.task_id } })
  } finally {
    busy.value = false
  }
}

const openDocument = () => {
  const req = task.value?.request_snapshot.normalized_request
  if (!req) return
  router.push(
    buildRepoDetailLocation({
      owner: req.owner,
      repo: req.repo,
      mode: req.doc_mode,
      platform: req.platform,
      source: 'history',
    })
  )
}

const goTasks = () => {
  router.push({ name: 'Tasks' })
}

const formatTime = (value: string) => {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

watch(
  taskId,
  (nextTaskId) => {
    void loadCurrentTask(nextTaskId)
  },
  {
    immediate: true,
  }
)

onUnmounted(() => {
  loadToken += 1
  stopStream()
  stopPartialPolling()
  stopPollingFallback()
})
</script>

<style scoped>
.task-detail-page {
  min-height: 100vh;
  background: var(--container-bg);
  color: var(--text-color);
}

.task-detail-container {
  max-width: var(--page-max);
  margin: 0 auto;
  padding: var(--controls-clearance) var(--page-pad-x) var(--space-10);
}

.detail-header,
.overview,
.content-grid,
.panel header,
.actions {
  display: flex;
  gap: var(--space-4);
}

.detail-header {
  align-items: center;
  margin-bottom: 18px;
}

.header-main {
  flex: 1;
  min-width: 0;
}

.header-main h1 {
  margin: 0 0 2px;
  font-size: 22px;
  line-height: 1.3;
}

.header-main p,
.message,
.meta-grid,
.panel header span,
.empty-preview,
.notice {
  margin: 0;
  color: var(--subtitle-color);
  font-size: 13px;
}

.back-btn,
.action-btn,
.primary-btn {
  height: 36px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-color);
  background: var(--card-bg);
  color: var(--text-color);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  cursor: pointer;
  transition: all 0.2s ease;
}

.back-btn {
  width: 36px;
  border-radius: 50%;
}

.action-btn,
.primary-btn {
  padding: 0 14px;
  font-weight: 500;
}

.primary-btn {
  background: var(--c-info);
  border-color: var(--c-info);
  color: #fff;
}

.back-btn:hover:not(:disabled),
.action-btn:hover:not(:disabled) {
  border-color: rgba(0, 0, 0, 0.18);
  background: var(--hover-bg, var(--card-bg));
  transform: translateY(-1px);
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
}

.primary-btn:hover:not(:disabled) {
  background: #1d4ed8;
  border-color: #1d4ed8;
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
}

.action-btn:disabled {
  cursor: not-allowed;
  opacity: 0.6;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid transparent;
  border-radius: var(--radius-pill);
  padding: 4px 11px 4px 9px;
  font-size: 12px;
  font-weight: 500;
  line-height: 1.2;
  color: var(--subtitle-color);
  background: rgba(0, 0, 0, 0.04);
  text-transform: capitalize;
}

.status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.5);
  flex-shrink: 0;
}

.status-pill.running,
.status-pill.queued,
.status-pill.canceling {
  color: var(--c-info);
  background: var(--c-info-soft);
  border-color: var(--c-info-border);
}

.status-pill.running .status-dot,
.status-pill.queued .status-dot,
.status-pill.canceling .status-dot {
  animation: pulseDot 1.4s ease-in-out infinite;
}

.status-pill.failed {
  color: var(--c-danger);
  background: var(--c-danger-soft);
  border-color: var(--c-danger-border);
}

.status-pill.canceled {
  color: var(--c-warn);
  background: var(--c-warn-soft);
  border-color: var(--c-warn-border);
}

.status-pill.succeeded {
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

.overview,
.panel {
  background: var(--card-bg);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  padding: 18px 20px;
  box-shadow: var(--shadow-sm);
}

.overview {
  position: relative;
  overflow: hidden;
  justify-content: space-between;
  margin-bottom: 16px;
  padding-left: 24px;
}

.overview::before {
  content: '';
  position: absolute;
  left: 0;
  top: 14px;
  bottom: 14px;
  width: 3px;
  border-radius: 0 3px 3px 0;
  background: var(--accent-color, transparent);
  opacity: 0.85;
}

.overview.status-failed {
  --accent-color: var(--c-danger-accent);
}
.overview.status-canceled {
  --accent-color: var(--c-warn-accent);
}
.overview.status-running,
.overview.status-queued,
.overview.status-canceling {
  --accent-color: var(--c-info-accent);
}
.overview.status-succeeded {
  --accent-color: var(--c-success-accent);
}

.overview-main {
  flex: 1;
  min-width: 0;
}

.progress-row,
.meta-grid {
  display: flex;
  gap: 10px;
  align-items: center;
  flex-wrap: wrap;
}

.progress-track {
  height: 6px;
  border-radius: var(--radius-pill);
  background: var(--hover-bg);
  overflow: hidden;
  margin: 10px 0;
}

.progress-fill {
  height: 100%;
  background: var(--c-info-accent);
  transition:
    width 0.3s ease,
    background-color 0.2s ease;
}

.overview.status-failed .progress-fill {
  background: var(--c-danger-accent);
}
.overview.status-canceled .progress-fill {
  background: var(--c-warn-accent);
}
.overview.status-succeeded .progress-fill {
  background: var(--c-success-accent);
}
.overview.status-canceling .progress-fill {
  background: #94a3b8;
}

.content-grid {
  align-items: stretch;
}

.panel {
  flex: 1;
  min-width: 0;
}

.panel header {
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}

.panel h2 {
  margin: 0;
  font-size: 16px;
}

.logs {
  list-style: none;
  display: grid;
  gap: 8px;
  max-height: 460px;
  overflow: auto;
}

.logs li {
  font-size: 13px;
  color: var(--secondary-text);
  border-bottom: 1px solid var(--border-color);
  padding-bottom: 8px;
}

.partial-notice {
  margin: 0 0 12px;
  color: var(--secondary-text);
  font-size: 13px;
}

.file-list {
  display: grid;
  gap: 8px;
}

.file-list a {
  color: var(--text-color);
  text-decoration: none;
  border-bottom: 1px solid var(--border-color);
  padding-bottom: 8px;
}

.notice {
  padding: 10px 0;
}

.notice.error {
  color: var(--c-danger);
}

@media (max-width: 760px) {
  .overview,
  .content-grid {
    flex-direction: column;
  }

  .actions {
    flex-wrap: wrap;
  }
}
</style>

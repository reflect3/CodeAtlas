<template>
  <div class="tasks-page">
    <TopControls />

    <main class="tasks-container">
      <header class="tasks-header">
        <div>
          <h1>Tasks</h1>
          <p>{{ totalTasks }} total · {{ filteredTasks.length }} shown</p>
        </div>
        <button class="refresh-btn" :disabled="loading" @click="fetchTasks">
          <i :class="loading ? 'fas fa-spinner fa-spin' : 'fas fa-rotate-right'"></i>
        </button>
      </header>

      <div class="filters" role="tablist" aria-label="Task status filters">
        <button
          v-for="status in filters"
          :key="status"
          class="filter-btn"
          :class="{ active: selectedStatus === status }"
          @click="selectedStatus = status"
        >
          {{ status === 'all' ? 'All' : status }}
        </button>
      </div>

      <div v-if="error" class="status-text error">{{ error }}</div>
      <div v-else-if="loading" class="status-text">Loading tasks...</div>
      <div v-else-if="!filteredTasks.length" class="status-text">No tasks found.</div>

      <section v-else class="task-list">
        <article
          v-for="task in filteredTasks"
          :key="task.task_id"
          class="task-card"
          :class="`status-${statusClass(task)}`"
        >
          <div class="task-main" @click="openTask(task.task_id)">
            <div class="task-title-row">
              <h2>
                {{ task.request_snapshot.normalized_request.owner }} /
                {{ task.request_snapshot.normalized_request.repo }}
              </h2>
              <span class="status-pill" :class="statusClass(task)">
                <span class="status-dot" aria-hidden="true"></span>
                {{ statusLabel(task) }}
              </span>
            </div>

            <div class="task-meta">
              <span>{{ task.request_snapshot.normalized_request.platform }}</span>
              <span>{{ task.request_snapshot.normalized_request.doc_mode.toUpperCase() }}</span>
              <span>{{ task.request_snapshot.normalized_request.quality_mode }}</span>
              <span>{{ task.runtime_snapshot.stage }}</span>
            </div>

            <div class="progress-track" aria-hidden="true">
              <div
                class="progress-fill"
                :style="{ width: `${task.runtime_snapshot.progress}%` }"
              ></div>
            </div>

            <p class="task-message">
              {{
                task.runtime_snapshot.error?.message || task.runtime_snapshot.message || 'Waiting.'
              }}
            </p>

            <time>{{ formatTime(task.runtime_snapshot.updated_at) }}</time>
          </div>

          <div class="task-actions">
            <button class="icon-btn" title="View task" @click="openTask(task.task_id)">
              <i class="fas fa-arrow-right"></i>
            </button>
            <button
              v-if="canCancel(task)"
              class="icon-btn"
              :disabled="task.runtime_snapshot.cancel_requested || busyTaskId === task.task_id"
              :title="task.runtime_snapshot.cancel_requested ? 'Canceling' : 'Cancel task'"
              @click="cancelTask(task.task_id)"
            >
              <i
                :class="
                  busyTaskId === task.task_id || task.runtime_snapshot.cancel_requested
                    ? 'fas fa-spinner fa-spin'
                    : 'fas fa-ban'
                "
              ></i>
            </button>
            <button
              v-if="canRetry(task)"
              class="icon-btn"
              :disabled="busyTaskId === task.task_id"
              title="Retry task"
              @click="retryTask(task.task_id)"
            >
              <i
                :class="busyTaskId === task.task_id ? 'fas fa-spinner fa-spin' : 'fas fa-rotate'"
              ></i>
            </button>
            <button
              v-if="task.runtime_snapshot.status === 'succeeded'"
              class="icon-btn"
              title="Open document"
              @click="openDocument(task)"
            >
              <i class="fas fa-book-open"></i>
            </button>
          </div>
        </article>
      </section>
    </main>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import TopControls from '../components/TopControls.vue'
import {
  cancelGenerationTask,
  listGenerationTasks,
  retryGenerationTask,
  type TaskStatus,
  type TaskSummary,
} from '../utils/request'
import { buildRepoDetailLocation } from '../utils/repoRoute'

const router = useRouter()
const filters: Array<TaskStatus | 'all'> = [
  'all',
  'queued',
  'running',
  'succeeded',
  'failed',
  'canceled',
]
const selectedStatus = ref<TaskStatus | 'all'>('all')
const tasks = ref<TaskSummary[]>([])
const loading = ref(false)
const error = ref('')
const totalTasks = ref(0)
const busyTaskId = ref<string | null>(null)

const filteredTasks = computed(() =>
  selectedStatus.value === 'all'
    ? tasks.value
    : tasks.value.filter((task) => task.runtime_snapshot.status === selectedStatus.value)
)

const fetchTasks = async () => {
  loading.value = true
  error.value = ''
  try {
    const res = await listGenerationTasks(100)
    if (res.code !== 200) throw new Error(res.message || 'Failed to load tasks')
    tasks.value = res.data.tasks || []
    totalTasks.value = res.data.total_tasks || tasks.value.length
  } catch (err) {
    console.error(err)
    error.value = err instanceof Error ? err.message : 'Failed to load tasks.'
  } finally {
    loading.value = false
  }
}

const statusLabel = (task: TaskSummary) => {
  if (task.runtime_snapshot.status === 'running' && task.runtime_snapshot.cancel_requested) {
    return 'canceling'
  }
  if (task.runtime_snapshot.status === 'queued' && task.runtime_snapshot.queue_position) {
    return `queued #${task.runtime_snapshot.queue_position}`
  }
  return task.runtime_snapshot.status
}

const statusClass = (task: TaskSummary) => {
  if (task.runtime_snapshot.status === 'running' && task.runtime_snapshot.cancel_requested) {
    return 'canceling'
  }
  return task.runtime_snapshot.status
}

const canCancel = (task: TaskSummary) =>
  task.runtime_snapshot.status === 'queued' || task.runtime_snapshot.status === 'running'

const canRetry = (task: TaskSummary) =>
  task.runtime_snapshot.status === 'failed' || task.runtime_snapshot.status === 'canceled'

const openTask = (taskId: string) => {
  router.push({ name: 'TaskDetail', params: { taskId } })
}

const openDocument = (task: TaskSummary) => {
  const req = task.request_snapshot.normalized_request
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

const cancelTask = async (taskId: string) => {
  busyTaskId.value = taskId
  try {
    await cancelGenerationTask(taskId)
    await fetchTasks()
  } finally {
    busyTaskId.value = null
  }
}

const retryTask = async (taskId: string) => {
  busyTaskId.value = taskId
  try {
    const res = await retryGenerationTask(taskId)
    const newTaskId = res.data.task_id
    router.push({ name: 'TaskDetail', params: { taskId: newTaskId } })
  } finally {
    busyTaskId.value = null
  }
}

const formatTime = (value: string) => {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

onMounted(() => {
  void fetchTasks()
})
</script>

<style scoped>
.tasks-page {
  min-height: 100vh;
  background: var(--container-bg);
  color: var(--text-color);
}

.tasks-container {
  max-width: var(--page-max);
  margin: 0 auto;
  padding: var(--controls-clearance) var(--page-pad-x) var(--space-10);
}

.tasks-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: var(--space-4);
  margin-bottom: 18px;
}

.tasks-header h1 {
  margin: 0 0 4px;
  font-size: 24px;
  line-height: 1.3;
}

.tasks-header p,
.task-message,
.task-main time,
.status-text {
  margin: 0;
  color: var(--subtitle-color);
  font-size: 13px;
}

.refresh-btn,
.icon-btn {
  width: 36px;
  height: 36px;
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

.refresh-btn:hover:not(:disabled),
.icon-btn:hover:not(:disabled) {
  border-color: rgba(0, 0, 0, 0.18);
  background: var(--hover-bg, var(--card-bg));
  transform: translateY(-1px);
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
}

.refresh-btn:disabled,
.icon-btn:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

.filters {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  margin-bottom: 18px;
}

.filter-btn {
  height: 30px;
  padding: 0 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-color);
  background: transparent;
  color: var(--text-color);
  cursor: pointer;
  text-transform: capitalize;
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

.task-list {
  display: grid;
  gap: 12px;
}

.task-card {
  position: relative;
  display: flex;
  justify-content: space-between;
  gap: var(--space-4);
  padding: 18px 22px 18px 26px;
  border: 1px solid var(--border-color);
  border-radius: var(--radius-lg);
  background: var(--card-bg);
  overflow: hidden;
  transition:
    transform 0.2s ease,
    box-shadow 0.2s ease,
    border-color 0.2s ease;
  box-shadow: var(--shadow-card);
}

.task-card::before {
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

.task-card.status-failed {
  --accent-color: var(--c-danger-accent);
}
.task-card.status-canceled {
  --accent-color: var(--c-warn-accent);
}
.task-card.status-running,
.task-card.status-queued,
.task-card.status-canceling {
  --accent-color: var(--c-info-accent);
}
.task-card.status-succeeded {
  --accent-color: var(--c-success-accent);
}

.task-card:hover {
  transform: translateY(-2px);
  border-color: rgba(0, 0, 0, 0.1);
  box-shadow: var(--shadow-card-hover);
}

.task-card:hover::before {
  top: 8px;
  bottom: 8px;
  opacity: 1;
}

.task-main {
  flex: 1;
  min-width: 0;
  cursor: pointer;
}

.task-title-row,
.task-meta,
.task-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.task-title-row {
  justify-content: space-between;
  margin-bottom: 8px;
}

.task-title-row h2 {
  margin: 0;
  min-width: 0;
  font-size: 16px;
  line-height: 1.35;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.task-meta {
  flex-wrap: wrap;
  margin-bottom: 12px;
  color: var(--secondary-text);
  font-size: 12px;
}

.status-pill {
  flex-shrink: 0;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid transparent;
  border-radius: var(--radius-pill);
  padding: 3px 10px 3px 8px;
  font-size: 11px;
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

.progress-track {
  height: 5px;
  border-radius: var(--radius-pill);
  background: var(--hover-bg);
  overflow: hidden;
  margin-bottom: 10px;
}

.progress-fill {
  height: 100%;
  background: var(--c-info-accent);
  transition:
    width 0.3s ease,
    background-color 0.2s ease;
}

.task-card.status-failed .progress-fill {
  background: var(--c-danger-accent);
}
.task-card.status-canceled .progress-fill {
  background: var(--c-warn-accent);
}
.task-card.status-succeeded .progress-fill {
  background: var(--c-success-accent);
}
.task-card.status-canceling .progress-fill {
  background: #94a3b8;
}

.task-message {
  margin-bottom: 6px;
}

.status-text {
  padding: 28px 0;
}

.status-text.error {
  color: var(--c-danger);
}

@media (max-width: 640px) {
  .task-card,
  .task-title-row {
    align-items: flex-start;
    flex-direction: column;
  }
}
</style>

<template>
  <div class="history-page">
    <TopControls />

    <div class="history-container">
      <header class="history-header">
        <h1 class="title">Which repo would you like to understand?</h1>
        <p class="subtitle">Browse repositories that already have generated documentation.</p>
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
            :key="`${item.owner}/${item.repo}`"
            class="repo-card"
            :style="{ animationDelay: `${(index + 1) * 0.05}s` }"
            @click="goDetail(item)"
          >
            <div class="repo-main">
              <h2 class="repo-name" :title="`${item.owner} / ${item.repo}`">
                {{ item.owner }} / {{ item.repo }}
              </h2>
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
                  {{ item.currentInfo?.total_files || 0 }} files ·
                  <span class="time">{{ formatTime(item.currentInfo?.generated_at) }}</span>
                </p>
              </div>
            </div>
            <button class="enter-btn" aria-label="Open repo" @click.stop="goDetail(item)">
              <i class="fas fa-arrow-right"></i>
            </button>
            <button
              class="delete-btn"
              :class="{ deleting: isDeleting(item) }"
              :disabled="isDeleting(item)"
              :title="isDeleting(item) ? 'Deleting repo' : 'Delete repo'"
              aria-label="Delete repo"
              @click.stop="openDeleteConfirm(item)"
            >
              <i :class="isDeleting(item) ? 'fas fa-spinner fa-spin' : 'fas fa-trash'"></i>
            </button>
          </div>
        </div>
      </template>
    </div>

    <div v-if="deleteTarget" class="modal-backdrop" @click.self="closeDeleteConfirm">
      <div class="confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-title">
        <h2 id="delete-title">Delete repository docs?</h2>
        <p>
          {{ deleteTarget.owner }} / {{ deleteTarget.repo }} 的 SUB/MOE 文档、本地仓库和
          RAG 索引都会被删除。
        </p>
        <div class="dialog-actions">
          <button class="cancel-btn" :disabled="isDeleting(deleteTarget)" @click="closeDeleteConfirm">
            Cancel
          </button>
          <button class="confirm-delete-btn" :disabled="isDeleting(deleteTarget)" @click="confirmDelete">
            <i
              :class="isDeleting(deleteTarget) ? 'fas fa-spinner fa-spin' : 'fas fa-trash'"
            ></i>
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
import { deleteRepoDocs, listDocs, type BaseResponse } from '../utils/request'

interface WikiItem {
  owner: string
  repo: string
  wiki_path: string
  wiki_url: string
  total_files: number
  generated_at: string
  mode: string
}

interface GroupedWikiItem {
  owner: string
  repo: string
  modes: string[]
  selectedMode: 'sub' | 'moe'
  currentInfo: WikiItem | null
  allModes: {
    sub?: WikiItem
    moe?: WikiItem
  }
}

interface ListData {
  wikis: WikiItem[]
  total_wikis: number
}

const router = useRouter()
const wikis = ref<WikiItem[]>([])
const groupedWikis = ref<GroupedWikiItem[]>([])
const loading = ref(false)
const error = ref('')
const notice = ref('')
const deletingKeys = ref<Set<string>>(new Set())
const deleteTarget = ref<GroupedWikiItem | null>(null)

const repoKey = (owner: string, repo: string) => `${owner}_${repo}`

const fetchHistory = async () => {
  loading.value = true
  error.value = ''
  notice.value = ''
  try {
    const res: BaseResponse<ListData> = await listDocs()
    if (res.code !== 200) {
      throw new Error(res.message || 'Failed to load history')
    }
    wikis.value = res.data?.wikis || []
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

  for (const wiki of wikis.value) {
    if (wiki.total_files <= 0) continue
    const key = `${wiki.owner}_${wiki.repo}`

    if (!grouped.has(key)) {
      grouped.set(key, {
        owner: wiki.owner,
        repo: wiki.repo,
        modes: [],
        selectedMode: 'sub',
        currentInfo: null,
        allModes: {},
      })
    }

    const item = grouped.get(key)!

    if (!item.modes.includes(wiki.mode)) {
      item.modes.push(wiki.mode)
    }
    item.allModes[wiki.mode as 'sub' | 'moe'] = wiki
  }

  // Set default selected mode for each grouped item (prefer sub if available, otherwise moe)
  grouped.forEach((item) => {
    // Only select from modes that have documents
    if (item.modes.length > 0) {
      // Prefer 'sub' if available, otherwise use the first available mode
      if (item.modes.includes('sub')) {
        item.selectedMode = 'sub'
      } else if (item.modes.includes('moe')) {
        item.selectedMode = 'moe'
      } else {
        // Fallback to first available mode
        item.selectedMode = item.modes[0] as 'sub' | 'moe'
      }
    } else {
      // No modes with documents, reset to default
      item.selectedMode = 'sub'
    }

    // Set current info for the selected mode
    item.currentInfo = item.allModes[item.selectedMode] || null
  })

  groupedWikis.value = Array.from(grouped.values()).filter((item) => item.modes.length > 0)
}

const selectMode = (item: GroupedWikiItem, mode: string) => {
  if (mode !== 'sub' && mode !== 'moe') return
  if (!item.modes.includes(mode)) return
  item.selectedMode = mode as 'sub' | 'moe'
  item.currentInfo = item.allModes[mode as 'sub' | 'moe'] || null
}

const goDetail = (item: GroupedWikiItem) => {
  router.push({
    name: 'RepoDetail',
    params: { repoId: `${item.owner}_${item.repo}` },
    query: { mode: item.selectedMode, source: 'history' },
  })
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

const isDeleting = (item: GroupedWikiItem) => deletingKeys.value.has(repoKey(item.owner, item.repo))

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
  const key = repoKey(item.owner, item.repo)
  if (value) {
    next.add(key)
  } else {
    next.delete(key)
  }
  deletingKeys.value = next
}

const removeRepoFromHistory = (item: GroupedWikiItem) => {
  const key = repoKey(item.owner, item.repo)
  wikis.value = wikis.value.filter((wiki) => repoKey(wiki.owner, wiki.repo) !== key)
  groupedWikis.value = groupedWikis.value.filter((wiki) => repoKey(wiki.owner, wiki.repo) !== key)
}

const confirmDelete = async () => {
  const target = deleteTarget.value
  if (!target || isDeleting(target)) return

  setDeleting(target, true)
  error.value = ''
  notice.value = ''

  try {
    const res = await deleteRepoDocs(target.owner, target.repo)
    if (res.code !== 200) {
      throw new Error(res.message || 'Delete failed')
    }

    removeRepoFromHistory(target)
    const deletedCount = res.data?.deleted_paths?.length || 0
    notice.value =
      deletedCount > 0
        ? '仓库文档和本地文件已删除。'
        : '本地文件已不存在，已从列表清理。'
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
  max-width: 1280px;
  margin: 0 auto;
  padding: 80px 24px 40px;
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
  border-radius: 12px;
  padding: 20px 24px;
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  cursor: pointer;
  transition: all 0.2s ease;
  box-shadow: 0 2px 8px var(--shadow-color);
  min-height: 120px;
  opacity: 0; /* start invisible */
  animation: flyIn 0.4s ease-out forwards;
}

.repo-card:hover {
  transform: translateY(-2px);
  border-color: var(--border-color);
  background: var(--hover-bg);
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

.repo-name {
  font-size: 15px;
  margin: 0;
  padding: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  line-height: 1.4;
  font-weight: 600;
  color: var(--text-color);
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
  border-radius: 8px;
  padding: 3px;
  border: 1px solid var(--border-color);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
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
  color: var(--text-color);
  transition: all 0.2s ease;
  margin-top: 0;
}

.delete-btn {
  position: absolute;
  right: 20px;
  bottom: 18px;
  width: 28px;
  height: 28px;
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
  color: #dc2626;
  background: rgba(220, 38, 38, 0.08);
  border-color: rgba(220, 38, 38, 0.35);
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
  border-radius: 8px;
  padding: 3px;
  border: 1px solid var(--border-color);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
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
  border-radius: 8px;
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.22);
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
  border-radius: 6px;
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
  background: #dc2626;
  border-color: #dc2626;
  color: white;
}

.cancel-btn:disabled,
.confirm-delete-btn:disabled {
  cursor: not-allowed;
  opacity: 0.65;
}
</style>

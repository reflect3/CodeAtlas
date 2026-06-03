<template>
  <div class="repo-detail">
    <TopControls />

    <RepoHeader
      v-if="currentRepoName"
      :repo-name="currentRepoName"
      :platform="repoPlatform"
      @click="openRepoInNewTab"
    />

    <div class="content-wrapper">
      <!-- Always render the original content, but dim it when chat is visible -->
      <div :class="[{ 'content-dim': chatVisible }, 'main-content']">
        <!-- Narrow-screen TOC drawer toggle -->
        <button
          class="toc-drawer-toggle"
          type="button"
          @click="toggleToc"
          :aria-expanded="tocOpen"
          aria-label="Toggle file outline"
        >
          <i class="fas fa-bars"></i>
        </button>
        <!-- Backdrop closes the drawer on narrow screens -->
        <div v-if="tocOpen" class="toc-backdrop" @click="closeToc"></div>
        <div class="toc-pane" :class="{ 'toc-pane-open': tocOpen }">
          <TocSidebar
            :sections="tocSections"
            :selected-url="selectedUrl"
            @item-click="
              (item) => {
                handleItemClick(item)
                closeToc()
              }
            "
            @heading-click="
              (item, id) => {
                handleHeadingClick(item, id)
                closeToc()
              }
            "
            @toggle="toggleItemExpand"
          />
        </div>

        <DocContent
          ref="docContentRef"
          :content="docContent"
          :is-streaming="isStreaming"
          :progress-logs="progressLogs"
          :progress="currentProgress"
          :hasLoadedAnyFile="hasLoadedAnyFile"
          :progress-is-mini="progressIsMini"
          @progress-activate="handleProgressActivate"
        />
      </div>

      <!-- Chat overlays the content area when visible -->
      <transition name="slide-up">
        <div class="chat-replace" v-show="chatVisible">
          <!-- v-show on overlay prevents blocking background interactions when hidden -->
          <keep-alive>
            <LargeChat
              ref="largeChatRef"
              :owner="owner"
              :repo="repoName"
              :platform="repoPlatform"
              :mode="chatMode"
              :doc-mode="generationMode"
              @streaming="(v) => (isChatStreaming = v)"
              @open-reference="handleOpenReference"
            />
          </keep-alive>
        </div>
      </transition>
    </div>

    <!-- Chat toggle button (Expand / Close) -->
    <div class="chat-bar">
      <!-- Chat toggle button -->
      <button
        class="chat-toggle-btn"
        @click="toggleChat"
        :title="chatVisible ? 'Close Chat' : 'Expand Chat'"
        :aria-pressed="chatVisible"
      >
        <i :class="chatVisible ? 'fas fa-chevron-down' : 'fas fa-chevron-up'"></i>
      </button>

      <div class="askbox-wrapper">
        <AskBox
          v-model="query"
          :placeholder="placeholder"
          :is-loading="isChatStreaming"
          v-model:mode="chatMode"
          @send="handleSend"
          @abort="handleAbort"
        />
      </div>
    </div>

    <div
      v-if="zoomModalVisible"
      class="zoom-modal"
      @click.self="closeZoomModal"
      @mousemove="onDrag"
      @mouseup="stopDrag"
      @mouseleave="stopDrag"
      @keydown.esc="closeZoomModal"
      tabindex="0"
    >
      <div
        class="zoom-content"
        :style="zoomStyle"
        @wheel.prevent="handleZoom"
        @mousedown="startDrag"
      >
        <div v-html="zoomSvgHtml"></div>
      </div>
      <button class="close-zoom" @click="closeZoomModal" aria-label="Close zoom modal">
        <i class="fas fa-times"></i>
      </button>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted, nextTick, watch, computed, inject, type Ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import TopControls from '../components/TopControls.vue'
import RepoHeader from '../components/RepoHeader.vue'
import TocSidebar from '../components/TocSidebar.vue'
import DocContent from '../components/DocContent.vue'
import AskBox from '../components/AskBox.vue'
import LargeChat from '../components/LargeChat.vue'
import {
  createGenerationTask,
  getGenerationTask,
  getPartialWiki,
  getWikiFiles,
  resolveBackendStaticUrl,
  streamGenerationTaskEvents,
  type GenerationTaskEvent,
  type RagMode,
  type RagSource,
  type TaskDetail,
} from '../utils/request'
import {
  buildRepoDetailLocation,
  findRepoRouteSectionIndex,
  findRepoRouteSectionIndexByIdentity,
  hasRepoRouteQueryIdentity,
  resolveRepoRoute,
} from '../utils/repoRoute'
import { escapeHtml, renderMarkdown, withPartialNotice } from '../utils/markdown'
import {
  buildTocItems,
  collectHeadingsMap,
  findFirstMarkdownFile,
  matchTocItemByReference,
  restoreHeadingsToItems,
  type FileItem,
} from '../utils/tocTree'
import { useMermaidZoom } from '../composables/useMermaidZoom'
import { useHighlightTheme } from '../composables/useHighlightTheme'

interface TocSection {
  id: string
  title: string
  owner: string
  repo: string
  platform: string
  items?: FileItem[]
}

const route = useRoute()
const router = useRouter()
const initialRepoRoute = resolveRepoRoute(route.params.repoId, route.query)

const repoId = ref<string>(initialRepoRoute.repoId)
const placeholder = ref('Try to ask me...')
const docContentRef = ref<InstanceType<typeof DocContent> | null>(null)
// Additive: controls the TOC drawer on narrow viewports (Phase 4 responsive only).
const tocOpen = ref(false)
const toggleToc = () => {
  tocOpen.value = !tocOpen.value
}
const closeToc = () => {
  tocOpen.value = false
}
const docContent = ref('<p>Select a repository to view documentation.</p>')
const tocSections = ref<TocSection[]>([])
const query = ref('')
const largeChatRef = ref<InstanceType<typeof LargeChat> | null>(null)
const chatMode = ref<RagMode>('fast')
const selected = ref<{ section: number | null; item: number | null }>({ section: null, item: null })
const selectedUrl = ref<string | null>(null)
const isStreaming = ref(false)
const isChatStreaming = ref(false)
const progressLogs = ref<string[]>([])
const streamController = ref<AbortController | null>(null)
const currentProgress = ref<number>(0)
const themeContext = inject<{ isDarkMode: Ref<boolean> } | null>('theme', null)

// Progressive loading state
const pollInterval = ref<ReturnType<typeof setInterval> | null>(null)
const hasLoadedAnyFile = ref(false)
const progressExpanded = ref(false)
const activeGenerationTaskId = ref<string | null>(null)
const activeGenerationTask = ref<TaskDetail | null>(null)

type GenerationTaskStatus = TaskDetail['runtime_snapshot']['status']

const isTerminalTaskStatus = (status?: GenerationTaskStatus | null) =>
  status === 'succeeded' || status === 'failed' || status === 'canceled'

const stopGenerationPolling = () => {
  if (pollInterval.value) {
    clearInterval(pollInterval.value)
    pollInterval.value = null
  }
}

const progressIsMini = computed(() => hasLoadedAnyFile.value && !progressExpanded.value)

const { updateHighlightStyle } = useHighlightTheme(themeContext?.isDarkMode)

const repoPlatform = computed(() => {
  const platform = route.query.platform
  if (typeof platform === 'string') return platform
  return 'github'
})

const generationMode = computed<'sub' | 'moe'>(() => {
  const mode = route.query.mode
  if (mode === 'sub' || mode === 'moe') return mode
  return 'sub'
})

const openedFromHistory = computed(() => route.query.source === 'history')

const owner = computed(() => {
  return resolveRepoRoute(repoId.value, route.query).owner
})

const repoName = computed(() => {
  return resolveRepoRoute(repoId.value, route.query).repo
})

const currentRepoName = computed(() => {
  if (!owner.value || !repoName.value) return ''
  return `${owner.value} / ${repoName.value}`
})

const externalRepoUrl = computed(() => {
  if (!owner.value || !repoName.value) return ''
  if (repoPlatform.value === 'gitee') {
    return `https://gitee.com/${owner.value}/${repoName.value}`
  }
  return `https://github.com/${owner.value}/${repoName.value}`
})

const {
  zoomModalVisible,
  zoomSvgHtml,
  zoomStyle,
  closeZoomModal,
  handleZoom,
  startDrag,
  onDrag,
  stopDrag,
  renderMermaidDiagrams,
} = useMermaidZoom(() => docContentRef.value?.getElement() ?? null)

// Chat overlay visibility
const chatVisible = ref(false)
const toggleChat = async () => {
  chatVisible.value = !chatVisible.value
}

const scrollToHeading = async (id: string) => {
  if (docContentRef.value) {
    await docContentRef.value.scrollToHeading(id)
  }
}

const findSectionIndexByIdentity = (section: TocSection) =>
  findRepoRouteSectionIndexByIdentity(tocSections.value, section)

const createSectionFromRoute = (resolved: { repoId: string; owner: string; repo: string }) => {
  const { repoId: id, owner, repo } = resolved
  if (!owner || !repo) return null
  return {
    id,
    title: `${owner}/${repo}`,
    owner,
    repo,
    platform: repoPlatform.value,
    items: [],
  }
}

const taskMatchesSection = (task: TaskDetail, section: TocSection) => {
  const req = task.request_snapshot.normalized_request
  return (
    req.owner === section.owner &&
    req.repo === section.repo &&
    req.doc_mode === generationMode.value &&
    req.platform === section.platform
  )
}

const replaceTaskQuery = (taskId?: string) => {
  const query = { ...route.query }
  if (taskId) {
    query.task_id = taskId
  } else {
    delete query.task_id
  }
  void router.replace({ name: 'RepoDetail', params: route.params, query })
}

const appendProgressLog = (message?: string | null) => {
  const text = String(message || '').trim()
  if (!text) return
  const last = progressLogs.value[progressLogs.value.length - 1]
  if (last !== text) progressLogs.value = [...progressLogs.value, text].slice(-120)
}

const applyTaskDetail = (detail: TaskDetail) => {
  activeGenerationTask.value = detail
  activeGenerationTaskId.value = detail.task_id
  currentProgress.value = detail.runtime_snapshot.progress
  if (isTerminalTaskStatus(detail.runtime_snapshot.status)) {
    stopGenerationPolling()
  }
  for (const log of detail.recent_logs || []) {
    appendProgressLog(log)
  }
  appendProgressLog(detail.runtime_snapshot.error?.message || detail.runtime_snapshot.message)
}

const fetchAndApplyTask = async (taskId: string) => {
  const response = await getGenerationTask(taskId)
  if (response.code !== 200) {
    throw new Error(response.message || 'Failed to load generation task.')
  }
  applyTaskDetail(response.data)
  return response.data
}

const finishTaskFlow = async (section: TocSection, detail: TaskDetail) => {
  const status = detail.runtime_snapshot.status
  stopGenerationPolling()

  if (status === 'succeeded') {
    currentProgress.value = 100
    appendProgressLog('Documentation generation complete')
    activeGenerationTaskId.value = null
    activeGenerationTask.value = null
    await pollWikiFiles(section, true)
    replaceTaskQuery()
    isStreaming.value = false
    return
  }

  if (status === 'failed' || status === 'canceled') {
    appendProgressLog(detail.runtime_snapshot.error?.message || detail.runtime_snapshot.message)
    isStreaming.value = false
  }
}

const handleTaskEvent = async (
  section: TocSection,
  event: GenerationTaskEvent | { event: 'ping'; data: Record<string, unknown> }
) => {
  if (event.event === 'ping') return
  const data = (event as GenerationTaskEvent).data || {}
  const message = typeof data.message === 'string' ? data.message : undefined
  appendProgressLog(message)

  if (typeof data.progress === 'number') {
    currentProgress.value = Math.max(currentProgress.value, data.progress)
  }

  if (
    ['task_update', 'task_progress', 'task_error', 'task_done', 'task_snapshot'].includes(
      event.event
    )
  ) {
    try {
      const detail = await fetchAndApplyTask(activeGenerationTaskId.value || '')
      if (isTerminalTaskStatus(detail.runtime_snapshot.status)) {
        await finishTaskFlow(section, detail)
      }
    } catch {
      // The polling fallback below keeps the generation state moving.
    }
  }

  if (activeGenerationTask.value?.runtime_snapshot.status === 'running') {
    await pollGeneratedFiles(section)
  }
}

const resumeGenerationTask = async (section: TocSection, taskId: string) => {
  activeGenerationTaskId.value = taskId
  replaceTaskQuery(taskId)
  const detail = await fetchAndApplyTask(taskId)
  if (!taskMatchesSection(detail, section)) {
    activeGenerationTaskId.value = null
    activeGenerationTask.value = null
    replaceTaskQuery()
    return false
  }

  isStreaming.value =
    detail.runtime_snapshot.status === 'queued' || detail.runtime_snapshot.status === 'running'
  if (!isStreaming.value) {
    await finishTaskFlow(section, detail)
    return true
  }

  stopGenerationPolling()
  pollInterval.value = setInterval(() => {
    void pollGeneratedFiles(section)
  }, 4000)

  const controller = new AbortController()
  streamController.value = controller
  try {
    await streamGenerationTaskEvents(taskId, (event) => void handleTaskEvent(section, event), {
      afterSeq: detail.runtime_snapshot.seq,
      signal: controller.signal,
    })
  } catch (err) {
    if (!controller.signal.aborted) {
      appendProgressLog('Event stream disconnected; polling task status.')
      const pollDetail = await fetchAndApplyTask(taskId)
      if (['queued', 'running'].includes(pollDetail.runtime_snapshot.status)) {
        const fallback = setInterval(async () => {
          try {
            const next = await fetchAndApplyTask(taskId)
            if (isTerminalTaskStatus(next.runtime_snapshot.status)) {
              clearInterval(fallback)
              await finishTaskFlow(section, next)
            }
          } catch {
            // Keep polling; transient refresh failures are retried on the next tick.
          }
        }, 2500)
      } else {
        await finishTaskFlow(section, pollDetail)
      }
    }
  } finally {
    if (streamController.value === controller) {
      streamController.value = null
    }
    const finalDetail = activeGenerationTaskId.value
      ? await fetchAndApplyTask(taskId).catch(() => null)
      : null
    if (finalDetail && isTerminalTaskStatus(finalDetail.runtime_snapshot.status)) {
      await finishTaskFlow(section, finalDetail)
    }
  }

  return true
}

async function loadDocumentation(section: TocSection, needUpdate = false) {
  if (!section) return

  stopGenerationPolling()
  if (streamController.value) {
    streamController.value.abort()
    streamController.value = null
  }

  hasLoadedAnyFile.value = false
  progressExpanded.value = false
  selectedUrl.value = null
  docContent.value = ''
  isStreaming.value = true
  currentProgress.value = 5
  progressLogs.value = ['Creating generation task...']

  try {
    let taskId = ''
    try {
      const created = await createGenerationTask({
        mode: generationMode.value,
        request: {
          owner: section.owner,
          repo: section.repo,
          platform: section.platform,
          need_update: needUpdate,
        },
      })
      taskId = created.data.existing_task_id || created.data.task_id
      if (created.data.cache_hit) {
        await pollWikiFiles(section, true)
        replaceTaskQuery()
        isStreaming.value = false
        return
      }
    } catch (err) {
      const conflictId = (
        err as {
          response?: {
            data?: { data?: { error?: { details?: { existing_task_id?: unknown } } } }
          }
        }
      ).response?.data?.data?.error?.details?.existing_task_id
      if (!conflictId) throw err
      taskId = String(conflictId)
      appendProgressLog('Resuming active generation task.')
    }

    await resumeGenerationTask(section, taskId)
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Failed to create generation task.'
    progressLogs.value.push(message)
    isStreaming.value = false
    console.error('Generation task failed:', error)
  }
}

// Unified entry point for documentation initialization
// Always check for existing docs first, only generate if none found
async function initializeDocumentation(section: TocSection) {
  try {
    progressLogs.value = ['Checking for existing documentation...']
    currentProgress.value = 10
    isStreaming.value = true

    const queryTaskId = typeof route.query.task_id === 'string' ? route.query.task_id : ''
    if (queryTaskId) {
      const resumed = await resumeGenerationTask(section, queryTaskId)
      if (resumed) return
    }

    const response = await getWikiFiles(
      section.owner,
      section.repo,
      generationMode.value,
      section.platform
    )
    const files = response.data?.files || []

    if (response.code === 200 && files.length > 0) {
      // Documentation exists, load it directly
      currentProgress.value = 100
      progressLogs.value.push('✅ Documentation loaded')
      const index = findSectionIndexByIdentity(section)
      if (index >= 0 && tocSections.value[index]) {
        tocSections.value[index].items = buildTocItems(files, {
          resolveUrl: resolveBackendStaticUrl,
        })
      }
      const firstFile = findFirstMarkdownFile(tocSections.value[index]?.items)
      if (firstFile) {
        await selectItemByNode(firstFile)
      }
      isStreaming.value = false
    } else if (openedFromHistory.value) {
      currentProgress.value = 0
      progressLogs.value = ['本地文档已不存在，请返回历史页刷新。']
      docContent.value =
        '<h3>文档已不存在</h3><p>这个历史记录对应的本地文档已经被删除或移动。请返回历史页刷新列表，或从首页重新生成文档。</p><p><a href="/history">返回历史页</a></p>'
      const index = findSectionIndexByIdentity(section)
      if (index >= 0 && tocSections.value[index]) {
        tocSections.value[index].items = []
      }
      selectedUrl.value = null
      isStreaming.value = false
    } else {
      // No documentation found, trigger generation
      progressLogs.value.push('⚠️ No existing documentation found, generating...')
      await loadDocumentation(section, false)
    }
  } catch (error) {
    console.error('Check existing documentation error:', error)
    if (openedFromHistory.value) {
      currentProgress.value = 0
      progressLogs.value = ['检查本地文档失败，请返回历史页刷新后重试。']
      docContent.value =
        '<h3>无法加载历史文档</h3><p>当前历史记录暂时无法读取。请返回历史页刷新列表，或从首页重新生成文档。</p><p><a href="/history">返回历史页</a></p>'
      isStreaming.value = false
      return
    }
    progressLogs.value.push('⚠️ Failed to check documentation, generating new one...')
    await loadDocumentation(section, false)
  }
}

// Poll for newly generated files
async function pollWikiFiles(section: TocSection, forceSelect = false) {
  try {
    const response = await getWikiFiles(
      section.owner,
      section.repo,
      generationMode.value,
      section.platform
    )
    if (response.code === 200 && response.data.files.length > 0) {
      updateTocWithNewFiles(section, response.data.files)
      if (forceSelect || !hasLoadedAnyFile.value) {
        const firstFile = findFirstMarkdownFile(section.items)
        if (firstFile) {
          await selectItemByNode(firstFile)
          hasLoadedAnyFile.value = true
        }
      }
    }
  } catch (error) {
    console.error('Poll wiki files error:', error)
  }
}

async function pollGeneratedFiles(section: TocSection) {
  const taskId = activeGenerationTaskId.value
  if (taskId && activeGenerationTask.value?.runtime_snapshot.status === 'running') {
    try {
      const response = await getPartialWiki(taskId)
      if (response.code === 200 && response.data.files.length > 0) {
        updateTocWithNewFiles(section, response.data.files)
        if (!hasLoadedAnyFile.value) {
          progressLogs.value.push(response.data.notice || '未发布部分产物可预览')
          const firstFile = findFirstMarkdownFile(section.items)
          if (firstFile) {
            await selectItemByNode(firstFile)
            hasLoadedAnyFile.value = true
          }
        }
      }
      if (response.code === 200 && isTerminalTaskStatus(response.data.status)) {
        stopGenerationPolling()
        const detail = await fetchAndApplyTask(taskId).catch(() => null)
        if (detail) await finishTaskFlow(section, detail)
        return
      }
    } catch (error) {
      console.error('Poll partial wiki error:', error)
    }
  }
  await pollWikiFiles(section)
}

// Update TOC with new files while preserving existing headings
function updateTocWithNewFiles(section: TocSection, newFiles: unknown[]) {
  const index = findSectionIndexByIdentity(section)
  if (index >= 0 && tocSections.value[index]) {
    // Collect existing headings before rebuilding
    const existingHeadings = collectHeadingsMap(tocSections.value[index].items)
    // Rebuild TOC with new files
    const newItems = buildTocItems(newFiles, { resolveUrl: resolveBackendStaticUrl })
    // Restore headings to matching items
    restoreHeadingsToItems(newItems, existingHeadings)
    tocSections.value[index].items = newItems
  }
}

// Find first markdown file
const handleProgressActivate = async () => {
  if (!isStreaming.value || !progressIsMini.value) return
  progressExpanded.value = true
  await nextTick()
  if (docContentRef.value) {
    docContentRef.value.scrollToTop()
  }
}

const selectRepoById = (id: string, needUpdate = false) => {
  if (!id) return
  const resolved = resolveRepoRoute(id, route.query)
  let index = findRepoRouteSectionIndex(tocSections.value, resolved, {
    platform: repoPlatform.value,
    allowLegacyIdFallback: !hasRepoRouteQueryIdentity(route.query),
  })
  let section = index >= 0 ? tocSections.value[index] : undefined

  if (!section) {
    const fallback = createSectionFromRoute(resolved)
    if (!fallback) return
    tocSections.value = [...tocSections.value, fallback]
    index = tocSections.value.length - 1
    section = tocSections.value[index]
  }

  if (!section) return

  selected.value = { section: index, item: null }
  void initializeDocumentation(section)
}

let lastHandledRouteKey: string | null = null

watch(
  () => [
    route.params.repoId,
    route.query.owner,
    route.query.repo,
    route.query.platform,
    route.query.mode,
  ],
  ([newRepoId]) => {
    const resolved = resolveRepoRoute(newRepoId, route.query)
    const id = resolved.repoId
    const routeKey = `${repoPlatform.value}:${generationMode.value}:${resolved.owner}/${resolved.repo}:${id}`
    if (routeKey === lastHandledRouteKey) {
      repoId.value = id
      return
    }

    repoId.value = id

    // Reset chat mode based on route query when switching repo
    chatMode.value = generationMode.value === 'moe' ? 'smart' : 'fast'

    if (!id) {
      progressLogs.value = []
      currentProgress.value = 0
      docContent.value = '<p>Select a repository to view documentation.</p>'
      lastHandledRouteKey = routeKey
      return
    }

    lastHandledRouteKey = routeKey
    selectRepoById(id)
  }
)

watch(docContent, () => {
  nextTick(() => {
    void renderMermaidDiagrams()
  })
})

if (themeContext?.isDarkMode) {
  watch(
    () => themeContext.isDarkMode.value,
    () => {
      // Re-render diagrams so mermaid picks up the latest CSS variable values per theme
      void renderMermaidDiagrams()
    }
  )
}

onMounted(async () => {
  updateHighlightStyle()

  // Initialize chat mode from route query on first load
  chatMode.value = generationMode.value === 'moe' ? 'smart' : 'fast'

  const resolved = resolveRepoRoute(route.params.repoId, route.query)
  const initialRouteKey = `${repoPlatform.value}:${generationMode.value}:${resolved.owner}/${resolved.repo}:${repoId.value}`
  if (repoId.value && lastHandledRouteKey !== initialRouteKey) {
    lastHandledRouteKey = initialRouteKey
    selectRepoById(repoId.value)
  }
})

onUnmounted(() => {
  // Clean up polling
  if (pollInterval.value) {
    clearInterval(pollInterval.value)
    pollInterval.value = null
  }
  if (streamController.value) {
    streamController.value.abort()
    streamController.value = null
  }
})

const findTocItemByReference = (reference: RagSource): FileItem | null => {
  const resolveUrl = resolveBackendStaticUrl
  for (const section of tocSections.value) {
    if (
      section.owner === owner.value &&
      section.repo === repoName.value &&
      section.platform === repoPlatform.value
    ) {
      const found = matchTocItemByReference(section.items, reference, { resolveUrl })
      if (found) return found
    }
  }

  return matchTocItemByReference(
    tocSections.value.flatMap((section) => section.items || []),
    reference,
    { resolveUrl }
  )
}

const selectItemByNode = async (item: FileItem) => {
  if (!item || item.isDir || !item.url) return
  selectedUrl.value = item.url

  try {
    const resolved = resolveBackendStaticUrl(item.url)
    progressLogs.value.push(`Loading file from ${resolved}`)
    const response = await fetch(resolved)
    if (response.ok) {
      const content = await response.text()
      // If this item is an intra-doc link (#id), scroll to it instead
      if (item.url.startsWith('#')) {
        const id = item.url.slice(1)
        await scrollToHeading(id)
        return
      }
      // Render markdown or plain text
      const isMd = typeof item.url === 'string' && /\.md$/i.test(item.url)
      if (isMd || content.trim().startsWith('#') || content.includes('\n# ')) {
        const { html, headings } = renderMarkdown(content)
        docContent.value = withPartialNotice(html, item.url)
        // store headings on the file item so sidebar can show them
        ;(item as FileItem).headings = headings.map((h) => ({
          level: h.level,
          title: h.title,
          id: h.id,
        }))
      } else {
        docContent.value = withPartialNotice(`<pre>${escapeHtml(content)}</pre>`, item.url)
      }
      await nextTick()
      if (docContentRef.value) {
        docContentRef.value.scrollToTop()
      }
    } else {
      docContent.value = `<p>Failed to load document: ${response.status}</p>`
    }
  } catch (error) {
    docContent.value = `<p>Error loading document: ${String(error)}</p>`
  }
}

const toggleItemExpand = (item: FileItem) => {
  item.expanded = !item.expanded
}

const handleHeadingClick = async (item: FileItem, headingId: string) => {
  if (item.isDir || !headingId) return
  const needSwitchFile = item.url && item.url !== selectedUrl.value
  if (needSwitchFile) {
    await selectItemByNode(item)
  }
  await scrollToHeading(headingId)
}

const handleItemClick = (item: FileItem) => {
  if (item.isDir) {
    toggleItemExpand(item)
  } else {
    void selectItemByNode(item)
  }
}

const selectTitle = (si: number) => {
  selected.value = { section: si, item: null }
  const section = tocSections.value[si]
  if (!section) return
  if (route.params.repoId !== section.id || repoPlatform.value !== section.platform) {
    router.replace(
      buildRepoDetailLocation({
        owner: section.owner,
        repo: section.repo,
        mode: generationMode.value,
        platform: section.platform,
        query: route.query,
      })
    )
    return
  }
  void loadDocumentation(section)
}

const emit = defineEmits<{
  (e: 'send', payload: string): void
  (e: 'navigateNewRepo'): void
}>()

const handleSend = async () => {
  if (!query.value) return
  const text = query.value

  // open chat panel and forward the message to LargeChat
  chatVisible.value = true
  await nextTick()
  try {
    const inst = largeChatRef.value as unknown as { receiveMessage?: (text: string) => boolean }
    if (inst && typeof inst.receiveMessage === 'function') {
      const accepted = inst.receiveMessage(text)
      if (accepted) {
        emit('send', text)
        query.value = ''
      }
    }
  } catch (err) {
    console.warn('Failed to forward message to LargeChat', err)
  }
}

const handleAbort = () => {
  try {
    const inst = largeChatRef.value as unknown as { abortStream?: () => void }
    if (inst && typeof inst.abortStream === 'function') {
      inst.abortStream()
    }
  } catch (err) {
    console.warn('Failed to abort stream', err)
  }
}

const handleOpenReference = async (reference: RagSource) => {
  const item = findTocItemByReference(reference)
  if (item) {
    await selectItemByNode(item)
    chatVisible.value = false
    return
  }

  const target = reference.url || reference.path
  if (target) {
    window.open(resolveBackendStaticUrl(target), '_blank', 'noopener')
  }
}

const openRepoInNewTab = () => {
  if (!externalRepoUrl.value) return
  window.open(externalRepoUrl.value, '_blank', 'noopener')
}
</script>

<style scoped>
.repo-detail {
  padding: var(--controls-clearance) var(--space-5) var(--space-5);
  box-sizing: border-box;
  height: 100vh;
  overflow: hidden;
  overflow-x: hidden;
  display: flex;
  flex-direction: column;
  background: var(--container-bg);
  color: var(--text-color);
}

.content-wrapper {
  display: flex;
  gap: var(--space-6);
  align-items: stretch;
  flex: 1 1 auto;
  overflow: hidden;
  border-top: 1px solid var(--border-color);
  margin-top: var(--space-2);
  max-width: var(--reading-max);
  width: 100%;
  margin-left: auto;
  margin-right: auto;
}

/* Make wrapper a positioning context so chat overlay can absolutely cover it */
.content-wrapper {
  position: relative;
}

.main-content {
  display: flex;
  gap: var(--space-6);
  align-items: stretch;
  height: 100%;
  width: 100%;
  transition: opacity 260ms ease;
}

.content-dim {
  opacity: 0;
  pointer-events: none;
}

/* TOC pane: flex child on desktop, slide-in drawer on narrow screens */
.toc-pane {
  flex: 0 0 clamp(240px, 22%, 300px);
  min-width: 0;
  display: flex;
  height: 100%;
}

.toc-pane :deep(.toc) {
  flex: 1 1 auto;
  max-width: none;
}

/* Drawer toggle + backdrop are hidden on desktop */
.toc-drawer-toggle {
  display: none;
}

.toc-backdrop {
  display: none;
}

.zoom-modal {
  position: fixed;
  top: 0;
  left: 0;
  width: 100vw;
  height: 100vh;
  background: rgba(0, 0, 0, 0.8);
  z-index: 2000;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}

.zoom-content {
  display: inline-block;
  transition: transform 0.1s ease-out;
}

.zoom-content :deep(svg) {
  max-width: none;
  height: auto;
  background: var(--placeholder-color, #bbb);
  padding: 20px;
  border-radius: 12px;
}

/* Removed monochrome overrides for zoom modal to allow colorful mermaid theme */

.close-zoom {
  position: absolute;
  top: 20px;
  right: 20px;
  background: rgba(255, 255, 255, 0.2);
  border: none;
  border-radius: 50%;
  width: 40px;
  height: 40px;
  color: white;
  font-size: 20px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background 0.2s;
}

.close-zoom:hover {
  background: rgba(255, 255, 255, 0.4);
}

/* Chat overlay and toggle button */
.chat-toggle-btn {
  width: 40px;
  height: 40px;
  border-radius: 50%;
  background: var(--card-bg);
  border: 2px solid var(--border-color);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  box-shadow: 0 2px 8px var(--shadow-color);
  transition: all 0.2s ease;
  color: var(--text-color);
  flex-shrink: 0;
  z-index: 1201;
}

.chat-toggle-btn:hover {
  background: var(--hover-bg);
  border-color: var(--border-color);
  transform: scale(1.05);
}

.chat-toggle-btn i {
  font-size: 20px;
  line-height: 1;
  transition: transform 0.2s ease;
}

.chat-replace {
  position: fixed;
  top: calc(var(--controls-clearance) + var(--space-2));
  left: 0;
  right: 0;
  bottom: 0;
  width: auto;
  height: auto;
  display: flex;
  align-items: flex-start;
  justify-content: flex-start;
  z-index: 1150;
  pointer-events: auto;
}

.chat-bar {
  position: fixed;
  left: 50%;
  transform: translateX(-50%);
  bottom: 24px;
  width: min(720px, 90%);
  display: flex;
  align-items: center;
  gap: 10px; /* button 和 AskBox 之间的间距 */
  z-index: 1200;
}
/* Ensure AskBox sits above the chat overlay so it remains clickable */
.askbox-wrapper {
  flex: 1 1 auto;
  pointer-events: auto;
}

.askbox-wrapper :deep(.ask-row) {
  position: relative;
  left: auto;
  transform: none;
  bottom: auto;
  width: 100%;
}

/* Slide up / down animation similar to MacOS open/close */
.slide-up-enter-from {
  transform: translateY(100%);
  opacity: 0;
}
.slide-up-enter-active {
  transition:
    transform 320ms cubic-bezier(0.2, 0.9, 0.2, 1),
    opacity 240ms ease;
}
.slide-up-enter-to {
  transform: translateY(0);
  opacity: 1;
}
.slide-up-leave-from {
  transform: translateY(0);
  opacity: 1;
}
.slide-up-leave-active {
  transition:
    transform 260ms cubic-bezier(0.2, 0.9, 0.2, 1),
    opacity 200ms ease;
}
.slide-up-leave-to {
  transform: translateY(100%);
  opacity: 0;
}

/* ---- Phase 4: responsive graceful degradation ---- */
@media (max-width: 960px) {
  .repo-detail {
    padding-left: var(--space-4);
    padding-right: var(--space-4);
  }

  /* TOC becomes an off-canvas drawer; doc takes full width */
  .toc-pane {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    z-index: 1300;
    width: min(320px, 85vw);
    height: 100%;
    background: var(--card-bg);
    border-right: 1px solid var(--border-color);
    box-shadow: var(--shadow-pop);
    padding: var(--controls-clearance) 0 var(--space-4);
    transform: translateX(-100%);
    transition: transform 260ms cubic-bezier(0.2, 0.9, 0.2, 1);
  }

  .toc-pane.toc-pane-open {
    transform: translateX(0);
  }

  .toc-pane :deep(.toc) {
    height: 100%;
    padding-top: var(--space-2);
  }

  .toc-backdrop {
    display: block;
    position: fixed;
    inset: 0;
    z-index: 1290;
    background: rgba(0, 0, 0, 0.4);
  }

  .toc-drawer-toggle {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    position: fixed;
    /* Left side: clear of the right-aligned TopControls pill (which spans
       from right:24px and is ~132px wide) and left of RepoHeader (left:60px). */
    top: 16px;
    left: var(--space-4);
    width: 40px;
    height: 40px;
    border-radius: var(--radius-pill);
    background: var(--card-bg);
    border: 1px solid var(--border-color);
    box-shadow: var(--shadow-card);
    color: var(--text-color);
    cursor: pointer;
    z-index: 1000;
  }

  .chat-bar {
    width: min(720px, 94%);
  }
}
</style>

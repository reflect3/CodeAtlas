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
            @item-click="(item) => { handleItemClick(item); closeToc() }"
            @heading-click="(item, id) => { handleHeadingClick(item, id); closeToc() }"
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
              @new-repo="handleNewRepo"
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
          @new-repo="handleNewRepo"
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
  generateDocStream,
  getGenerationTask,
  getPartialWiki,
  getWikiFiles,
  resolveBackendStaticUrl,
  streamGenerationTaskEvents,
  type BaseResponse,
  type GenerationTaskEvent,
  type RagMode,
  type RagSource,
  type TaskDetail,
} from '../utils/request'
import {
  buildRepoDetailLocation,
  findRepoRouteSectionIndex,
  hasRepoRouteQueryIdentity,
  resolveRepoRoute,
} from '../utils/repoRoute'
import MarkdownIt from 'markdown-it'
import anchor from 'markdown-it-anchor'
import mermaid from 'mermaid'
import hljs from 'highlight.js'
import highlightLight from 'highlight.js/styles/github.css?inline'
import highlightDark from 'highlight.js/styles/atom-one-dark.css?inline'

interface HeadingItem {
  level: number
  title: string
  id: string
}

interface FileItem {
  name: string
  url?: string
  headings?: HeadingItem[]
  expanded?: boolean
  depth: number
  isDir: boolean
  children?: FileItem[]
  fullPath: string
}

interface TocSection {
  id: string
  title: string
  owner: string
  repo: string
  platform: string
  items?: FileItem[]
}

interface StreamData {
  stage?: string
  message?: string
  progress?: number
  wiki_url?: string
  error?: string
  task_id?: string
  [key: string]: unknown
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
const useLegacyGenerationStream = import.meta.env.VITE_GENERATION_USE_LEGACY_STREAM === 'true'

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

const updateHighlightStyle = () => {
  const styleId = 'highlight-theme-style'
  let styleEl = document.getElementById(styleId)
  if (!styleEl) {
    styleEl = document.createElement('style')
    styleEl.id = styleId
    document.head.appendChild(styleEl)
  }
  const isDark = themeContext?.isDarkMode.value ?? false
  styleEl.textContent = isDark ? highlightDark : highlightLight
}

watch(
  () => themeContext?.isDarkMode.value,
  () => {
    updateHighlightStyle()
  }
)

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

const buildTocItems = (
  files: unknown[],
  options: { resolvedUrlWithHeadings?: { url: string; headings?: HeadingItem[] } } = {}
): FileItem[] => {
  const rootChildren: FileItem[] = []

  const ensureDir = (
    children: FileItem[],
    name: string,
    depth: number,
    parentPath: string
  ): FileItem => {
    let node = children.find((it) => it.isDir && it.name === name)
    if (!node) {
      node = {
        name,
        isDir: true,
        depth,
        expanded: true,
        children: [],
        fullPath: parentPath ? `${parentPath}/${name}` : name,
      }
      children.push(node)
    }
    return node
  }

  for (const f of files as Record<string, unknown>[]) {
    const rec = f || {}
    const rawPath = String(rec.path ?? rec.name ?? rec.url ?? '').trim()
    const rawUrl = String(rec.url ?? '').trim()
    if (!rawPath && !rawUrl) continue

    const isMd = /\.md$/i.test(rawPath || rawUrl)
    if (!isMd) continue

    const segments = (rawPath || rawUrl).split(/[/\\]/).filter(Boolean)
    if (!segments.length) continue

    let children = rootChildren
    let depth = 0
    let parentPath = ''

    for (let i = 0; i < segments.length - 1; i++) {
      const seg = segments[i]
      if (!seg) continue
      const dir = ensureDir(children, seg, depth, parentPath || '')
      children = dir.children || (dir.children = [])
      parentPath = dir.fullPath ?? seg
      depth += 1
    }

    const baseName = segments[segments.length - 1] || rawPath || rawUrl
    let displayName = baseName.replace(/\.md$/i, '')
    displayName = displayName.replace(/_doc$/i, '')
    const url = resolveBackendStaticUrl(rawUrl || rawPath)

    const item: FileItem = {
      name: displayName,
      url,
      depth,
      isDir: false,
      expanded: false,
      fullPath: rawPath || rawUrl,
    }

    children.push(item)
  }

  if (options.resolvedUrlWithHeadings) {
    const { url, headings } = options.resolvedUrlWithHeadings
    const attach = (nodes: FileItem[]) => {
      for (const node of nodes) {
        if (!node.isDir && node.url === url && headings?.length) {
          node.headings = headings.map((h) => ({
            level: h.level,
            title: h.title,
            id: h.id,
          }))
          return true
        }
        if (node.children && node.children.length && attach(node.children)) return true
      }
      return false
    }
    attach(rootChildren)
  }

  return rootChildren
}

const escapeHtml = (value: string) =>
  String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')

const extractTitleFromMarkdown = (content: string) => {
  const lines = content.split('\n')
  for (const line of lines) {
    const trimmed = line.trim()
    if (trimmed.startsWith('# ')) {
      return trimmed.slice(2).trim()
    }
  }
  return ''
}

// Markdown renderer + TOC extractor (markdown-it + markdown-it-anchor)
const md = new MarkdownIt({
  html: false,
  linkify: true,
  typographer: true,
  highlight: (str, lang) => {
    if (lang && hljs.getLanguage(lang)) {
      try {
        return `<pre class="hljs"><code>${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`
      } catch (__) {
        return `<pre class="hljs"><code>${escapeHtml(str)}</code></pre>`
      }
    }
    return `<pre class="hljs"><code>${escapeHtml(str)}</code></pre>`
  },
}).use(anchor, {
  permalink: false,
  // keep default slugify behavior
})

type FenceRule = Exclude<typeof md.renderer.rules.fence, undefined>
type FenceParams = Parameters<FenceRule>

const builtInFence = md.renderer.rules.fence?.bind(md.renderer.rules)
const defaultFence: FenceRule = builtInFence
  ? (builtInFence as FenceRule)
  : (((
      tokens: FenceParams[0],
      idx: FenceParams[1],
      options: FenceParams[2],
      env: FenceParams[3],
      self: FenceParams[4]
    ) => self.renderToken(tokens, idx, options)) as FenceRule)

md.renderer.rules.fence = (
  tokens: FenceParams[0],
  idx: FenceParams[1],
  options: FenceParams[2],
  env: FenceParams[3],
  self: FenceParams[4]
) => {
  const token = tokens[idx]
  if (!token) {
    return defaultFence(tokens, idx, options, env, self)
  }
  const info = (token.info || '').trim()
  if (info === 'mermaid') {
    const content = token.content || ''
    const zoomIconSvg =
      '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
      '<path fill="currentColor" d="M15.5 14h-.79l-.28-.27A6.471 6.471 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79L19 20.5 20.5 19 15.5 14zm-6 0C8.01 14 6 11.99 6 9.5S8.01 5 10.5 5 15 7.01 15 9.5 12.99 14 10.5 14zm1-7h-2v2H8v2h1.5v1.5h2V11H13V9.5h-1.5V7z"/></svg>'
    return `<div class="mermaid-container"><div class="mermaid">${escapeHtml(
      content
    )}</div><button class="mermaid-zoom-btn" title="Zoom" aria-label="Zoom diagram">${zoomIconSvg}</button></div>`
  }
  return defaultFence(tokens, idx, options, env, self)
}

const renderMarkdown = (markdown: string) => {
  const env: Record<string, unknown> = {}
  const html = md.render(markdown, env)

  // parse tokens to extract headings and their ids
  const tokens = md.parse(markdown, env)
  const headings: { level: number; title: string; id: string }[] = []
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i]
    if (!t) continue
    if (t.type === 'heading_open') {
      const level = Number(t.tag.replace('h', '')) || 1
      // try to find id in attrs
      let id = ''
      if (Array.isArray(t.attrs)) {
        const attrs = t.attrs as [string, string][]
        const idAttr = attrs.find((a) => a[0] === 'id')
        if (idAttr) id = String(idAttr[1])
      }
      // next token should be inline with content
      const inline = tokens[i + 1]
      const title = inline && inline.type === 'inline' ? String(inline.content || '') : ''
      if (id && title) headings.push({ level, title, id })
    }
  }

  return { html, headings }
}

const withPartialNotice = (html: string, url?: string) => {
  if (!url || !url.includes('/partial-wiki/files/')) return html
  return `<blockquote>未发布部分产物</blockquote>${html}`
}

const getMermaidThemeVariables = () => {
  // Return empty object to use default colorful theme
  return {}
}

const ensureMermaid = () => {
  if (typeof window === 'undefined') return false
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: 'default',
    // themeVariables: getMermaidThemeVariables(),
  })
  return true
}

const zoomModalVisible = ref(false)
const zoomSvgHtml = ref('')
const zoomScale = ref(1)
const zoomTranslate = ref({ x: 0, y: 0 })
const isDragging = ref(false)
const dragStart = ref({ x: 0, y: 0 })
const lastTranslate = ref({ x: 0, y: 0 })

const openZoomModal = (html: string) => {
  zoomSvgHtml.value = html
  zoomModalVisible.value = true
  zoomScale.value = 1.5
  zoomTranslate.value = { x: 0, y: 0 }
  lastTranslate.value = { x: 0, y: 0 }
  document.body.style.overflow = 'hidden'
}

const closeZoomModal = () => {
  zoomModalVisible.value = false
  document.body.style.overflow = ''
}

const handleZoom = (e: WheelEvent) => {
  const delta = e.deltaY > 0 ? 0.9 : 1.1
  zoomScale.value = Math.max(0.1, Math.min(5, zoomScale.value * delta))
}

const startDrag = (e: MouseEvent) => {
  isDragging.value = true
  dragStart.value = { x: e.clientX, y: e.clientY }
  lastTranslate.value = { ...zoomTranslate.value }
}

const onDrag = (e: MouseEvent) => {
  if (!isDragging.value) return
  const dx = e.clientX - dragStart.value.x
  const dy = e.clientY - dragStart.value.y
  zoomTranslate.value = {
    x: lastTranslate.value.x + dx,
    y: lastTranslate.value.y + dy,
  }
}

const stopDrag = () => {
  isDragging.value = false
}

const zoomStyle = computed(() => ({
  transform: `translate(${zoomTranslate.value.x}px, ${zoomTranslate.value.y}px) scale(${zoomScale.value})`,
  transformOrigin: 'center center',
  cursor: isDragging.value ? 'grabbing' : 'grab',
}))

// Chat overlay visibility
const chatVisible = ref(false)
const toggleChat = async () => {
  chatVisible.value = !chatVisible.value
}

const attachZoomListeners = () => {
  if (!docContentRef.value) return
  const container = docContentRef.value.getElement()
  if (!container) return
  const btns = container.querySelectorAll('.mermaid-zoom-btn')
  btns.forEach((btn) => {
    const newBtn = btn.cloneNode(true)
    if (btn.parentNode) {
      btn.parentNode.replaceChild(newBtn, btn)
      newBtn.addEventListener('click', (e) => {
        const target = e.currentTarget as HTMLElement
        const container = target.closest('.mermaid-container')
        const mermaidDiv = container?.querySelector('.mermaid')
        if (mermaidDiv) {
          openZoomModal(mermaidDiv.innerHTML)
        }
      })
    }
  })
}

const renderMermaidDiagrams = async () => {
  if (!docContentRef.value) return
  await nextTick()
  const container = docContentRef.value.getElement()
  if (!container) return
  const nodes = container.querySelectorAll<HTMLElement>('.mermaid')
  if (!nodes.length || !ensureMermaid()) return
  try {
    await mermaid.run({ nodes })
    attachZoomListeners()
  } catch (error) {
    console.warn('Failed to render mermaid diagrams', error)
  }
}

const attachHeadingsToResolvedUrl = (
  section: TocSection,
  fileUrl: string,
  headings: { level: number; title: string; id: string }[] | undefined
) => {
  if (!section || !section.items || !fileUrl || !headings || !headings.length) return
  const resolved = resolveBackendStaticUrl(String(fileUrl))
  for (const it of section.items) {
    if (it.url === resolved) {
      ;(it as FileItem).headings = headings.map((h) => ({
        level: h.level,
        title: h.title,
        id: h.id,
      }))
      break
    }
  }
}

const scrollToHeading = async (id: string) => {
  if (docContentRef.value) {
    await docContentRef.value.scrollToHeading(id)
  }
}

const findSectionIndexById = (id: string, platform = repoPlatform.value) =>
  tocSections.value.findIndex((section) => section.id === id && section.platform === platform)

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

async function loadDocumentationLegacy(section: TocSection, needUpdate = false) {
  if (!section) return

  // Clear old polling
  stopGenerationPolling()
  hasLoadedAnyFile.value = false
  progressExpanded.value = false

  if (streamController.value) {
    streamController.value.abort()
    streamController.value = null
  }

  const controller = new AbortController()
  streamController.value = controller
  activeGenerationTaskId.value = null
  isStreaming.value = true
  currentProgress.value = 5
  progressLogs.value = ['Connecting to documentation stream...']
  docContent.value = ''

  // Start polling for newly generated files
  pollInterval.value = setInterval(async () => {
    await pollGeneratedFiles(section)
  }, 30000)

  let loadedFromStream = false

  try {
    const lastEvent = await generateDocStream(
      {
        mode: generationMode.value,
        request: {
          owner: section.owner,
          repo: section.repo,
          platform: section.platform,
          need_update: needUpdate,
        },
      },
      async (event: BaseResponse<unknown>) => {
        if (!event) return

        if (event.code !== 200) {
          const message = event.message || 'Unexpected response from stream.'
          progressLogs.value.push(message)
          const errorDetail = (event.data as StreamData | undefined)?.error
          if (errorDetail) {
            progressLogs.value.push(errorDetail)
          }
          return
        }

        const data = event.data as StreamData

        if (typeof data?.task_id === 'string' && data.task_id) {
          activeGenerationTaskId.value = data.task_id
          await pollGeneratedFiles(section)
        }

        if (data?.stage) {
          const message = data.message || event.message || `Processing ${data.stage}`
          progressLogs.value.push(message)
          if (typeof data.progress === 'number') {
            currentProgress.value = data.progress
          }
          await nextTick()
        }

        // Check for generation complete flag
        if ((data as Record<string, unknown>)?.generation_complete === true) {
          currentProgress.value = 100
          progressLogs.value.push('✅ Documentation generation complete')
          activeGenerationTaskId.value = null
          stopGenerationPolling()
          await pollWikiFiles(section)
        }

        if (data?.wiki_url) {
          currentProgress.value = 100
          progressLogs.value.push('Documentation ready.')
          // Render generated file list (do not fetch from /wikis)
          const files = (data.files as unknown[]) || []
          if (files.length === 1) {
            // Directly load the single file
            const file = files[0] as Record<string, unknown>
            const url = typeof file.url === 'string' ? file.url : undefined
            let fileHeadings: HeadingItem[] | undefined = undefined
            let resolvedUrl = ''
            if (url) {
              try {
                const resolved = resolveBackendStaticUrl(url)
                resolvedUrl = resolved
                progressLogs.value.push(`Loading file from ${resolved}`)
                const response = await fetch(resolved)
                if (response.ok) {
                  const content = await response.text()
                  // If looks like markdown, render HTML + extract headings
                  const isMd = typeof url === 'string' && /\.md$/i.test(url)
                  if (isMd || content.trim().startsWith('#') || content.includes('\n# ')) {
                    const { html, headings } = renderMarkdown(content)
                    docContent.value = withPartialNotice(html, url)
                    fileHeadings = headings.map((h) => ({
                      level: h.level,
                      title: h.title,
                      id: h.id,
                    }))
                    const title = extractTitleFromMarkdown(content)
                    section.title = title || section.repo
                  } else {
                    docContent.value = withPartialNotice(`<pre>${escapeHtml(content)}</pre>`, url)
                    const title = extractTitleFromMarkdown(content)
                    if (title) {
                      section.title = title
                    } else {
                      section.title = section.repo
                    }
                  }
                } else {
                  docContent.value = `<p>Failed to load document: ${response.status}</p>`
                }
              } catch (error) {
                docContent.value = `<p>Error loading document: ${String(error)}</p>`
              }
            }
            // Populate TOC with the single file (only markdown, with optional headings)
            const index = findSectionIndexById(section.id, section.platform)
            if (index >= 0 && tocSections.value[index]) {
              tocSections.value[index].items = buildTocItems(files as unknown[], {
                resolvedUrlWithHeadings: resolvedUrl
                  ? {
                      url: resolvedUrl,
                      headings: fileHeadings,
                    }
                  : undefined,
              })
            }
          } else if (files.length > 1) {
            // Only update docContent if user hasn't selected a document to read
            // This prevents overriding the user's current reading document
            if (!selectedUrl.value) {
              const listHtml = `<h3>Generated Files (${files.length})</h3><ul>${(files as unknown[])
                .map((f) => {
                  const rec = f as Record<string, unknown>
                  return `<li><a href="#" data-url="${escapeHtml(String(rec.url ?? ''))}">${escapeHtml(
                    String(rec.path ?? rec.name ?? rec.url ?? 'file')
                  )}</a></li>`
                })
                .join('')}</ul>`
              docContent.value = listHtml
            }
            // Update TOC with markdown files only (always update sidebar)
            const index = findSectionIndexById(section.id, section.platform)
            if (index >= 0 && tocSections.value[index]) {
              tocSections.value[index].items = buildTocItems(files as unknown[])
            }
          } else {
            docContent.value = `<pre>${escapeHtml(JSON.stringify(data, null, 2))}</pre>`
          }
          loadedFromStream = true
          await nextTick()
          if (docContentRef.value) {
            docContentRef.value.scrollToTop()
          }

          // Fetch title from first file if available (only for multiple files)
          if (files.length > 1 && files.length > 0) {
            const firstFile = files[0] as Record<string, unknown>
            const url = typeof firstFile.url === 'string' ? firstFile.url : undefined
            if (url) {
              try {
                const resolved = resolveBackendStaticUrl(String(url))
                const response = await fetch(resolved)
                if (response.ok) {
                  const content = await response.text()
                  const title = extractTitleFromMarkdown(content)
                  if (title) {
                    section.title = title
                  } else {
                    section.title = section.repo
                  }
                }
              } catch (e) {
                console.error('Failed to fetch title:', e)
                section.title = section.repo
              }
            }
          }
        }
      },
      { signal: controller.signal }
    )

    if (!loadedFromStream && lastEvent?.code === 200) {
      const data = lastEvent.data as StreamData | undefined
      // Render files or data summary instead of fetching /wikis
      const files = (data as unknown as Record<string, unknown>)?.files || []
      if (Array.isArray(files) && files.length === 1) {
        // Directly load the single file
        const file = files[0] as Record<string, unknown>
        const url = typeof file.url === 'string' ? file.url : undefined
        if (url) {
          try {
            const response = await fetch(resolveBackendStaticUrl(url))
            if (response.ok) {
              const content = await response.text()
              const isMd = typeof url === 'string' && /\.md$/i.test(url)
              let fileHeadings: HeadingItem[] | undefined = undefined
              let resolvedUrl = ''
              if (url) resolvedUrl = resolveBackendStaticUrl(url)
              if (isMd || content.trim().startsWith('#') || content.includes('\n# ')) {
                const { html, headings } = renderMarkdown(content)
                docContent.value = withPartialNotice(html, url)
                fileHeadings = headings.map((h) => ({ level: h.level, title: h.title, id: h.id }))
                const title = extractTitleFromMarkdown(content)
                section.title = title || section.repo
              } else {
                docContent.value = withPartialNotice(`<pre>${escapeHtml(content)}</pre>`, url)
                const title = extractTitleFromMarkdown(content)
                if (title) section.title = title
                else section.title = section.repo
              }
              // populate TOC linking and attach headings if present (markdown only)
              section.items = buildTocItems(files as unknown[], {
                resolvedUrlWithHeadings: resolvedUrl
                  ? { url: resolvedUrl, headings: fileHeadings }
                  : undefined,
              })
            } else {
              docContent.value = `<p>Failed to load document: ${response.status}</p>`
            }
          } catch (error) {
            docContent.value = `<p>Error loading document: ${String(error)}</p>`
          }
        }
        // Populate TOC with markdown files only
        section.items = buildTocItems(files as unknown[])
      } else if (Array.isArray(files) && files.length > 1) {
        // Only update docContent if user hasn't selected a document to read
        if (!selectedUrl.value) {
          docContent.value = `<h3>Generated Files (${files.length})</h3><ul>${(files as unknown[])
            .map((f) => {
              const rec = f as Record<string, unknown>
              return `<li>${escapeHtml(String(rec.path ?? rec.name ?? rec.url ?? 'file'))}</li>`
            })
            .join('')}</ul>`
        }
        // Update TOC with markdown files only (always update sidebar)
        section.items = buildTocItems(files as unknown[])
      } else {
        docContent.value = `<pre>${escapeHtml(JSON.stringify(data || lastEvent, null, 2))}</pre>`
      }
      await nextTick()
      if (docContentRef.value) {
        docContentRef.value.scrollToTop()
      }

      // Fetch title from first file if available (only for multiple files)
      if (Array.isArray(files) && files.length > 1 && files.length > 0) {
        const firstFile = files[0] as Record<string, unknown>
        const url = typeof firstFile.url === 'string' ? firstFile.url : undefined
        if (url) {
          try {
            const response = await fetch(resolveBackendStaticUrl(String(url)))
            if (response.ok) {
              const content = await response.text()
              const title = extractTitleFromMarkdown(content)
              if (title) {
                section.title = title
              } else {
                section.title = section.repo
              }
            }
          } catch (e) {
            console.error('Failed to fetch title:', e)
            section.title = section.repo
          }
        }
      }
    }
  } catch (error) {
    if (controller.signal.aborted) {
      return
    }
    const message = error instanceof Error ? error.message : 'Failed to stream documentation.'
    progressLogs.value.push(message)
    console.error('Failed to stream documentation:', error)
  } finally {
    if (!controller.signal.aborted) {
      isStreaming.value = false
      activeGenerationTaskId.value = null
    }
    if (streamController.value === controller) {
      streamController.value = null
    }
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
    } catch (err) {
      console.debug('Failed to refresh generation task after event', err)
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
          } catch (pollError) {
            console.debug('Task polling fallback failed', pollError)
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
  if (useLegacyGenerationStream) {
    await loadDocumentationLegacy(section, needUpdate)
    return
  }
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
      const index = findSectionIndexById(section.id, section.platform)
      if (index >= 0 && tocSections.value[index]) {
        tocSections.value[index].items = buildTocItems(files)
      }
      const firstFile = findFirstMarkdownFile(section.items)
      if (firstFile) {
        await selectItemByNode(firstFile)
      }
      isStreaming.value = false
    } else if (openedFromHistory.value) {
      currentProgress.value = 0
      progressLogs.value = ['本地文档已不存在，请返回历史页刷新。']
      docContent.value =
        '<h3>文档已不存在</h3><p>这个历史记录对应的本地文档已经被删除或移动。请返回历史页刷新列表，或从首页重新生成文档。</p><p><a href="/history">返回历史页</a></p>'
      tocSections.value = tocSections.value.map((item) =>
        item.id === section.id ? { ...item, items: [] } : item
      )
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

// Collect all headings from the TOC tree recursively
function collectHeadingsMap(items?: FileItem[]): Map<string, HeadingItem[]> {
  const map = new Map<string, HeadingItem[]>()
  if (!items) return map
  const walk = (nodes: FileItem[]) => {
    for (const node of nodes) {
      if (!node.isDir && node.url && node.headings && node.headings.length) {
        map.set(node.url, node.headings)
      }
      if (node.children) walk(node.children)
    }
  }
  walk(items)
  return map
}

// Restore headings to the new TOC tree
function restoreHeadingsToItems(items: FileItem[], headingsMap: Map<string, HeadingItem[]>) {
  const walk = (nodes: FileItem[]) => {
    for (const node of nodes) {
      if (!node.isDir && node.url) {
        const headings = headingsMap.get(node.url)
        if (headings) {
          node.headings = headings
        }
      }
      if (node.children) walk(node.children)
    }
  }
  walk(items)
}

// Update TOC with new files while preserving existing headings
function updateTocWithNewFiles(section: TocSection, newFiles: unknown[]) {
  const index = findSectionIndexById(section.id, section.platform)
  if (index >= 0 && tocSections.value[index]) {
    // Collect existing headings before rebuilding
    const existingHeadings = collectHeadingsMap(tocSections.value[index].items)
    // Rebuild TOC with new files
    const newItems = buildTocItems(newFiles)
    // Restore headings to matching items
    restoreHeadingsToItems(newItems, existingHeadings)
    tocSections.value[index].items = newItems
  }
}

// Find first markdown file
function findFirstMarkdownFile(items?: FileItem[]): FileItem | null {
  if (!items || items.length === 0) return null
  for (const item of items) {
    if (!item.isDir && item.url) return item
    if (item.children) {
      const found = findFirstMarkdownFile(item.children)
      if (found) return found
    }
  }
  return null
}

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

const normalizeReferencePath = (value?: string | null) =>
  String(value || '')
    .replace(/\\/g, '/')
    .replace(/^\/+/, '')
    .split('#')[0]

const findTocItemByReference = (reference: RagSource): FileItem | null => {
  const refUrl = reference.url ? resolveBackendStaticUrl(reference.url).split('#')[0] : ''
  const refPath = normalizeReferencePath(reference.path)
  const refUrlPath = normalizeReferencePath(reference.url)

  const visit = (items?: FileItem[]): FileItem | null => {
    for (const item of items || []) {
      if (item.isDir) {
        const child = visit(item.children)
        if (child) return child
        continue
      }

      const itemUrl = item.url ? resolveBackendStaticUrl(item.url).split('#')[0] : ''
      const itemFullPath = normalizeReferencePath(item.fullPath)
      const itemUrlPath = normalizeReferencePath(item.url)

      if (refUrl && itemUrl === refUrl) return item
      if (refPath && itemFullPath === refPath) return item
      if (refPath && itemUrlPath.endsWith(`/${refPath}`)) return item
      if (refUrlPath && itemUrlPath.endsWith(refUrlPath)) return item
    }
    return null
  }

  for (const section of tocSections.value) {
    if (
      section.owner === owner.value &&
      section.repo === repoName.value &&
      section.platform === repoPlatform.value
    ) {
      const found = visit(section.items)
      if (found) return found
    }
  }

  return visit(tocSections.value.flatMap((section) => section.items || []))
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
  console.debug('[RepoDetail] handleSend called:', text)
  emit('send', text)
  query.value = ''

  // open chat panel and forward the message to LargeChat
  chatVisible.value = true
  await nextTick()
  try {
    const inst = largeChatRef.value as unknown as { receiveMessage?: (text: string) => void }
    if (inst && typeof inst.receiveMessage === 'function') {
      console.debug('[RepoDetail] forwarding to LargeChat.receiveMessage')
      inst.receiveMessage(text)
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

const handleNewRepo = () => {
  router.push('/')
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
  /* overlay the entire content-wrapper */
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  display: flex;
  align-items: flex-start;
  justify-content: center;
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

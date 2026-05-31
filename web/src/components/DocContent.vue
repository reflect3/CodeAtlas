<template>
  <main class="doc">
    <div v-if="showTop" class="subtitle-top" aria-hidden="true">{{ currentTitle }}</div>
    <div class="doc-inner" ref="docInnerRef">
      <div v-if="showTop" class="fade fade-top" aria-hidden="true"></div>
      <ProgressBar
        v-if="isStreaming && progressLogs.length > 0"
        :progress="progress"
        :logs="progressLogs"
        :isMini="progressIsMini"
        @activate="emit('progress-activate')"
      />
      <div v-html="content"></div>
    </div>
  </main>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted, nextTick, watch } from 'vue'
import ProgressBar from './ProgressBar.vue'

interface Props {
  content: string
  isStreaming?: boolean
  progressLogs?: string[]
  progress?: number
  hasLoadedAnyFile: boolean
  progressIsMini?: boolean
}

const props = withDefaults(defineProps<Props>(), {
  isStreaming: false,
  progressLogs: () => [],
  progress: 0,
  hasLoadedAnyFile: false,
  progressIsMini: false,
})

const docInnerRef = ref<HTMLElement | null>(null)
const showTop = ref(false)
const showBottom = ref(false)
const currentTitle = ref('')

const updateFades = () => {
  const el = docInnerRef.value
  if (!el) return
  showTop.value = el.scrollTop > 0
  showBottom.value =
    el.scrollHeight > el.clientHeight && el.scrollTop + el.clientHeight < el.scrollHeight - 1
}

const emit = defineEmits<{
  (e: 'scroll', event: Event): void
  (e: 'progress-activate'): void
}>()

const updateTitle = () => {
  const docInner = docInnerRef.value
  if (!docInner) return

  //获取1,2级标题元素
  const headings = docInner.querySelectorAll('h1,h2')

  let nearest: Element | null = null
  const containerTop = docInner.getBoundingClientRect().top

  headings.forEach((h) => {
    const hTop = (h as HTMLElement).getBoundingClientRect().top

    // 如果标题已经滚过顶部（<= 0），它是候选
    if (hTop <= containerTop + 5) {
      nearest = h
    }
  })

  // 如果找到了 nearest，就用它的文字；如果没找到（比如没滚动或者没有 h 标签），就清空
  currentTitle.value = nearest ? (nearest as HTMLElement).textContent || '' : ''
}

onMounted(() => {
  nextTick(() => {
    updateFades()
    updateTitle()
    const el = docInnerRef.value
    if (!el) return
    const scrollHandler = () => {
      updateFades()
      updateTitle()
      emit('scroll', new Event('scroll'))
    }
    el.addEventListener('scroll', scrollHandler, { passive: true })
    window.addEventListener('resize', updateFades)
  })
})

onUnmounted(() => {
  const el = docInnerRef.value
  if (el) {
    // Note: We can't remove the anonymous function, but this is fine for cleanup
    window.removeEventListener('resize', updateFades)
  }
})

watch(
  () => props.content,
  () => {
    nextTick(() => updateFades())
  }
)

defineExpose({
  scrollToTop: () => {
    if (docInnerRef.value) {
      docInnerRef.value.scrollTop = 0
    }
  },
  scrollToHeading: async (id: string) => {
    await nextTick()
    const container = docInnerRef.value
    if (!container) return
    try {
      const el = container.querySelector(`#${CSS.escape(id)}`)
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' })
      }
    } catch (e) {
      // fallback: try find by name
      const el = container.querySelector(`[id='${id}']`)
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  },
  getElement: () => docInnerRef.value,
})
</script>

<style scoped>
.doc,
.doc-inner,
.doc-inner :deep(*):not(code):not(pre):not(.mermaid) {
  font-family: 'Myriad', 'Noto Serif SC', serif !important;
}

.doc {
  /* 弹性文档列：占据剩余空间 */
  flex: 1 1 auto;
  min-width: 0;
  min-height: 0;
  margin: var(--space-6) 0 0 0;
  position: relative;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  height: calc(100% - 100px);
  /* 卡片容器 */
  background: var(--card-bg);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-card);
}

.doc-inner {
  /* make the inner doc area the only scrollable region */
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overflow-x: auto;
  /* 内边距形成 markdown 内容与卡片边界之间的留白 */
  padding: var(--space-6) var(--space-10) var(--space-5) var(--space-10);
  background: transparent;
  line-height: 1.7;
  /* preserve newlines inside v-html content and allow long words to wrap */
  /* white-space: pre-wrap; */
  white-space: normal;
  overflow-wrap: break-word;
  word-break: break-word;
  /* slim, theme-aware scrollbar */
  scrollbar-width: thin;
  scrollbar-color: var(--border-color) transparent;
}

.doc-inner::-webkit-scrollbar {
  width: 8px;
  height: 8px;
}

.doc-inner::-webkit-scrollbar-track {
  background: transparent;
}

.doc-inner::-webkit-scrollbar-thumb {
  background: var(--border-color);
  border-radius: var(--radius-pill);
}

/* 限制 Markdown 实际内容宽度并居中显示 */
.doc-inner :deep(*) {
  max-width: var(--reading-col);
  margin-left: auto;
  margin-right: auto;
}

/* 标题/正文上下间距节奏 */
.doc-inner :deep(h1),
.doc-inner :deep(h2),
.doc-inner :deep(h3),
.doc-inner :deep(h4),
.doc-inner :deep(h5),
.doc-inner :deep(h6) {
  margin-top: 1.6em;
  margin-bottom: 0.6em;
  line-height: 1.3;
  color: var(--title-color);
  font-weight: 600;
  border-bottom: 1px solid var(--border-color);
  padding-bottom: 6px;
  text-align: left;
  letter-spacing: 0.4px;
}

.doc-inner :deep(p) {
  margin-top: 0;
  margin-bottom: 0.9em;
  font-size: 18px;
}

.doc-inner :deep(ul),
.doc-inner :deep(ol) {
  margin-top: 0.4em;
  margin-bottom: 0.9em;
  padding-left: 1.5em;
  font-size: 16px;
}

.doc-inner :deep(li) {
  margin-top: 0.2em;
  margin-bottom: 0.2em;
  font-size: 16px;
}

.doc-inner :deep(pre) {
  background: var(--hover-bg);
  padding: 16px;
  border-radius: 6px;
  overflow: auto;
  margin-bottom: 1em;
  border: 1px solid var(--border-color);
}

.doc-inner :deep(code) {
  font-family:
    ui-monospace,
    SFMono-Regular,
    SF Mono,
    Menlo,
    Consolas,
    Liberation Mono,
    monospace;
  font-size: 85%;
  background: var(--hover-bg);
  padding: 0.2em 0.4em;
  border-radius: 6px;
}

.doc-inner :deep(pre code) {
  background: transparent;
  padding: 0;
  font-size: 100%;
  white-space: pre;
}

.doc-inner :deep(blockquote) {
  padding: 0 1em;
  color: var(--secondary-text);
  border-left: 0.25em solid var(--border-color);
  margin-bottom: 1em;
}

.doc-inner :deep(table) {
  border-spacing: 0;
  border-collapse: collapse;
  margin-bottom: 1em;
  width: 100%;
}

.doc-inner :deep(th),
.doc-inner :deep(td) {
  padding: 6px 13px;
  border: 1px solid var(--border-color);
}

.doc-inner :deep(tr:nth-child(2n)) {
  background-color: var(--bg-color);
}

.doc-inner :deep(img) {
  max-width: 100%;
  box-sizing: content-box;
  background-color: var(--bg-color);
}

.doc-inner :deep(a) {
  color: var(--link-color, #0969da);
  text-decoration: none;
}

.doc-inner :deep(a:hover) {
  text-decoration: underline;
}

/* Mermaid styles */
.doc-inner :deep(.mermaid-container) {
  position: relative;
  margin: 1em 0;
  text-align: center;
}

.doc-inner :deep(.mermaid) {
  background: var(--placeholder-color, #bbb);
  padding: 10px;
  border-radius: 8px;
  overflow-x: auto;
}

.doc-inner :deep(.mermaid-zoom-btn) {
  position: absolute;
  top: 10px;
  right: 10px;
  background: var(--card-bg);
  border: 1px solid var(--border-color);
  border-radius: 50%;
  width: 32px;
  height: 32px;
  padding: 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  opacity: 0;
  transition: opacity 0.2s;
  z-index: 10;
  color: var(--text-color);
}

.doc-inner :deep(.mermaid-zoom-btn svg) {
  width: 16px;
  height: 16px;
}

.doc-inner :deep(.mermaid-container:hover .mermaid-zoom-btn) {
  opacity: 1;
}

.fade {
  position: sticky;
  left: 0;
  right: 0;
  height: 15px;
  pointer-events: none;
  z-index: 8;
}
.subtitle-top {
  position: sticky;
  top: 0;
  z-index: 20;
  background: var(--card-bg);
  padding: 10px 20px;
  margin-bottom: 10px;
  font-size: 20px;
  font-weight: 600;
  border-bottom: 1px solid var(--border-color);
  color: var(--title-color);
  flex-shrink: 0;
}
.fade-top {
  top: 0;
  background: linear-gradient(to bottom, var(--card-bg), transparent);
}

.fade-bottom {
  bottom: 0;
  background: linear-gradient(to top, var(--card-bg), transparent);
}
</style>

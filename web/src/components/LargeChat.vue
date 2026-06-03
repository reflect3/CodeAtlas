<template>
  <div class="large-chat" :class="{ 'history-collapsed': historyCollapsed }">
    <aside class="conversation-sidebar" aria-label="Chat conversations">
      <div class="conversation-sidebar-header">
        <div class="conversation-sidebar-title">
          <i class="fas fa-comments"></i>
          <span>History</span>
        </div>
        <button
          type="button"
          class="conversation-icon-btn"
          title="Collapse history"
          aria-label="Collapse history"
          :aria-expanded="!historyCollapsed"
          @click="historyCollapsed = true"
        >
          <i class="fas fa-chevron-left"></i>
        </button>
      </div>

      <button
        type="button"
        class="conversation-new"
        title="New conversation"
        @click="createNewConversation"
      >
        <i class="fas fa-plus"></i>
        <span>New chat</span>
      </button>

      <div class="conversation-tabs" aria-label="Chat conversations">
        <div
          v-for="conversation in sortedConversations"
          :key="conversation.id"
          class="conversation-tab-row"
          :class="{ active: conversation.id === activeConversationId }"
        >
          <button
            type="button"
            class="conversation-tab"
            :title="conversation.title"
            @click="switchConversation(conversation.id)"
          >
            <i class="fas fa-comment-alt"></i>
            <span>{{ conversation.title }}</span>
          </button>
          <button
            type="button"
            class="conversation-delete-btn"
            title="Delete conversation"
            aria-label="Delete conversation"
            @click.stop="deleteConversationById(conversation.id)"
          >
            <i class="fas fa-trash"></i>
          </button>
        </div>
      </div>
    </aside>

    <div class="conversation-rail" aria-label="Collapsed chat history">
      <button
        type="button"
        class="conversation-rail-btn"
        title="Expand history"
        aria-label="Expand history"
        :aria-expanded="!historyCollapsed"
        @click="historyCollapsed = false"
      >
        <i class="fas fa-chevron-right"></i>
      </button>
      <button
        type="button"
        class="conversation-rail-btn"
        title="New conversation"
        aria-label="New conversation"
        @click="createNewConversation"
      >
        <i class="fas fa-plus"></i>
      </button>
    </div>

    <section class="chat-main">
      <div class="conversation-toolbar">
        <div class="conversation-current" :title="activeConversation.title">
          <i class="fas fa-comment-alt"></i>
          <span>{{ activeConversation.title }}</span>
        </div>
      </div>

      <div class="chat-container">
        <div class="messages" ref="messagesEl">
          <div
            v-for="m in messages"
            :key="m.id"
            :class="['message-row', m.role === 'user' ? 'user' : 'assistant']"
          >
            <template v-if="m.role === 'assistant' && isActiveStreamingAssistant(m)">
              <div class="progress-row">
                <div class="spinner" aria-hidden="true"></div>
                <div class="node-text">{{ currentNode ?? 'Initializing' }}</div>
              </div>
            </template>

            <details
              v-if="m.role === 'assistant' && m.thinking && m.thinking.trim()"
              class="thinking-section"
            >
              <summary class="thinking-title">
                <i class="fas fa-brain"></i>
                <span>Thinking</span>
              </summary>
              <div class="thinking-text">{{ m.thinking }}</div>
            </details>

            <div class="bubble">
              <div
                v-if="m.role === 'assistant'"
                class="bubble-text"
                v-html="renderAssistantText(m)"
                @click="handleAssistantTextClick($event, m)"
              ></div>
              <div v-else class="bubble-text">{{ m.text }}</div>
            </div>

            <details
              v-if="
                m.role === 'assistant' &&
                displayReferences(m).length > 0 &&
                !isActiveStreamingAssistant(m)
              "
              class="sources-section"
            >
              <summary class="sources-title">
                <i class="fas fa-book-open"></i>
                <span>References</span>
              </summary>
              <ul class="sources-list">
                <li
                  v-for="(src, i) in displayReferences(m)"
                  :key="sourceKey(src, i)"
                  :id="referenceElementId(m.id, src.id || `S${i + 1}`)"
                  class="source-item"
                  :class="{ 'code-source-item': isCodeDisplayReference(src) }"
                  role="button"
                  tabindex="0"
                  @click="handleDisplayReferenceClick(src)"
                  @keydown.enter.prevent="handleDisplayReferenceClick(src)"
                  @keydown.space.prevent="handleDisplayReferenceClick(src)"
                >
                  <i :class="isCodeDisplayReference(src) ? 'fas fa-code' : 'fas fa-file-alt'"></i>
                  <span class="source-id" v-if="src.id">{{ src.id }}</span>
                  <span class="source-path">{{ formatSourcePath(src) }}</span>
                </li>
              </ul>
            </details>

            <div
              v-if="
                m.role === 'assistant' &&
                activeConversation.canRetry &&
                m.id === lastAssistantMessageId &&
                !isStreaming
              "
              class="retry-row"
            >
              <button class="retry-btn" type="button" @click="retryStream" title="Retry">
                <i class="fas fa-redo"></i>
              </button>
              <span class="retry-text">Retry</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  askRagStream,
  type BaseResponse,
  type RagAskResponseData,
  type RagChatMessage,
  type RagCodeReference,
  type RagDocMode,
  type RagMode,
  type RagSource,
} from '../utils/request'
import {
  buildRequestHistory,
  buildStorageKey,
  canApplyStreamEvent,
  cloneChatState,
  cloneConversation,
  createConversation,
  createDefaultChatState,
  createPersistScheduler,
  createChatId,
  deleteConversation,
  getActiveConversation,
  markAssistantAborted,
  markAssistantComplete,
  markAssistantErrored,
  persistChatState,
  restoreChatState,
  sortConversationsForDisplay,
  startRetryTurn,
  startUserTurn,
  toStoredRagCodeReferences,
  toStoredRagSources,
  touchConversation,
  updateAssistantMessage,
  type ChatConversation,
  type ChatMessage,
  type ChatState,
  type StoredRagCodeReference,
  type StoredRagSource,
} from '../utils/chatConversations'
import { buildCodeReferenceUrl } from '../utils/codeReferences'
import { md } from '../utils/markdown'

const WELCOME_TEXT = 'Hello, is there anything I can help with? '
const PERSIST_THROTTLE_MS = 250

type WikiDisplayReference = RagSource & { referenceType: 'wiki' }
type CodeDisplayReference = RagCodeReference & {
  referenceType: 'code'
  title: string
  url: string
  doc_mode: RagDocMode
}
type DisplayReference = WikiDisplayReference | CodeDisplayReference

const props = withDefaults(
  defineProps<{
    placeholder?: string
    owner?: string
    repo?: string
    platform?: string
    mode?: RagMode
    docMode?: RagDocMode
  }>(),
  { placeholder: 'Try to ask me...', platform: 'github', mode: 'fast', docMode: 'sub' }
)

const emit = defineEmits<{
  (e: 'send', text: string): void
  (e: 'streaming', v: boolean): void
  (e: 'open-reference', reference: RagSource): void
}>()

const storageAdapter = {
  getItem: (key: string) => sessionStorage.getItem(key),
  setItem: (key: string, value: string) => sessionStorage.setItem(key, value),
}

const chatState = ref<ChatState>(createDefaultChatState({ welcomeText: WELCOME_TEXT }))
const messagesEl = ref<HTMLElement | null>(null)
const currentNode = ref<string | null>(null)
const historyCollapsed = ref(false)
const activeStreamRunId = ref<string | null>(null)
const activeAssistantMessageId = ref<string | null>(null)
const activeStreamingConversationId = ref<string | null>(null)
let activeAbortController: AbortController | null = null

const persistScheduler = createPersistScheduler(storageAdapter, {
  delayMs: PERSIST_THROTTLE_MS,
  welcomeText: WELCOME_TEXT,
  onError: (error) => console.warn('[LargeChat] scheduled persist failed', error),
})

const storageKey = computed(() =>
  buildStorageKey(props.platform || 'github', props.docMode, props.owner, props.repo)
)

const activeConversationId = computed(() => chatState.value.activeConversationId)
const activeConversation = computed(() => getActiveConversation(chatState.value))
const messages = computed(() => activeConversation.value.messages)
const sortedConversations = computed(() =>
  sortConversationsForDisplay(chatState.value.conversations)
)
const isStreaming = computed(
  () =>
    Boolean(activeStreamRunId.value) &&
    activeStreamingConversationId.value === activeConversationId.value
)

const lastAssistantMessageId = computed(() => {
  for (let i = messages.value.length - 1; i >= 0; i--) {
    const message = messages.value[i]
    if (message.role === 'assistant') return message.id
  }
  return null
})

const scrollToBottom = async () => {
  await nextTick()
  const el = messagesEl.value
  if (el) el.scrollTop = el.scrollHeight
}

const findConversation = (conversationId: string) =>
  chatState.value.conversations.find((conversation) => conversation.id === conversationId)

const findAssistantMessage = (conversationId: string, assistantMessageId: string) =>
  findConversation(conversationId)?.messages.find(
    (message) => message.id === assistantMessageId && message.role === 'assistant'
  )

const applyChatState = (nextState: ChatState) => {
  chatState.value = cloneChatState(nextState)
}

const replaceConversation = (conversation: ChatConversation) => {
  chatState.value = {
    activeConversationId: chatState.value.activeConversationId,
    conversations: chatState.value.conversations.map((item) =>
      item.id === conversation.id ? cloneConversation(conversation) : item
    ),
  }
}

const snapshotWithTouchedConversation = (conversationId: string): ChatState => ({
  activeConversationId: chatState.value.activeConversationId,
  conversations: chatState.value.conversations.map((conversation) =>
    conversation.id === conversationId
      ? touchConversation(conversation)
      : cloneConversation(conversation)
  ),
})

const persistNow = (key = storageKey.value) => {
  try {
    const persisted = persistChatState(key, storageAdapter, chatState.value, {
      welcomeText: WELCOME_TEXT,
    })
    applyChatState(persisted)
  } catch (error) {
    console.warn('[LargeChat] persist messages failed', error)
  }
}

const restoreCurrentProjectState = () => {
  try {
    const restored = restoreChatState(storageKey.value, storageAdapter, {
      welcomeText: WELCOME_TEXT,
    })
    applyChatState(restored)
  } catch (error) {
    console.warn('[LargeChat] restore messages failed', error)
    applyChatState(createDefaultChatState({ welcomeText: WELCOME_TEXT }))
  }
}

const clearActiveStreamState = () => {
  activeStreamRunId.value = null
  activeAssistantMessageId.value = null
  activeStreamingConversationId.value = null
  currentNode.value = null
  activeAbortController = null
  emit('streaming', false)
}

const abortActiveStream = (persist = true, persistKey = storageKey.value) => {
  const conversationId = activeStreamingConversationId.value
  const assistantMessageId = activeAssistantMessageId.value
  const conversation = conversationId ? findConversation(conversationId) : null

  if (conversation && assistantMessageId) {
    replaceConversation(markAssistantAborted(conversation, assistantMessageId))
    if (persist) persistNow(persistKey)
  }

  if (activeAbortController) activeAbortController.abort()
  clearActiveStreamState()
}

const isActiveStreamingAssistant = (message: ChatMessage) =>
  isStreaming.value &&
  message.role === 'assistant' &&
  message.id === activeAssistantMessageId.value &&
  activeStreamingConversationId.value === activeConversationId.value

const switchConversation = (conversationId: string) => {
  if (conversationId === activeConversationId.value) return
  abortActiveStream(true)
  const targetConversation = findConversation(conversationId)
  chatState.value = {
    activeConversationId: conversationId,
    conversations: chatState.value.conversations.map((conversation) =>
      conversation.id === conversationId && targetConversation
        ? touchConversation(conversation)
        : cloneConversation(conversation)
    ),
  }
  persistNow(storageKey.value)
  void scrollToBottom()
}

const createNewConversation = () => {
  abortActiveStream(true)
  const conversation = createConversation({ welcomeText: WELCOME_TEXT })
  chatState.value = {
    activeConversationId: conversation.id,
    conversations: [conversation, ...chatState.value.conversations.map(cloneConversation)],
  }
  persistNow(storageKey.value)
  void scrollToBottom()
}

const deleteConversationById = (conversationId: string) => {
  if (conversationId === activeStreamingConversationId.value) {
    abortActiveStream(false)
  }
  persistScheduler.cancel()
  chatState.value = deleteConversation(chatState.value, conversationId, {
    welcomeText: WELCOME_TEXT,
  })
  persistNow(storageKey.value)
  void scrollToBottom()
}

onMounted(() => {
  restoreCurrentProjectState()
})

watch(storageKey, (_newKey, oldKey) => {
  persistScheduler.flush()
  abortActiveStream(true, oldKey ?? null)
  restoreCurrentProjectState()
})

onUnmounted(() => {
  persistScheduler.flush()
  abortActiveStream(true)
  persistNow(storageKey.value)
})

const toRagSources = (sources: StoredRagSource[] | undefined): WikiDisplayReference[] =>
  (sources || []).map((source) => ({
    id: source.id || '',
    title: source.title || '',
    path: source.path || '',
    url: source.url || '',
    doc_mode: source.doc_mode || props.docMode,
    referenceType: 'wiki',
  }))

const toRagCodeReferences = (
  references: StoredRagCodeReference[] | undefined
): CodeDisplayReference[] =>
  (references || [])
    .map((reference, index): CodeDisplayReference | null => {
      const path = reference.path?.trim()
      const startLine = Number(reference.start_line)
      const endLine = Number(reference.end_line)
      if (!path || !Number.isFinite(startLine) || !Number.isFinite(endLine)) return null
      if (startLine <= 0 || endLine <= 0) return null

      return {
        id: reference.id || `C${index + 1}`,
        path,
        start_line: startLine,
        end_line: endLine,
        symbol: reference.symbol || '',
        kind: reference.kind || '',
        branch: reference.branch || '',
        source_branch: reference.source_branch || '',
        commit: reference.commit || '',
        title: path,
        url: '',
        doc_mode: props.docMode,
        referenceType: 'code',
      }
    })
    .filter((reference): reference is CodeDisplayReference => Boolean(reference))

const normalizeReferenceId = (id: string) => id.trim().toUpperCase()

const escapeAttribute = (value: string) =>
  value.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;')

const citationTokenPattern =
  /(?:【\s*((?:[sScC]\d+\s*(?:[,，]\s*)?)*)\s*】|\[\s*((?:[sScC]\d+\s*(?:[,，]\s*)?)*)\s*\])/g
const citationIdPattern = /[sScC]\d+/g

const parseCitationIds = (token: string): string[] => {
  const ids = new Set<string>()
  for (const match of token.matchAll(citationIdPattern)) {
    ids.add(normalizeReferenceId(match[0]))
  }
  return [...ids]
}

const buildCitationLink = (messageId: string, referenceId: string) => {
  const safeId = escapeAttribute(referenceId)
  const href = `#${referenceElementId(messageId, referenceId)}`
  return `<a class="citation-link" href="${escapeAttribute(href)}" data-reference-id="${safeId}" title="Open ${safeId}">${safeId}</a>`
}

const knownReferenceIds = (message: ChatMessage) =>
  new Set(displayReferences(message).map((reference) => normalizeReferenceId(reference.id || '')))

const appendCitationsToHtmlBlock = (messageId: string, knownIds: Set<string>, content: string) => {
  const referenceIds: string[] = []
  const contentWithoutInlineCitations = content.replace(citationTokenPattern, (token: string) => {
    const ids = parseCitationIds(token).filter((id) => knownIds.has(id))
    if (ids.length === 0) return token
    for (const id of ids) {
      if (!referenceIds.includes(id)) referenceIds.push(id)
    }
    return ''
  })

  if (referenceIds.length === 0) return content

  const citations = referenceIds.map((id) => buildCitationLink(messageId, id)).join('')
  return `${contentWithoutInlineCitations.trimEnd()} <span class="citation-cluster">${citations}</span>`
}

const appendParagraphCitations = (html: string, message: ChatMessage) => {
  const knownIds = knownReferenceIds(message)
  return html
    .replace(/<p>([\s\S]*?)<\/p>/g, (_paragraph, content: string) => {
      return `<p>${appendCitationsToHtmlBlock(message.id, knownIds, content)}</p>`
    })
    .replace(/<li>([\s\S]*?)<\/li>/g, (_item, content: string) => {
      return `<li>${appendCitationsToHtmlBlock(message.id, knownIds, content)}</li>`
    })
}

const renderAssistantText = (message: ChatMessage): string => {
  if (!message.text || !message.text.trim()) return 'Loading...'
  return appendParagraphCitations(md.render(message.text), message)
}

const updateCapturedConversation = (
  capturedConversationId: string,
  updater: (conversation: ChatConversation) => ChatConversation
) => {
  const conversation = findConversation(capturedConversationId)
  if (!conversation) return null
  const updated = updater(conversation)
  replaceConversation(updated)
  return updated
}

const streamCanApply = (
  capturedStorageKey: string | null,
  capturedConversationId: string,
  capturedStreamRunId: string,
  capturedAssistantMessageId: string
) =>
  canApplyStreamEvent(
    {
      currentStorageKey: storageKey.value,
      activeConversationId: activeConversationId.value,
      activeStreamRunId: activeStreamRunId.value,
      assistantMessage: findAssistantMessage(capturedConversationId, capturedAssistantMessageId),
    },
    {
      capturedStorageKey,
      capturedConversationId,
      capturedStreamRunId,
      capturedAssistantMessageId,
    }
  )

const extractStreamPayload = (event: BaseResponse<RagAskResponseData>) => {
  const d = event.data ?? event
  let node: unknown = null
  let delta: string | null = null
  let thinking: string | null = null
  let thinkingDelta: string | null = null
  let sources: string[] | null = null
  let references: StoredRagSource[] | null = null
  let codeReferences: StoredRagCodeReference[] | null = null
  let errorMessage: string | null = null

  if (d && typeof d === 'object') {
    const obj = d as unknown as Record<string, unknown>
    if ('node' in obj) node = obj.node ?? null
    else if ('data' in obj && obj.data && typeof obj.data === 'object') {
      node = (obj.data as Record<string, unknown>).node ?? null
    }

    if ('delta' in obj && obj.delta) delta = String(obj.delta)
    if ('thinking_delta' in obj && obj.thinking_delta) {
      thinkingDelta = String(obj.thinking_delta)
    } else if ('reasoning_delta' in obj && obj.reasoning_delta) {
      thinkingDelta = String(obj.reasoning_delta)
    }
    if ('thinking' in obj && obj.thinking) {
      thinking = String(obj.thinking)
    } else if ('reasoning' in obj && obj.reasoning) {
      thinking = String(obj.reasoning)
    }
    if ('sources' in obj && Array.isArray(obj.sources)) sources = obj.sources as string[]
    if ('references' in obj && Array.isArray(obj.references)) {
      references = toStoredRagSources(obj.references)
    }
    if ('code_references' in obj && Array.isArray(obj.code_references)) {
      codeReferences = toStoredRagCodeReferences(obj.code_references)
    }
    if ('error' in obj && obj.error && typeof obj.error === 'object') {
      const error = obj.error as Record<string, unknown>
      errorMessage = String(error.message || error.code || '')
    }
  }

  let answer = ''
  if (d && typeof d === 'object') {
    const obj = d as unknown as Record<string, unknown>
    const candidate = 'answer' in obj ? obj.answer : 'text' in obj ? obj.text : ''
    answer = candidate === undefined || candidate === null ? '' : String(candidate)
  } else {
    answer = String(d || '')
  }

  return {
    node,
    delta,
    thinking,
    thinkingDelta,
    sources,
    references,
    codeReferences,
    errorMessage,
    answer,
  }
}

const streamRagAnswer = async (
  question: string,
  history: RagChatMessage[],
  capturedConversationId: string,
  capturedAssistantMessageId: string,
  capturedStorageKey: string | null,
  capturedStreamRunId: string
) => {
  if (!props.owner || !props.repo) {
    updateCapturedConversation(capturedConversationId, (conversation) =>
      markAssistantErrored(
        conversation,
        capturedAssistantMessageId,
        'Owner/Repo required. Please set them and try again.'
      )
    )
    clearActiveStreamState()
    persistNow(capturedStorageKey)
    return
  }

  if (activeAbortController) activeAbortController.abort()
  const abortController = new AbortController()
  activeAbortController = abortController
  activeStreamRunId.value = capturedStreamRunId
  activeAssistantMessageId.value = capturedAssistantMessageId
  activeStreamingConversationId.value = capturedConversationId
  currentNode.value = null
  emit('streaming', true)
  let streamHadError = false

  try {
    const sessionId = findConversation(capturedConversationId)?.sessionId
    await askRagStream(
      {
        owner: props.owner,
        repo: props.repo,
        platform: props.platform || 'github',
        mode: props.mode || 'fast',
        doc_mode: props.docMode,
        session_id: sessionId,
        history,
        question,
      },
      async (event) => {
        if (
          !streamCanApply(
            capturedStorageKey,
            capturedConversationId,
            capturedStreamRunId,
            capturedAssistantMessageId
          )
        ) {
          return
        }

        try {
          const {
            node,
            delta,
            thinking,
            thinkingDelta,
            sources,
            references,
            codeReferences,
            errorMessage,
            answer,
          } = extractStreamPayload(event)

          if (node) currentNode.value = String(node)

          if (errorMessage) {
            streamHadError = true
            updateCapturedConversation(capturedConversationId, (conversation) =>
              markAssistantErrored(conversation, capturedAssistantMessageId, errorMessage)
            )
            persistNow(capturedStorageKey)
            void scrollToBottom()
            return
          }

          if (delta || thinkingDelta) {
            updateCapturedConversation(capturedConversationId, (conversation) =>
              updateAssistantMessage(conversation, {
                assistantMessageId: capturedAssistantMessageId,
                text: delta || undefined,
                appendText: Boolean(delta),
                thinking: thinkingDelta || undefined,
                appendThinking: Boolean(thinkingDelta),
                sources: sources || undefined,
                references: references || undefined,
                codeReferences: codeReferences || undefined,
                touchUpdatedAt: false,
              })
            )
            persistScheduler.schedulePersist(
              capturedStorageKey,
              snapshotWithTouchedConversation(capturedConversationId)
            )
            void scrollToBottom()
            return
          }

          if (answer.trim() || (thinking && thinking.trim())) {
            updateCapturedConversation(capturedConversationId, (conversation) =>
              updateAssistantMessage(conversation, {
                assistantMessageId: capturedAssistantMessageId,
                text: answer.trim() ? answer : undefined,
                thinking: thinking && thinking.trim() ? thinking : undefined,
                sources: sources || undefined,
                references: references || undefined,
                codeReferences: codeReferences || undefined,
                touchUpdatedAt: false,
              })
            )
            persistScheduler.schedulePersist(
              capturedStorageKey,
              snapshotWithTouchedConversation(capturedConversationId)
            )
            void scrollToBottom()
          } else if (
            (sources && sources.length > 0) ||
            (references && references.length > 0) ||
            (codeReferences && codeReferences.length > 0)
          ) {
            updateCapturedConversation(capturedConversationId, (conversation) =>
              updateAssistantMessage(conversation, {
                assistantMessageId: capturedAssistantMessageId,
                sources: sources || undefined,
                references: references || undefined,
                codeReferences: codeReferences || undefined,
                touchUpdatedAt: false,
              })
            )
            persistScheduler.schedulePersist(
              capturedStorageKey,
              snapshotWithTouchedConversation(capturedConversationId)
            )
          }
        } catch (error) {
          streamHadError = true
          updateCapturedConversation(capturedConversationId, (conversation) =>
            markAssistantErrored(
              conversation,
              capturedAssistantMessageId,
              error instanceof Error ? error.message : String(error)
            )
          )
          persistNow(capturedStorageKey)
          void scrollToBottom()
        }
      },
      { signal: abortController.signal }
    )

    if (
      !streamHadError &&
      streamCanApply(
        capturedStorageKey,
        capturedConversationId,
        capturedStreamRunId,
        capturedAssistantMessageId
      )
    ) {
      updateCapturedConversation(capturedConversationId, (conversation) =>
        markAssistantComplete(conversation, capturedAssistantMessageId)
      )
      persistNow(capturedStorageKey)
    }
  } catch (error) {
    const errName =
      error && typeof error === 'object' && 'name' in error
        ? (error as { name?: string }).name
        : undefined

    if (
      !streamCanApply(
        capturedStorageKey,
        capturedConversationId,
        capturedStreamRunId,
        capturedAssistantMessageId
      )
    ) {
      return
    }

    if (errName === 'AbortError') {
      updateCapturedConversation(capturedConversationId, (conversation) =>
        markAssistantAborted(conversation, capturedAssistantMessageId)
      )
    } else {
      updateCapturedConversation(capturedConversationId, (conversation) =>
        markAssistantErrored(
          conversation,
          capturedAssistantMessageId,
          `Request error: ${(error as Error).message}`
        )
      )
    }
    persistNow(capturedStorageKey)
  } finally {
    if (activeStreamRunId.value === capturedStreamRunId) {
      clearActiveStreamState()
    }
  }
}

const startStreamForConversation = (
  question: string,
  conversationBeforeSend: ChatConversation,
  assistantMessageId: string,
  excludeLastUserMessageFromHistory = false
) => {
  const history = buildRequestHistory(conversationBeforeSend, {
    excludeLastUserMessage: excludeLastUserMessageFromHistory,
  })
  const capturedConversationId = conversationBeforeSend.id
  const capturedStorageKey = storageKey.value
  const capturedStreamRunId = createChatId('run')

  void scrollToBottom()
  void streamRagAnswer(
    question,
    history,
    capturedConversationId,
    assistantMessageId,
    capturedStorageKey,
    capturedStreamRunId
  )
}

const receiveMessage = (text: string): boolean => {
  const question = text.trim()
  if (!question || isStreaming.value) return false
  if (!props.owner || !props.repo) return false

  const conversationBeforeSend = cloneConversation(activeConversation.value)
  const assistantMessageId = createChatId('msg')
  replaceConversation(
    startUserTurn(conversationBeforeSend, question, {
      assistantMessageId,
      welcomeText: WELCOME_TEXT,
    })
  )
  persistNow(storageKey.value)
  startStreamForConversation(question, conversationBeforeSend, assistantMessageId)
  return true
}

const abortStream = () => {
  abortActiveStream(true)
}

const retryStream = () => {
  if (isStreaming.value) return

  const conversationBeforeRetry = cloneConversation(activeConversation.value)
  const question = conversationBeforeRetry.lastUserMessage?.trim()
  if (!question || !props.owner || !props.repo) return

  const assistantMessageId = createChatId('msg')
  replaceConversation(
    startRetryTurn(conversationBeforeRetry, {
      assistantMessageId,
      welcomeText: WELCOME_TEXT,
    })
  )
  persistNow(storageKey.value)
  startStreamForConversation(question, conversationBeforeRetry, assistantMessageId, true)
}

const displayReferences = (message: ChatMessage): DisplayReference[] => {
  const wikiReferences =
    message.references && message.references.length > 0
      ? toRagSources(message.references)
      : (message.sources || []).map(
          (src, index): WikiDisplayReference => ({
            id: `S${index + 1}`,
            title: formatSourcePath(src),
            path: src,
            url: '',
            doc_mode: props.docMode,
            referenceType: 'wiki',
          })
        )

  return [...wikiReferences, ...toRagCodeReferences(message.codeReferences)]
}

const isCodeDisplayReference = (reference: DisplayReference): reference is CodeDisplayReference =>
  reference.referenceType === 'code'

const formatSourcePath = (src: DisplayReference | string): string => {
  if (typeof src !== 'string' && isCodeDisplayReference(src)) {
    const lineRange =
      src.start_line === src.end_line ? `${src.start_line}` : `${src.start_line}-${src.end_line}`
    const symbol = src.symbol ? ` ${src.symbol}` : ''
    return `${src.path}:${lineRange}${symbol}`
  }

  const path = typeof src === 'string' ? src : src.title || src.path || src.url
  if (!path) return 'Unknown source'
  const parts = path.split(/[/\\]/)
  const filename = parts[parts.length - 1] || path
  return filename.replace(/\.md$/i, '')
}

const sourceKey = (src: DisplayReference, index: number) =>
  src.id || src.path || ('url' in src ? src.url : '') || String(index)

const referenceElementId = (messageId: string, referenceId: string) =>
  `reference-${messageId}-${normalizeReferenceId(referenceId).toLowerCase()}`

const findDisplayReference = (
  message: ChatMessage,
  referenceId: string
): DisplayReference | null => {
  const target = normalizeReferenceId(referenceId)
  return (
    displayReferences(message).find(
      (reference) => normalizeReferenceId(reference.id || '') === target
    ) ?? null
  )
}

const handleAssistantTextClick = (event: MouseEvent, message: ChatMessage) => {
  const target = event.target instanceof Element ? event.target.closest('.citation-link') : null
  if (!(target instanceof HTMLElement)) return

  event.preventDefault()
  const referenceId = target.dataset.referenceId
  if (!referenceId) return

  const reference = findDisplayReference(message, referenceId)
  if (!reference) return
  handleDisplayReferenceClick(reference)
}

const handleDisplayReferenceClick = (reference: DisplayReference) => {
  if (isCodeDisplayReference(reference)) {
    const url = buildCodeReferenceUrl(reference, {
      owner: props.owner,
      repo: props.repo,
      platform: props.platform,
    })
    if (url) window.open(url, '_blank', 'noopener')
    return
  }
  handleReferenceClick(reference)
}

const handleReferenceClick = (reference: RagSource) => {
  emit('open-reference', reference)
}

defineExpose({ receiveMessage, abortStream })
</script>

<style scoped>
.large-chat {
  position: relative;
  width: 100%;
  max-width: none;
  margin: 0;
  height: 100%;
  display: flex;
  align-items: stretch;
  z-index: 1100;
  padding-bottom: 96px;
  min-width: 0;
}

.conversation-sidebar {
  width: 240px;
  flex: 0 0 240px;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 14px 12px 18px;
  border-right: 1px solid var(--border-color);
  background: color-mix(in srgb, var(--card-bg) 88%, transparent);
  transition:
    width 0.2s ease,
    flex-basis 0.2s ease,
    opacity 0.16s ease;
}

.history-collapsed .conversation-sidebar {
  width: 0;
  flex-basis: 0;
  opacity: 0;
  overflow: hidden;
  padding-left: 0;
  padding-right: 0;
  border-right: 0;
  pointer-events: none;
}

.conversation-sidebar-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-height: 32px;
}

.conversation-sidebar-title,
.conversation-current {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.conversation-sidebar-title {
  color: var(--text-color);
  font-size: 13px;
  font-weight: 600;
}

.conversation-sidebar-title i,
.conversation-current i {
  flex: 0 0 auto;
  font-size: 13px;
  color: var(--subtitle-color);
}

.conversation-icon-btn,
.conversation-rail-btn {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  border: 1px solid var(--border-color);
  background: var(--card-bg);
  color: var(--secondary-text);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 auto;
  transition:
    background 0.15s ease,
    color 0.15s ease,
    border-color 0.15s ease;
}

.conversation-rail {
  width: 44px;
  flex: 0 0 44px;
  display: none;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  padding: 14px 6px;
  border-right: 1px solid var(--border-color);
  background: color-mix(in srgb, var(--card-bg) 88%, transparent);
}

.history-collapsed .conversation-rail {
  display: flex;
}

.conversation-tabs {
  display: flex;
  flex-direction: column;
  gap: 6px;
  flex: 1 1 auto;
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  scrollbar-width: none;
}

.conversation-tabs::-webkit-scrollbar {
  display: none;
}

.conversation-tab-row {
  display: flex;
  align-items: center;
  gap: 4px;
  width: 100%;
  min-width: 0;
  min-height: 34px;
  border: 1px solid var(--border-color);
  border-radius: 8px;
  background: var(--card-bg);
  color: var(--secondary-text);
  transition:
    background 0.15s ease,
    color 0.15s ease,
    border-color 0.15s ease;
}

.conversation-tab-row.active {
  background: var(--hover-bg);
  color: var(--text-color);
  border-color: var(--subtitle-color);
}

.conversation-tab {
  flex: 1 1 auto;
  min-width: 0;
  min-height: 32px;
  padding: 0 0 0 10px;
  border: 0;
  background: transparent;
  color: inherit;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  text-align: left;
}

.conversation-tab span,
.conversation-current span,
.conversation-new span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  min-width: 0;
}

.conversation-tab i {
  font-size: 12px;
  flex: 0 0 auto;
}

.conversation-delete-btn {
  width: 30px;
  height: 30px;
  margin-right: 2px;
  border: 0;
  border-radius: 7px;
  background: transparent;
  color: var(--secondary-text);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 auto;
  opacity: 0.7;
  transition:
    background 0.15s ease,
    color 0.15s ease,
    opacity 0.15s ease;
}

.conversation-delete-btn:hover,
.conversation-delete-btn:focus-visible {
  background: color-mix(in srgb, var(--danger-color, #dc2626) 12%, transparent);
  color: var(--danger-color, #dc2626);
  opacity: 1;
}

.chat-main {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  min-width: 0;
  min-height: 0;
}

.conversation-toolbar {
  display: flex;
  align-items: center;
  min-height: 48px;
  padding: 10px 24px 6px;
  flex: 0 0 auto;
}

.conversation-current {
  color: var(--secondary-text);
  font-size: 13px;
  max-width: 100%;
}

.conversation-new {
  width: 100%;
  min-height: 34px;
  border-radius: 8px;
  border: 1px solid var(--border-color);
  background: var(--card-bg);
  color: var(--secondary-text);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: flex-start;
  gap: 8px;
  padding: 0 10px;
  transition:
    background 0.15s ease,
    color 0.15s ease;
}

.conversation-new:hover,
.conversation-tab-row:hover,
.conversation-icon-btn:hover,
.conversation-rail-btn:hover {
  background: var(--hover-bg);
  color: var(--text-color);
}

.chat-container {
  display: flex;
  flex-direction: column;
  gap: 12px;
  flex: 1 1 auto;
  min-height: 0;
}

.messages {
  flex: 1 1 auto;
  overflow: auto;
  padding: 20px 24px;
  background: transparent;
  min-height: 0;
  scrollbar-width: none;
  -ms-overflow-style: none;
}

.messages::-webkit-scrollbar {
  display: none;
  width: 0;
  height: 0;
}

.message-row {
  display: flex;
  margin: 8px 0;
}

.message-row.assistant {
  justify-content: flex-start;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
}

.message-row.user {
  justify-content: flex-end;
}

.bubble {
  max-width: 85%;
  padding: 12px 16px;
  border-radius: 14px;
  box-shadow: 0 6px 14px rgba(0, 0, 0, 0.06);
}

.message-row.assistant .bubble {
  background: var(--card-bg);
  color: var(--text-color);
  border-top-left-radius: 6px;
  border-top-right-radius: 14px;
  border-bottom-right-radius: 14px;
  border-bottom-left-radius: 14px;
}

.message-row.user .bubble {
  background: var(--subcard-bg);
  color: var(--text-color);
  border-top-right-radius: 6px;
}

.bubble-text {
  white-space: normal;
  overflow-wrap: break-word;
  word-break: break-word;
  line-height: 1.3;
  font-family: 'Myriad', 'Noto Serif SC', serif !important;
}

.bubble-text :deep(*):not(code):not(pre):not(.mermaid) {
  font-family: 'Myriad', 'Noto Serif SC', serif !important;
}

.bubble-text :deep(*) {
  max-width: 100%;
}

.bubble-text :deep(h1),
.bubble-text :deep(h2),
.bubble-text :deep(h3),
.bubble-text :deep(h4),
.bubble-text :deep(h5),
.bubble-text :deep(h6) {
  margin-top: 1.1em;
  margin-bottom: 0.45em;
  color: var(--title-color);
  font-weight: 600;
  border-bottom: 1px solid var(--border-color);
  padding-bottom: 4px;
  text-align: left;
  letter-spacing: 0.4px;
}

.bubble-text :deep(p) {
  margin-top: 0.15em;
  margin-bottom: 0.35em;
}

.bubble-text :deep(ul),
.bubble-text :deep(ol) {
  margin-top: 0.25em;
  margin-bottom: 0.5em;
  padding-left: 1.5em;
}

.bubble-text :deep(li) {
  margin-top: 0.05em;
  margin-bottom: 0.05em;
}

.bubble-text :deep(pre) {
  background: var(--hover-bg);
  padding: 16px;
  border-radius: 6px;
  overflow: auto;
  margin-bottom: 1em;
  border: 1px solid var(--border-color);
}

.bubble-text :deep(code) {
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

.bubble-text :deep(pre code) {
  background: transparent;
  padding: 0;
  font-size: 100%;
  white-space: pre;
}

.bubble-text :deep(blockquote) {
  padding: 0 1em;
  color: var(--secondary-text);
  border-left: 0.25em solid var(--border-color);
  margin-bottom: 1em;
}

.bubble-text :deep(table) {
  border-spacing: 0;
  border-collapse: collapse;
  margin-bottom: 1em;
  width: 100%;
}

.bubble-text :deep(th),
.bubble-text :deep(td) {
  padding: 6px 13px;
  border: 1px solid var(--border-color);
}

.bubble-text :deep(tr:nth-child(2n)) {
  background-color: var(--bg-color);
}

.bubble-text :deep(img) {
  max-width: 100%;
  box-sizing: content-box;
  background-color: var(--bg-color);
}

.bubble-text :deep(a) {
  color: var(--link-color, #0969da);
  text-decoration: none;
}

.bubble-text :deep(a:hover) {
  text-decoration: underline;
}

.bubble-text :deep(.citation-cluster) {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-left: 4px;
  vertical-align: baseline;
}

.bubble-text :deep(.citation-link) {
  display: inline-flex;
  align-items: center;
  min-height: 18px;
  padding: 0 5px;
  border: 1px solid var(--border-color);
  border-radius: 6px;
  background: var(--hover-bg);
  color: var(--link-color, #0969da);
  font-family:
    ui-monospace,
    SFMono-Regular,
    SF Mono,
    Menlo,
    Consolas,
    Liberation Mono,
    monospace !important;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.2;
  text-decoration: none;
  cursor: pointer;
}

.bubble-text :deep(.citation-link:hover) {
  background: var(--subcard-bg);
  text-decoration: none;
}

.progress-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 6px 0;
}

.spinner {
  width: 18px;
  height: 18px;
  border-radius: 50%;
  border: 3px solid var(--subtitle-color);
  border-right-color: transparent;
  box-sizing: border-box;
  animation: spin 0.95s linear infinite;
}

.node-text {
  color: var(--subtitle-color);
  font-size: 13px;
  opacity: 0.95;
}

.retry-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 8px 0 0 0;
  padding-left: 16px;
}

.retry-btn {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  border: 2px solid var(--border-color);
  background: transparent;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all 0.2s ease;
  color: var(--secondary-text);
}

.retry-btn:hover {
  background: var(--hover-bg);
  color: var(--text-color);
}

.retry-btn i {
  font-size: 12px;
}

.retry-text {
  font-size: 12px;
  color: var(--secondary-text);
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

.thinking-section {
  margin: 0;
  padding: 10px 14px;
  background: var(--hover-bg, rgba(0, 0, 0, 0.03));
  border-radius: 8px;
  border: 1px solid var(--border-color, #e0e0e0);
  max-width: 85%;
  color: var(--secondary-text, #666);
}

.thinking-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
  color: var(--subtitle-color, #666);
  cursor: pointer;
  list-style: none;
}

.thinking-title::-webkit-details-marker {
  display: none;
}

.thinking-title::after {
  content: '+';
  margin-left: auto;
  font-size: 14px;
  line-height: 1;
}

.thinking-section[open] .thinking-title::after {
  content: '-';
}

.thinking-title i {
  font-size: 12px;
  opacity: 0.8;
}

.thinking-text {
  margin-top: 8px;
  white-space: pre-wrap;
  overflow-wrap: break-word;
  word-break: break-word;
  font-size: 13px;
  line-height: 1.45;
}

.sources-section {
  margin-top: 12px;
  padding: 12px 16px;
  background: var(--hover-bg, rgba(0, 0, 0, 0.03));
  border-radius: 10px;
  border: 1px solid var(--border-color, #e0e0e0);
  max-width: 85%;
}

.sources-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
  color: var(--subtitle-color, #666);
  cursor: pointer;
  list-style: none;
}

.sources-title::-webkit-details-marker {
  display: none;
}

.sources-title::after {
  content: '+';
  margin-left: auto;
  font-size: 14px;
  line-height: 1;
}

.sources-section[open] .sources-title {
  margin-bottom: 8px;
}

.sources-section[open] .sources-title::after {
  content: '-';
}

.sources-title i {
  font-size: 12px;
  opacity: 0.8;
}

.sources-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.source-item {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--secondary-text, #888);
  padding: 4px 8px;
  background: var(--card-bg, #fff);
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.15s ease;
}

.source-item:hover {
  background: var(--subcard-bg, #f5f5f5);
}

.source-item i {
  font-size: 11px;
  opacity: 0.7;
  flex-shrink: 0;
}

.source-id {
  flex: 0 0 auto;
  font-size: 11px;
  font-weight: 600;
  color: var(--subtitle-color, #666);
}

.source-path {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

@media (max-width: 720px) {
  .large-chat {
    width: 100vw;
    max-width: 100vw;
  }

  .conversation-sidebar {
    width: min(220px, 58vw);
    flex-basis: min(220px, 58vw);
    padding-left: 10px;
    padding-right: 10px;
  }

  .conversation-rail {
    width: 42px;
    flex-basis: 42px;
    padding-left: 5px;
    padding-right: 5px;
  }

  .conversation-toolbar {
    min-height: 44px;
    padding: 8px 14px 4px;
  }

  .conversation-tab-row {
    min-height: 36px;
  }

  .messages {
    padding: 16px 14px;
  }

  .bubble,
  .thinking-section,
  .sources-section {
    max-width: 92%;
  }
}
</style>

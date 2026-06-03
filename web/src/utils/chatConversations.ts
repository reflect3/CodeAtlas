import type { RagChatMessage, RagCodeReference, RagDocMode } from './request'

export type ChatMessageStatus = 'complete' | 'streaming' | 'aborted' | 'error'

export type StoredRagSource = {
  id?: string
  title?: string
  path?: string
  url?: string
  doc_mode?: RagDocMode
}

export type StoredRagCodeReference = Partial<RagCodeReference>

export type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  text: string
  thinking?: string
  status: ChatMessageStatus
  isWelcome?: boolean
  sources?: string[]
  references?: StoredRagSource[]
  codeReferences?: StoredRagCodeReference[]
}

export type ChatConversation = {
  id: string
  sessionId: string
  title: string
  messages: ChatMessage[]
  createdAt: number
  updatedAt: number
  lastUserMessage?: string
  canRetry?: boolean
}

export type ChatState = {
  activeConversationId: string
  conversations: ChatConversation[]
}

export type ChatStorageV2 = ChatState & {
  version: 2
}

export type ChatIdFactory = (prefix: string) => string

export type ChatStorageAdapter = {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
}

export type StreamEventCurrent = {
  currentStorageKey: string | null
  activeConversationId: string | null
  activeStreamRunId: string | null
  assistantMessage: Pick<ChatMessage, 'id'> | null | undefined
}

export type StreamEventCaptured = {
  capturedStorageKey: string | null
  capturedConversationId: string
  capturedStreamRunId: string
  capturedAssistantMessageId: string
}

type RepairOptions = {
  now?: number
  idFactory?: ChatIdFactory
  welcomeText?: string
}

type PersistSchedulerOptions = RepairOptions & {
  delayMs?: number
  onError?: (error: unknown) => void
}

type StartUserTurnOptions = RepairOptions & {
  userMessageId?: string
  assistantMessageId?: string
}

type StartRetryTurnOptions = RepairOptions & {
  assistantMessageId?: string
}

type UpdateAssistantOptions = RepairOptions & {
  assistantMessageId: string
  text?: string
  thinking?: string
  status?: ChatMessageStatus
  sources?: string[]
  references?: StoredRagSource[]
  codeReferences?: StoredRagCodeReference[]
  appendText?: boolean
  appendThinking?: boolean
  touchUpdatedAt?: boolean
}

type BuildHistoryOptions = {
  excludeLastUserMessage?: boolean
}

const VALID_STATUSES: ChatMessageStatus[] = ['complete', 'streaming', 'aborted', 'error']
const VALID_DOC_MODES: RagDocMode[] = ['sub', 'moe']

export const CHAT_STORAGE_VERSION = 2
export const DEFAULT_CHAT_TITLE = '新对话'
export const DEFAULT_WELCOME_TEXT = 'Hello, is there anything I can help with? '
export const MAX_CONVERSATIONS = 30
export const HISTORY_MESSAGE_LIMIT = 20
export const HISTORY_TEXT_LIMIT = 4000
export const TITLE_VISIBLE_LIMIT = 28

const isRecord = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)

const isRole = (value: unknown): value is ChatMessage['role'] =>
  value === 'user' || value === 'assistant'

const isStatus = (value: unknown): value is ChatMessageStatus =>
  typeof value === 'string' && VALID_STATUSES.includes(value as ChatMessageStatus)

const isDocMode = (value: unknown): value is RagDocMode =>
  typeof value === 'string' && VALID_DOC_MODES.includes(value as RagDocMode)

const getNow = (options: RepairOptions = {}) =>
  typeof options.now === 'number' && Number.isFinite(options.now) ? options.now : Date.now()

export const createChatId: ChatIdFactory = (prefix: string) => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}-${crypto.randomUUID()}`
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`
}

const getIdFactory = (options: RepairOptions = {}) => options.idFactory ?? createChatId

const nextUniqueId = (
  candidate: unknown,
  seen: Set<string>,
  prefix: string,
  idFactory: ChatIdFactory
) => {
  let id = typeof candidate === 'string' && candidate.trim() ? candidate : idFactory(prefix)
  while (seen.has(id)) {
    id = idFactory(prefix)
  }
  seen.add(id)
  return id
}

const safeTimestamp = (value: unknown, fallback: number) =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback

const cloneMessage = (message: ChatMessage): ChatMessage => ({
  ...message,
  thinking: message.thinking,
  sources: message.sources ? [...message.sources] : undefined,
  references: message.references ? message.references.map((source) => ({ ...source })) : undefined,
  codeReferences: message.codeReferences
    ? message.codeReferences.map((reference) => ({ ...reference }))
    : undefined,
})

export const cloneConversation = (conversation: ChatConversation): ChatConversation => ({
  ...conversation,
  messages: conversation.messages.map(cloneMessage),
})

export const cloneChatState = (state: ChatState): ChatState => ({
  activeConversationId: state.activeConversationId,
  conversations: state.conversations.map(cloneConversation),
})

export const encodeStoragePart = (value: string) => encodeURIComponent(value)

export const buildStorageKey = (
  platform: string | undefined,
  docMode: RagDocMode | undefined,
  owner: string | undefined,
  repo: string | undefined
) => {
  const normalizedOwner = owner?.trim()
  const normalizedRepo = repo?.trim()
  if (!normalizedOwner || !normalizedRepo) return null

  return [
    'largechat',
    encodeStoragePart(platform || 'github'),
    encodeStoragePart(docMode || 'sub'),
    encodeStoragePart(normalizedOwner),
    encodeStoragePart(normalizedRepo),
  ].join(':')
}

export const createWelcomeMessage = (options: RepairOptions = {}): ChatMessage => ({
  id: getIdFactory(options)('msg'),
  role: 'assistant',
  text: options.welcomeText ?? DEFAULT_WELCOME_TEXT,
  status: 'complete',
  isWelcome: true,
  sources: [],
  references: [],
  codeReferences: [],
})

export const createConversation = (options: RepairOptions = {}): ChatConversation => {
  const now = getNow(options)
  const idFactory = getIdFactory(options)
  return {
    id: idFactory('conv'),
    sessionId: idFactory('rag'),
    title: DEFAULT_CHAT_TITLE,
    messages: [createWelcomeMessage(options)],
    createdAt: now,
    updatedAt: now,
  }
}

export const createDefaultChatState = (options: RepairOptions = {}): ChatState => {
  const conversation = createConversation(options)
  return {
    activeConversationId: conversation.id,
    conversations: [conversation],
  }
}

export const toStoredRagSource = (source: unknown): StoredRagSource | null => {
  if (!isRecord(source)) return null

  const stored: StoredRagSource = {}
  if (typeof source.id === 'string') stored.id = source.id
  if (typeof source.title === 'string') stored.title = source.title
  if (typeof source.path === 'string') stored.path = source.path
  if (typeof source.url === 'string') stored.url = source.url
  if (isDocMode(source.doc_mode)) stored.doc_mode = source.doc_mode

  return Object.keys(stored).length > 0 ? stored : null
}

export const toStoredRagSources = (sources: unknown): StoredRagSource[] => {
  if (!Array.isArray(sources)) return []
  return sources
    .map((source) => toStoredRagSource(source))
    .filter((source): source is StoredRagSource => Boolean(source))
}

export const toStoredRagCodeReference = (reference: unknown): StoredRagCodeReference | null => {
  if (!isRecord(reference)) return null

  const stored: StoredRagCodeReference = {}
  if (typeof reference.id === 'string') stored.id = reference.id
  if (typeof reference.path === 'string') stored.path = reference.path
  if (typeof reference.start_line === 'number' && Number.isFinite(reference.start_line)) {
    stored.start_line = reference.start_line
  }
  if (typeof reference.end_line === 'number' && Number.isFinite(reference.end_line)) {
    stored.end_line = reference.end_line
  }
  if (typeof reference.symbol === 'string') stored.symbol = reference.symbol
  if (typeof reference.kind === 'string') stored.kind = reference.kind
  if (typeof reference.branch === 'string') stored.branch = reference.branch
  if (typeof reference.source_branch === 'string') stored.source_branch = reference.source_branch
  if (typeof reference.commit === 'string') stored.commit = reference.commit

  return Object.keys(stored).length > 0 ? stored : null
}

export const toStoredRagCodeReferences = (references: unknown): StoredRagCodeReference[] => {
  if (!Array.isArray(references)) return []
  return references
    .map((reference) => toStoredRagCodeReference(reference))
    .filter((reference): reference is StoredRagCodeReference => Boolean(reference))
}

const toStringSources = (sources: unknown): string[] | undefined => {
  if (!Array.isArray(sources)) return undefined
  const normalized = sources.filter((source): source is string => typeof source === 'string')
  return normalized.length > 0 ? normalized : undefined
}

const messageText = (raw: Record<string, unknown>) => {
  if (typeof raw.text === 'string') return raw.text
  if (typeof raw.content === 'string') return raw.content
  return ''
}

const repairMessageList = (
  rawMessages: unknown[],
  options: RepairOptions,
  messageSeenIds = new Set<string>()
): ChatMessage[] => {
  const idFactory = getIdFactory(options)
  const welcomeText = options.welcomeText ?? DEFAULT_WELCOME_TEXT

  return rawMessages
    .map((rawMessage, index): ChatMessage | null => {
      if (!isRecord(rawMessage) || !isRole(rawMessage.role)) return null

      const text = messageText(rawMessage)
      const thinking = typeof rawMessage.thinking === 'string' ? rawMessage.thinking : ''
      const explicitStatus = isStatus(rawMessage.status) ? rawMessage.status : null
      const isWelcome =
        rawMessage.isWelcome === true ||
        (index === 0 && rawMessage.role === 'assistant' && text === welcomeText)

      if (!explicitStatus && !isWelcome && !text.trim() && !thinking.trim()) return null

      const status: ChatMessageStatus =
        explicitStatus ?? (text.trim() || thinking.trim() || isWelcome ? 'complete' : 'streaming')

      return {
        id: nextUniqueId(rawMessage.id, messageSeenIds, 'msg', idFactory),
        role: rawMessage.role,
        text,
        thinking: thinking.trim() ? thinking : undefined,
        status,
        isWelcome: isWelcome || undefined,
        sources: toStringSources(rawMessage.sources),
        references: toStoredRagSources(rawMessage.references),
        codeReferences: toStoredRagCodeReferences(
          rawMessage.codeReferences ?? rawMessage.code_references
        ),
      }
    })
    .filter((message): message is ChatMessage => Boolean(message))
}

const inferLastUserMessage = (messages: ChatMessage[]) => {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]
    if (message.role === 'user' && message.text.trim()) return message.text
  }
  return undefined
}

export const generateConversationTitle = (message: string, maxVisible = TITLE_VISIBLE_LIMIT) => {
  const normalized = message.replace(/\s+/g, ' ').trim()
  if (!normalized) return DEFAULT_CHAT_TITLE

  const segmenter =
    typeof Intl !== 'undefined' && 'Segmenter' in Intl
      ? new Intl.Segmenter(undefined, { granularity: 'grapheme' })
      : null
  const visible = segmenter
    ? Array.from(segmenter.segment(normalized), (part) => part.segment)
    : Array.from(normalized)
  if (visible.length <= maxVisible) return normalized
  return `${visible.slice(0, maxVisible).join('').trimEnd()}...`
}

export const maybeGenerateConversationTitle = (conversation: ChatConversation, message: string) => {
  if (conversation.title !== DEFAULT_CHAT_TITLE) return conversation.title
  return generateConversationTitle(message)
}

export const startUserTurn = (
  conversation: ChatConversation,
  question: string,
  options: StartUserTurnOptions = {}
): ChatConversation => {
  const now = getNow(options)
  const idFactory = getIdFactory(options)
  const userMessage: ChatMessage = {
    id: options.userMessageId ?? idFactory('msg'),
    role: 'user',
    text: question,
    status: 'complete',
  }
  const assistantMessage: ChatMessage = {
    id: options.assistantMessageId ?? idFactory('msg'),
    role: 'assistant',
    text: '',
    status: 'streaming',
    sources: [],
    references: [],
    codeReferences: [],
  }

  return {
    ...cloneConversation(conversation),
    title: maybeGenerateConversationTitle(conversation, question),
    messages: [...conversation.messages.map(cloneMessage), userMessage, assistantMessage],
    updatedAt: now,
    lastUserMessage: question,
    canRetry: undefined,
  }
}

export const startRetryTurn = (
  conversation: ChatConversation,
  options: StartRetryTurnOptions = {}
): ChatConversation => {
  const now = getNow(options)
  const idFactory = getIdFactory(options)
  const assistantMessage: ChatMessage = {
    id: options.assistantMessageId ?? idFactory('msg'),
    role: 'assistant',
    text: '',
    status: 'streaming',
    sources: [],
    references: [],
    codeReferences: [],
  }

  return {
    ...cloneConversation(conversation),
    messages: [...conversation.messages.map(cloneMessage), assistantMessage],
    updatedAt: now,
    canRetry: undefined,
  }
}

export const updateAssistantMessage = (
  conversation: ChatConversation,
  options: UpdateAssistantOptions
): ChatConversation => {
  const now = getNow(options)
  let changed = false
  const messages = conversation.messages.map((message) => {
    if (message.id !== options.assistantMessageId || message.role !== 'assistant') {
      return cloneMessage(message)
    }

    changed = true
    return {
      ...cloneMessage(message),
      text:
        options.text === undefined
          ? message.text
          : options.appendText
            ? `${message.text || ''}${options.text}`
            : options.text,
      thinking:
        options.thinking === undefined
          ? message.thinking
          : options.appendThinking
            ? `${message.thinking || ''}${options.thinking}`
            : options.thinking,
      status: options.status ?? message.status,
      sources: options.sources ? [...options.sources] : message.sources,
      references: options.references
        ? options.references.map((reference) => ({ ...reference }))
        : message.references,
      codeReferences: options.codeReferences
        ? options.codeReferences.map((reference) => ({ ...reference }))
        : message.codeReferences,
    }
  })

  if (!changed) return cloneConversation(conversation)

  return {
    ...cloneConversation(conversation),
    messages,
    updatedAt: options.touchUpdatedAt === false ? conversation.updatedAt : now,
  }
}

export const markAssistantAborted = (
  conversation: ChatConversation,
  assistantMessageId: string,
  options: RepairOptions = {}
): ChatConversation => ({
  ...updateAssistantMessage(conversation, {
    ...options,
    assistantMessageId,
    text: 'Request aborted.',
    status: 'aborted',
  }),
  canRetry: Boolean(conversation.lastUserMessage) || undefined,
})

export const markAssistantErrored = (
  conversation: ChatConversation,
  assistantMessageId: string,
  errorMessage: string,
  options: RepairOptions = {}
): ChatConversation => ({
  ...updateAssistantMessage(conversation, {
    ...options,
    assistantMessageId,
    text: errorMessage,
    status: 'error',
  }),
  canRetry: Boolean(conversation.lastUserMessage) || undefined,
})

export const markAssistantComplete = (
  conversation: ChatConversation,
  assistantMessageId: string,
  options: RepairOptions = {}
) =>
  updateAssistantMessage(conversation, {
    ...options,
    assistantMessageId,
    status: 'complete',
  })

export const touchConversation = (
  conversation: ChatConversation,
  options: RepairOptions = {}
): ChatConversation => ({
  ...cloneConversation(conversation),
  updatedAt: getNow(options),
})

const repairConversation = (
  rawConversation: unknown,
  options: RepairOptions,
  conversationSeenIds: Set<string>
): ChatConversation | null => {
  if (!isRecord(rawConversation)) return null

  const now = getNow(options)
  const idFactory = getIdFactory(options)
  const createdAt = safeTimestamp(rawConversation.createdAt, now)
  const updatedAt = safeTimestamp(rawConversation.updatedAt, createdAt)
  const rawMessages = Array.isArray(rawConversation.messages) ? rawConversation.messages : []
  const messages = repairMessageList(rawMessages, options)
  const finalMessages = messages.length > 0 ? messages : [createWelcomeMessage(options)]
  const title =
    typeof rawConversation.title === 'string' && rawConversation.title.trim()
      ? rawConversation.title
      : DEFAULT_CHAT_TITLE
  const lastUserMessage =
    typeof rawConversation.lastUserMessage === 'string' && rawConversation.lastUserMessage.trim()
      ? rawConversation.lastUserMessage
      : inferLastUserMessage(finalMessages)
  const canRetry = rawConversation.canRetry === true && Boolean(lastUserMessage)

  return {
    id: nextUniqueId(rawConversation.id, conversationSeenIds, 'conv', idFactory),
    sessionId:
      typeof rawConversation.sessionId === 'string' && rawConversation.sessionId.trim()
        ? rawConversation.sessionId
        : idFactory('rag'),
    title,
    messages: finalMessages,
    createdAt,
    updatedAt,
    lastUserMessage,
    canRetry: canRetry || undefined,
  }
}

const migrateLegacyConversation = (value: unknown, options: RepairOptions = {}): ChatState => {
  const now = getNow(options)
  const idFactory = getIdFactory(options)
  const rawMessages = Array.isArray(value)
    ? value
    : isRecord(value) && Array.isArray(value.messages)
      ? value.messages
      : []
  const sessionId =
    isRecord(value) && typeof value.sessionId === 'string' && value.sessionId.trim()
      ? value.sessionId
      : idFactory('rag')
  const messages = repairMessageList(rawMessages, options)
  const finalMessages = messages.length > 0 ? messages : [createWelcomeMessage(options)]
  const lastUserMessage = inferLastUserMessage(finalMessages)
  const conversation: ChatConversation = {
    id: idFactory('conv'),
    sessionId,
    title: lastUserMessage ? generateConversationTitle(lastUserMessage) : DEFAULT_CHAT_TITLE,
    messages: finalMessages,
    createdAt: now,
    updatedAt: now,
    lastUserMessage,
  }

  return {
    activeConversationId: conversation.id,
    conversations: [conversation],
  }
}

export const repairV2 = (value: unknown, options: RepairOptions = {}): ChatState => {
  if (!isRecord(value) || !Array.isArray(value.conversations)) {
    return createDefaultChatState(options)
  }

  const conversationSeenIds = new Set<string>()
  const conversations = value.conversations
    .map((conversation) => repairConversation(conversation, options, conversationSeenIds))
    .filter((conversation): conversation is ChatConversation => Boolean(conversation))

  if (conversations.length === 0) return createDefaultChatState(options)

  const requestedActiveId =
    typeof value.activeConversationId === 'string' ? value.activeConversationId : ''
  const activeConversationId = conversations.some(
    (conversation) => conversation.id === requestedActiveId
  )
    ? requestedActiveId
    : sortConversationsForDisplay(conversations)[0].id

  return {
    activeConversationId,
    conversations,
  }
}

export const migrateStoredChatState = (value: unknown, options: RepairOptions = {}): ChatState => {
  if (Array.isArray(value)) return migrateLegacyConversation(value, options)
  if (isRecord(value) && Array.isArray(value.messages))
    return migrateLegacyConversation(value, options)
  return repairV2(value, options)
}

export const pruneConversations = (
  state: ChatState,
  maxConversations = MAX_CONVERSATIONS
): ChatState => {
  if (state.conversations.length <= maxConversations) return cloneChatState(state)

  const sorted = sortConversationsForDisplay(state.conversations)
  const active = state.conversations.find(
    (conversation) => conversation.id === state.activeConversationId
  )
  const kept = sorted.slice(0, maxConversations)

  if (active && !kept.some((conversation) => conversation.id === active.id)) {
    kept[maxConversations - 1] = active
  }

  return {
    activeConversationId: state.activeConversationId,
    conversations: sortConversationsForDisplay(kept).map(cloneConversation),
  }
}

export const deleteConversation = (
  state: ChatState,
  conversationId: string,
  options: RepairOptions = {}
): ChatState => {
  const remaining = state.conversations
    .filter((conversation) => conversation.id !== conversationId)
    .map(cloneConversation)

  if (remaining.length === state.conversations.length) return cloneChatState(state)
  if (remaining.length === 0) return createDefaultChatState(options)

  const activeConversationId =
    state.activeConversationId === conversationId ||
    !remaining.some((conversation) => conversation.id === state.activeConversationId)
      ? sortConversationsForDisplay(remaining)[0].id
      : state.activeConversationId

  return {
    activeConversationId,
    conversations: remaining,
  }
}

export const prepareChatStateForPersist = (
  state: ChatState,
  options: RepairOptions = {}
): ChatState => {
  const repaired = repairV2(state, options)
  const pruned = pruneConversations(repaired)
  return repairV2(pruned, options)
}

export const toStorageValue = (state: ChatState, options: RepairOptions = {}): ChatStorageV2 => ({
  version: CHAT_STORAGE_VERSION,
  ...prepareChatStateForPersist(state, options),
})

export const serializeChatState = (state: ChatState, options: RepairOptions = {}) =>
  JSON.stringify(toStorageValue(state, options))

export const restoreChatState = (
  storageKey: string | null,
  storage: ChatStorageAdapter,
  options: RepairOptions = {}
): ChatState => {
  if (!storageKey) return createDefaultChatState(options)

  try {
    const raw = storage.getItem(storageKey)
    if (!raw) return createDefaultChatState(options)
    return migrateStoredChatState(JSON.parse(raw), options)
  } catch {
    return createDefaultChatState(options)
  }
}

export const persistChatState = (
  storageKey: string | null,
  storage: ChatStorageAdapter,
  state: ChatState,
  options: RepairOptions = {}
): ChatState => {
  const prepared = prepareChatStateForPersist(state, options)
  if (storageKey) {
    storage.setItem(storageKey, serializeChatState(prepared, options))
  }
  return prepared
}

export const getActiveConversation = (state: ChatState): ChatConversation =>
  state.conversations.find((conversation) => conversation.id === state.activeConversationId) ??
  state.conversations[0]

export const sortConversationsForDisplay = (conversations: ChatConversation[]) =>
  [...conversations].sort((a, b) => {
    if (b.updatedAt !== a.updatedAt) return b.updatedAt - a.updatedAt
    if (b.createdAt !== a.createdAt) return b.createdAt - a.createdAt
    return a.id.localeCompare(b.id)
  })

export const buildRequestHistory = (
  conversation: ChatConversation,
  options: BuildHistoryOptions = {}
): RagChatMessage[] => {
  let lastUserMessageId: string | null = null
  if (options.excludeLastUserMessage) {
    for (let i = conversation.messages.length - 1; i >= 0; i--) {
      const message = conversation.messages[i]
      if (message.role === 'user') {
        lastUserMessageId = message.id
        break
      }
    }
  }

  return conversation.messages
    .filter((message) => {
      if (lastUserMessageId && message.id === lastUserMessageId) return false
      if (message.isWelcome) return false
      if (message.status !== 'complete') return false
      if (!message.text.trim()) return false
      return message.role === 'user' || message.role === 'assistant'
    })
    .slice(-HISTORY_MESSAGE_LIMIT)
    .map((message) => ({
      role: message.role,
      content: message.text.slice(0, HISTORY_TEXT_LIMIT),
    }))
}

export const canApplyStreamEvent = (current: StreamEventCurrent, captured: StreamEventCaptured) =>
  current.currentStorageKey === captured.capturedStorageKey &&
  current.activeConversationId === captured.capturedConversationId &&
  current.activeStreamRunId === captured.capturedStreamRunId &&
  current.assistantMessage?.id === captured.capturedAssistantMessageId

export const createPersistScheduler = (
  storage: ChatStorageAdapter,
  options: PersistSchedulerOptions = {}
) => {
  let timer: ReturnType<typeof setTimeout> | null = null
  let pending: { key: string; value: string } | null = null
  const delayMs = options.delayMs ?? 250

  const writePending = () => {
    const item = pending
    pending = null
    timer = null
    if (!item) return

    try {
      storage.setItem(item.key, item.value)
    } catch (error) {
      options.onError?.(error)
    }
  }

  return {
    schedulePersist(capturedStorageKey: string | null, snapshot: ChatState) {
      if (!capturedStorageKey) return

      pending = {
        key: capturedStorageKey,
        value: serializeChatState(snapshot, options),
      }

      if (timer) clearTimeout(timer)
      timer = setTimeout(writePending, delayMs)
    },

    flush() {
      if (timer) clearTimeout(timer)
      if (pending) writePending()
    },

    cancel() {
      if (timer) clearTimeout(timer)
      timer = null
      pending = null
    },

    hasPending() {
      return Boolean(pending)
    },
  }
}

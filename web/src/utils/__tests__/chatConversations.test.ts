import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  buildRequestHistory,
  buildStorageKey,
  canApplyStreamEvent,
  createDefaultChatState,
  createPersistScheduler,
  DEFAULT_CHAT_TITLE,
  generateConversationTitle,
  migrateStoredChatState,
  persistChatState,
  repairV2,
  startUserTurn,
  touchConversation,
  updateAssistantMessage,
  type ChatConversation,
  type ChatIdFactory,
  type ChatState,
  type ChatStorageAdapter,
} from '../chatConversations'

const makeIdFactory = (): ChatIdFactory => {
  let index = 0
  return (prefix: string) => `${prefix}-${++index}`
}

const makeStorage = (): ChatStorageAdapter & { values: Map<string, string> } => {
  const values = new Map<string, string>()
  return {
    values,
    getItem(key) {
      return values.get(key) ?? null
    },
    setItem(key, value) {
      values.set(key, value)
    },
  }
}

const makeConversation = (
  id: string,
  messages: ChatConversation['messages'],
  overrides: Partial<ChatConversation> = {}
): ChatConversation => ({
  id,
  sessionId: `${id}-session`,
  title: DEFAULT_CHAT_TITLE,
  messages,
  createdAt: 1,
  updatedAt: 1,
  ...overrides,
})

afterEach(() => {
  vi.useRealTimers()
})

describe('chat conversation storage', () => {
  it('migrates legacy array storage with text/content compatibility and legacy status inference', () => {
    const state = migrateStoredChatState(
      [
        { role: 'assistant', text: 'Hello, is there anything I can help with? ' },
        { role: 'user', content: 'old content question' },
        { role: 'assistant', text: 'old answer', thinking: 'old reasoning' },
        { role: 'assistant', text: '' },
      ],
      { now: 100, idFactory: makeIdFactory() }
    )

    const conversation = state.conversations[0]
    expect(conversation.messages).toHaveLength(3)
    expect(conversation.messages[0]).toMatchObject({
      role: 'assistant',
      status: 'complete',
      isWelcome: true,
    })
    expect(conversation.messages[1]).toMatchObject({
      role: 'user',
      text: 'old content question',
      status: 'complete',
    })
    expect(conversation.messages[2]).toMatchObject({
      role: 'assistant',
      text: 'old answer',
      thinking: 'old reasoning',
      status: 'complete',
    })
  })

  it('migrates legacy object storage and preserves session id', () => {
    const state = migrateStoredChatState(
      {
        sessionId: 'legacy-session',
        messages: [{ role: 'user', text: 'hello' }],
      },
      { now: 100, idFactory: makeIdFactory() }
    )

    expect(state.conversations[0].sessionId).toBe('legacy-session')
    expect(state.conversations[0].lastUserMessage).toBe('hello')
  })

  it('repairs malformed v2 state, duplicate ids, invalid active id, invalid roles, and bad messages', () => {
    const state = repairV2(
      {
        activeConversationId: 'missing',
        conversations: [
          {
            id: 'dup',
            sessionId: '',
            title: '',
            messages: [{ id: 'm', role: 'system', text: 'bad' }],
            createdAt: 1,
            updatedAt: 1,
          },
          {
            id: 'dup',
            sessionId: 'session-2',
            title: 'Second',
            messages: 'not-an-array',
            createdAt: 2,
            updatedAt: 5,
          },
        ],
      },
      { now: 10, idFactory: makeIdFactory() }
    )

    expect(state.conversations).toHaveLength(2)
    expect(new Set(state.conversations.map((conversation) => conversation.id)).size).toBe(2)
    expect(state.activeConversationId).toBe(state.conversations[1].id)
    expect(state.conversations[0].messages[0]).toMatchObject({ isWelcome: true })
    expect(state.conversations[1].messages[0]).toMatchObject({ isWelcome: true })
  })

  it('does not persist when owner or repo is empty', () => {
    const storage = makeStorage()
    const state = createDefaultChatState({ now: 1, idFactory: makeIdFactory() })

    expect(buildStorageKey('github', 'sub', '', 'repo')).toBeNull()
    expect(buildStorageKey('github', 'sub', 'owner', '   ')).toBeNull()

    persistChatState(null, storage, state, { now: 1, idFactory: makeIdFactory() })
    expect(storage.values.size).toBe(0)
  })

  it('builds safely encoded storage keys without mode', () => {
    expect(buildStorageKey('git hub', 'moe', 'owner/name', 'repo:demo')).toBe(
      'largechat:git%20hub:moe:owner%2Fname:repo%3Ademo'
    )
  })
})

describe('request history and turns', () => {
  it('excludes welcome, thinking, streaming, aborted, error, and placeholder messages from history', () => {
    const longText = 'x'.repeat(4100)
    const conversation = makeConversation('conv-1', [
      {
        id: 'welcome',
        role: 'assistant',
        text: 'Hello, is there anything I can help with? ',
        status: 'complete',
        isWelcome: true,
      },
      { id: 'u1', role: 'user', text: 'valid user', status: 'complete' },
      {
        id: 'a1',
        role: 'assistant',
        text: longText,
        thinking: 'hidden thought',
        status: 'complete',
      },
      { id: 'a2', role: 'assistant', text: 'partial', status: 'streaming' },
      { id: 'a3', role: 'assistant', text: 'Request aborted.', status: 'aborted' },
      { id: 'a4', role: 'assistant', text: 'Request error', status: 'error' },
      { id: 'a5', role: 'assistant', text: '', status: 'streaming' },
    ])

    const history = buildRequestHistory(conversation)

    expect(history).toHaveLength(2)
    expect(history[0]).toEqual({ role: 'user', content: 'valid user' })
    expect(history[1]).toEqual({ role: 'assistant', content: 'x'.repeat(4000) })
    expect(history.map((message) => message.content)).not.toContain('hidden thought')
  })

  it('uses the send-before snapshot so the current question is not in this request history', () => {
    const beforeSend = makeConversation('conv-1', [
      { id: 'u1', role: 'user', text: 'previous question', status: 'complete' },
      { id: 'a1', role: 'assistant', text: 'previous answer', status: 'complete' },
    ])
    const history = buildRequestHistory(beforeSend)
    const afterSend = startUserTurn(beforeSend, 'current question', {
      now: 2,
      idFactory: makeIdFactory(),
      assistantMessageId: 'assistant-current',
    })

    expect(history.map((message) => message.content)).toEqual([
      'previous question',
      'previous answer',
    ])
    expect(history.map((message) => message.content)).not.toContain('current question')
    expect(afterSend.lastUserMessage).toBe('current question')
  })

  it('clears stale retry state when starting a new question', () => {
    const conversation = makeConversation(
      'conv-1',
      [{ id: 'a1', role: 'assistant', text: 'Request aborted.', status: 'aborted' }],
      { lastUserMessage: 'old question', canRetry: true }
    )

    const next = startUserTurn(conversation, 'new question', {
      now: 2,
      idFactory: makeIdFactory(),
    })

    expect(next.canRetry).toBeUndefined()
    expect(next.lastUserMessage).toBe('new question')
    expect(next.title).toBe('new question')
  })

  it('generates compact titles for Chinese, emoji, and newlines', () => {
    expect(generateConversationTitle('第一行\n第二行 😀 继续提问', 9)).toBe('第一行 第二行 😀...')
    expect(generateConversationTitle(' short title ', 20)).toBe('short title')
  })

  it('keeps only the latest 20 complete history messages', () => {
    const conversation = makeConversation(
      'conv-1',
      Array.from({ length: 25 }, (_, index) => ({
        id: `u${index}`,
        role: 'user' as const,
        text: `message-${index}`,
        status: 'complete' as const,
      }))
    )

    const history = buildRequestHistory(conversation)

    expect(history).toHaveLength(20)
    expect(history[0].content).toBe('message-5')
    expect(history[19].content).toBe('message-24')
  })

  it('can exclude the retried user message from retry history', () => {
    const conversation = makeConversation(
      'conv-1',
      [
        { id: 'u1', role: 'user', text: 'previous question', status: 'complete' },
        { id: 'a1', role: 'assistant', text: 'previous answer', status: 'complete' },
        { id: 'u2', role: 'user', text: 'retried question', status: 'complete' },
        { id: 'a2', role: 'assistant', text: 'Request aborted.', status: 'aborted' },
      ],
      { lastUserMessage: 'retried question', canRetry: true }
    )

    const history = buildRequestHistory(conversation, { excludeLastUserMessage: true })

    expect(history.map((message) => message.content)).toEqual([
      'previous question',
      'previous answer',
    ])
  })

  it('can append stream and thinking tokens without changing updatedAt until the snapshot is touched', () => {
    const conversation = makeConversation('conv-1', [
      { id: 'a1', role: 'assistant', text: '', status: 'streaming' },
    ])

    const updated = updateAssistantMessage(conversation, {
      assistantMessageId: 'a1',
      text: 'token',
      thinking: 'reasoning',
      appendText: true,
      appendThinking: true,
      touchUpdatedAt: false,
      now: 20,
    })
    const touched = touchConversation(updated, { now: 20 })

    expect(updated.updatedAt).toBe(1)
    expect(updated.messages[0].text).toBe('token')
    expect(updated.messages[0].thinking).toBe('reasoning')
    expect(touched.updatedAt).toBe(20)
  })
})

describe('stream isolation and throttled persistence', () => {
  it('rejects late stream events from old run, assistant, or storage key', () => {
    const current = {
      currentStorageKey: 'key-a',
      activeConversationId: 'conv-a',
      activeStreamRunId: 'run-a',
      assistantMessage: { id: 'assistant-a' },
    }
    const captured = {
      capturedStorageKey: 'key-a',
      capturedConversationId: 'conv-a',
      capturedStreamRunId: 'run-a',
      capturedAssistantMessageId: 'assistant-a',
    }

    expect(canApplyStreamEvent(current, captured)).toBe(true)
    expect(canApplyStreamEvent(current, { ...captured, capturedStreamRunId: 'old-run' })).toBe(
      false
    )
    expect(
      canApplyStreamEvent(current, { ...captured, capturedAssistantMessageId: 'old-assistant' })
    ).toBe(false)
    expect(canApplyStreamEvent(current, { ...captured, capturedStorageKey: 'old-key' })).toBe(false)
  })

  it('captures the storage key at schedule time for throttled persistence', () => {
    vi.useFakeTimers()
    const storage = makeStorage()
    const state: ChatState = createDefaultChatState({ now: 1, idFactory: makeIdFactory() })
    const scheduler = createPersistScheduler(storage, {
      delayMs: 100,
      now: 1,
      idFactory: makeIdFactory(),
    })

    scheduler.schedulePersist('old-key', state)
    vi.advanceTimersByTime(100)

    expect(storage.values.has('old-key')).toBe(true)
    expect(storage.values.has('new-key')).toBe(false)
  })
})

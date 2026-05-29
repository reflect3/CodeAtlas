import axios, { type AxiosInstance, type AxiosRequestConfig } from 'axios'

// Define API response types
export interface GenerateRequestParams {
  owner: string
  repo: string
  platform?: string
  need_update?: boolean
  branch_mode?: string
  update_strategy?: 'auto' | 'full' | 'incremental' | 'analyze_changes'
  mode?: string // Generation mode: "fast" or "smart"
  max_workers?: number
  log?: boolean
}

export interface GenerateRequest {
  mode: 'sub' | 'moe' // Generation agent: "sub" or "moe"
  request: GenerateRequestParams
}

export interface BaseResponse<T = unknown> {
  code: number
  message: string
  data: T
}

interface WikiInfo {
  owner: string
  repo: string
  platform?: string
  wiki_path: string
  wiki_url: string
  total_files: number
  generated_at: string
  updated_at?: string
  mode: string
  artifact_key?: string
  request_key?: string
}

export interface FileInfo {
  name: string
  path: string
  url: string
  size: number
}

export interface GenerateResponseData {
  owner: string
  repo: string
  wiki_path: string
  wiki_url: string
  files: FileInfo[]
  total_files: number
}

export interface WikiFilesResponse {
  files: FileInfo[]
  total_files: number
}

export type TaskStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'canceled'

export interface TaskError {
  code: string
  message: string
  details: Record<string, unknown>
  retryable: boolean
}

export interface NormalizedGenerationRequest {
  platform: string
  owner: string
  repo: string
  doc_mode: 'sub' | 'moe'
  quality_mode: string
  analysis_scope: string
  update_strategy: 'auto' | 'full' | 'incremental' | 'analyze_changes'
  need_update: boolean
  agent_max_workers: number
  log: boolean
}

export interface GenerationRequestSnapshot {
  normalized_request: NormalizedGenerationRequest
  artifact_key: string
  request_key: string
  source: string
  operation_id: string
  retry_of_task_id?: string | null
}

export interface TaskRuntimeSnapshot {
  status: TaskStatus
  stage: string
  progress: number
  message: string
  logs: string[]
  cancel_requested: boolean
  queue_position?: number | null
  seq: number
  created_at: string
  queued_at?: string | null
  started_at?: string | null
  finished_at?: string | null
  updated_at: string
  duration_ms?: number | null
  wiki_info?: GenerateResponseData | null
  error?: TaskError | null
}

export interface TaskSummary {
  task_id: string
  request_snapshot: GenerationRequestSnapshot
  runtime_snapshot: TaskRuntimeSnapshot
}

export interface TaskDetail extends TaskSummary {
  recent_logs: string[]
  logs_truncated: boolean
}

export interface CreateTaskResponse {
  task_id: string
  task: TaskSummary
  cache_hit: boolean
  existing_task_id?: string | null
}

export interface ListGenerationTasksResponse {
  tasks: TaskSummary[]
  total_tasks: number
  limit: number
  has_more: boolean
}

export interface GenerationTaskEvent {
  seq: number
  event: string
  at: string
  data: Record<string, unknown>
}

export interface RetryGenerationTaskRequest {
  need_update?: boolean
  quality_mode?: string
  analysis_scope?: string
  update_strategy?: 'auto' | 'full' | 'incremental' | 'analyze_changes'
  agent_max_workers?: number
  log?: boolean
}

export interface PartialWikiResponse {
  task_id: string
  status: TaskStatus
  files: FileInfo[]
  total_files: number
  notice: string
}

export interface DeleteRepoResponseData {
  owner: string
  repo: string
  deleted_paths: string[]
  missing_paths: string[]
  failed_paths: string[]
  deleted_task_ids: string[]
}

interface ListResponse {
  wikis: WikiInfo[]
  total_wikis: number
}

// RAG request and response types
export type RagMode = 'fast' | 'smart' | 'cite'
export type RagDocMode = 'sub' | 'moe'

export interface RagChatMessage {
  role: 'user' | 'assistant'
  content: string
}

export interface RagSource {
  id: string
  title: string
  path: string
  url: string
  doc_mode: RagDocMode
}

export interface RagErrorData {
  code: string
  message: string
  suggestion: string
  retryable: boolean
}

export interface RagAskRequest {
  owner: string
  repo: string
  platform?: string
  mode?: RagMode
  doc_mode?: RagDocMode
  session_id?: string
  history?: RagChatMessage[]
  question: string
}

export interface RagAskResponseData {
  answer: string
  delta?: string // Incremental token for streaming output. When present, append to current answer.
  thinking?: string // Provider-returned thinking/reasoning text, separate from answer.
  thinking_delta?: string // Incremental thinking/reasoning token for streaming output.
  node?: string // Current node name, e.g. "Intent" / "Rewrite" / "Retrieve" / "Judge" / "Generate"
  sources?: string[] // Referenced document sources used for the answer
  references?: RagSource[] // Structured referenced wiki sources used for the answer
  error?: RagErrorData
}

// Create axios instance
const instance: AxiosInstance = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1', // Default to new API base
  timeout: 10000, // Request timeout
})

// Request interceptor
instance.interceptors.request.use(
  (config) => {
    return config
  },
  (error) => {
    return Promise.reject(error)
  }
)

// Response interceptor
instance.interceptors.response.use(
  (response) => {
    return response
  },
  (error) => {
    return Promise.reject(error)
  }
)

// Generic request function
export const request = async <T = unknown>(
  config: AxiosRequestConfig
): Promise<BaseResponse<T>> => {
  const response = await instance(config)
  return response.data
}

// API call functions
export const generateDoc = async (
  data: GenerateRequest
): Promise<BaseResponse<GenerateResponseData>> => {
  return request<GenerateResponseData>({ method: 'POST', url: '/agents/generate', data })
}

export const createGenerationTask = async (
  data: GenerateRequest
): Promise<BaseResponse<CreateTaskResponse>> => {
  return request<CreateTaskResponse>({ method: 'POST', url: '/agents/tasks', data })
}

export const getGenerationTask = async (taskId: string): Promise<BaseResponse<TaskDetail>> => {
  return request<TaskDetail>({ method: 'GET', url: `/agents/tasks/${encodeURIComponent(taskId)}` })
}

export const cancelGenerationTask = async (taskId: string): Promise<BaseResponse<TaskDetail>> => {
  return request<TaskDetail>({
    method: 'POST',
    url: `/agents/tasks/${encodeURIComponent(taskId)}/cancel`,
  })
}

export const deleteGenerationTask = async (taskId: string): Promise<BaseResponse<TaskDetail>> => {
  return request<TaskDetail>({
    method: 'DELETE',
    url: `/agents/tasks/${encodeURIComponent(taskId)}`,
  })
}

export const retryGenerationTask = async (
  taskId: string,
  data?: RetryGenerationTaskRequest
): Promise<BaseResponse<CreateTaskResponse>> => {
  return request<CreateTaskResponse>({
    method: 'POST',
    url: `/agents/tasks/${encodeURIComponent(taskId)}/retry`,
    data,
  })
}

export const listGenerationTasks = async (
  limit = 50
): Promise<BaseResponse<ListGenerationTasksResponse>> => {
  return request<ListGenerationTasksResponse>({
    method: 'GET',
    url: '/agents/tasks',
    params: { limit },
  })
}

export const getPartialWiki = async (
  taskId: string
): Promise<BaseResponse<PartialWikiResponse>> => {
  return request<PartialWikiResponse>({
    method: 'GET',
    url: `/agents/tasks/${encodeURIComponent(taskId)}/partial-wiki`,
  })
}

export const listDocs = async (): Promise<BaseResponse<ListResponse>> => {
  return request<ListResponse>({ method: 'GET', url: '/agents/list' })
}

export const getWikiFiles = async (
  owner: string,
  repo: string,
  mode: 'sub' | 'moe',
  platform = 'github'
): Promise<BaseResponse<WikiFilesResponse>> => {
  return request<WikiFilesResponse>({
    method: 'GET',
    url: `/agents/wikis/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}`,
    params: { mode, platform },
  })
}

export const deleteRepoDocs = async (
  owner: string,
  repo: string,
  mode: 'sub' | 'moe' = 'sub',
  platform = 'github'
): Promise<BaseResponse<DeleteRepoResponseData>> => {
  return request<DeleteRepoResponseData>({
    method: 'DELETE',
    url: `/agents/wikis/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}`,
    params: { mode, platform },
  })
}

export const streamGenerationTaskEvents = async (
  taskId: string,
  onEvent: (event: GenerationTaskEvent | { event: 'ping'; data: Record<string, unknown> }) => void,
  options: { afterSeq?: number; signal?: AbortSignal } = {}
): Promise<void> => {
  const baseURL = instance.defaults.baseURL || ''
  const params = new URLSearchParams()
  if (typeof options.afterSeq === 'number') {
    params.set('after_seq', String(options.afterSeq))
  }
  const suffix = params.toString() ? `?${params.toString()}` : ''
  const response = await fetch(
    `${baseURL}/agents/tasks/${encodeURIComponent(taskId)}/events${suffix}`,
    {
      headers: { Accept: 'text/event-stream' },
      signal: options.signal,
    }
  )

  if (!response.ok) {
    throw new Error(`Task event stream failed with status ${response.status}`)
  }

  const reader = response.body?.getReader()
  if (!reader) return

  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const emitRaw = (rawEvent: string) => {
    const lines = rawEvent.split(/\r?\n/)
    let eventName = 'message'
    let dataText = ''
    let eventId: number | null = null

    for (const line of lines) {
      if (line.startsWith('event:')) eventName = line.slice(6).trim()
      if (line.startsWith('data:')) dataText += line.slice(5).trim()
      if (line.startsWith('id:')) {
        const parsed = Number(line.slice(3).trim())
        eventId = Number.isFinite(parsed) ? parsed : null
      }
    }

    if (!dataText) {
      onEvent({ event: eventName as 'ping', data: {} })
      return
    }

    try {
      const parsed = JSON.parse(dataText) as Partial<GenerationTaskEvent> & Record<string, unknown>
      const seq = typeof parsed.seq === 'number' ? parsed.seq : eventId || 0
      const data =
        parsed.data && typeof parsed.data === 'object'
          ? (parsed.data as Record<string, unknown>)
          : parsed
      onEvent({
        seq,
        event: typeof parsed.event === 'string' ? parsed.event : eventName,
        at: typeof parsed.at === 'string' ? parsed.at : new Date().toISOString(),
        data,
      })
    } catch (err) {
      console.debug('Failed to parse task stream payload:', err)
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      let boundary = buffer.indexOf('\n\n')
      while (boundary !== -1) {
        const rawEvent = buffer.slice(0, boundary).trim()
        buffer = buffer.slice(boundary + 2)
        if (rawEvent) emitRaw(rawEvent)
        boundary = buffer.indexOf('\n\n')
      }
    }
    buffer += decoder.decode()
    const trailing = buffer.trim()
    if (trailing) emitRaw(trailing)
  } catch (err) {
    if (options.signal?.aborted) return
    throw err
  } finally {
    reader.releaseLock()
  }
}

export const generateDocStream = async (
  data: GenerateRequest,
  onMessage: (event: BaseResponse<unknown>) => void | Promise<void>,
  options: { signal?: AbortSignal } = {}
): Promise<BaseResponse<unknown> | undefined> => {
  const baseURL = instance.defaults.baseURL || ''
  const response = await fetch(`${baseURL}/agents/generate-stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(data),
    signal: options.signal,
  })

  if (!response.ok) {
    throw new Error(`Stream request failed with status ${response.status}`)
  }

  const contentType = response.headers.get('content-type') || ''
  let lastEvent: BaseResponse<unknown> | undefined

  if (contentType.includes('application/json')) {
    lastEvent = (await response.json()) as BaseResponse<unknown>
    await onMessage(lastEvent)
    return lastEvent
  }

  const reader = response.body?.getReader()
  if (!reader) {
    return undefined
  }

  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      let boundary = buffer.indexOf('\n\n')
      while (boundary !== -1) {
        const rawEvent = buffer.slice(0, boundary).trim()
        buffer = buffer.slice(boundary + 2)

        if (rawEvent.startsWith('data:')) {
          const payload = rawEvent.replace(/^data:\s*/, '')
          if (payload) {
            try {
              const parsed = JSON.parse(payload) as BaseResponse<unknown>
              lastEvent = parsed
              await onMessage(parsed)
            } catch (err) {
              console.error('Failed to parse stream payload:', err)
            }
          }
        }

        boundary = buffer.indexOf('\n\n')
      }
    }

    buffer += decoder.decode()

    const remaining = buffer.trim()
    if (remaining.startsWith('data:')) {
      const payload = remaining.replace(/^data:\s*/, '')
      if (payload) {
        try {
          const parsed = JSON.parse(payload) as BaseResponse<unknown>
          lastEvent = parsed
          await onMessage(parsed)
        } catch (err) {
          console.error('Failed to parse trailing stream payload:', err)
        }
      }
    }
  } catch (err) {
    if (options.signal?.aborted) {
      const abortError = err as { name?: string }
      if (err instanceof DOMException && err.name === 'AbortError') {
        return lastEvent
      }
      if (abortError?.name === 'AbortError') {
        return lastEvent
      }
    }
    throw err
  } finally {
    reader.releaseLock()
  }

  return lastEvent
}

// RAG API call functions
export const askRag = async (data: RagAskRequest): Promise<BaseResponse<RagAskResponseData>> => {
  return request<RagAskResponseData>({ method: 'POST', url: '/rag/ask', data })
}

export const askRagStream = async (
  data: RagAskRequest,
  onMessage: (event: BaseResponse<RagAskResponseData>) => void | Promise<void>,
  options: { signal?: AbortSignal } = {}
): Promise<BaseResponse<RagAskResponseData> | undefined> => {
  const baseURL = instance.defaults.baseURL || ''
  const response = await fetch(`${baseURL}/rag/ask-stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(data),
    signal: options.signal,
  })

  if (!response.ok) {
    throw new Error(`RAG stream request failed with status ${response.status}`)
  }

  const contentType = response.headers.get('content-type') || ''
  let lastEvent: BaseResponse<RagAskResponseData> | undefined

  if (contentType.includes('application/json')) {
    lastEvent = (await response.json()) as BaseResponse<RagAskResponseData>
    await onMessage(lastEvent)
    return lastEvent
  }

  const reader = response.body?.getReader()
  if (!reader) {
    return undefined
  }

  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      let boundary = buffer.indexOf('\n\n')
      while (boundary !== -1) {
        const rawEvent = buffer.slice(0, boundary).trim()
        buffer = buffer.slice(boundary + 2)

        if (rawEvent.startsWith('data:')) {
          const payload = rawEvent.replace(/^data:\s*/, '')
          if (payload) {
            try {
              const parsed = JSON.parse(payload) as BaseResponse<RagAskResponseData>
              lastEvent = parsed
              await onMessage(parsed)
            } catch (err) {
              console.error('Failed to parse RAG stream payload:', err)
            }
          }
        }

        boundary = buffer.indexOf('\n\n')
      }
    }

    buffer += decoder.decode()

    const remaining = buffer.trim()
    if (remaining.startsWith('data:')) {
      const payload = remaining.replace(/^data:\s*/, '')
      if (payload) {
        try {
          const parsed = JSON.parse(payload) as BaseResponse<RagAskResponseData>
          lastEvent = parsed
          await onMessage(parsed)
        } catch (err) {
          console.error('Failed to parse trailing RAG stream payload:', err)
        }
      }
    }
  } catch (err) {
    if (options.signal?.aborted) {
      const abortError = err as { name?: string }
      if (err instanceof DOMException && err.name === 'AbortError') {
        return lastEvent
      }
      if (abortError?.name === 'AbortError') {
        return lastEvent
      }
    }
    throw err
  } finally {
    reader.releaseLock()
  }

  return lastEvent
}

// Resolve backend static file URL (e.g. "/wikis/..") to full origin.
export const resolveBackendStaticUrl = (path: string) => {
  const base = instance.defaults.baseURL || ''
  let origin = base
  try {
    const u = new URL(base)
    origin = u.origin
  } catch (err) {
    // fallback: strip possible /api/v1 suffix
    origin = base.replace(/\/api\/v1\/?$/, '')
  }

  if (!path) return origin
  if (path.startsWith('http://') || path.startsWith('https://')) return path
  if (path.startsWith('/')) return `${origin}${path}`
  return `${origin}/${path}`
}

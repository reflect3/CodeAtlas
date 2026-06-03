import { describe, expect, it } from 'vitest'
import {
  deriveCardView,
  groupRepoHistory,
  matchesSearch,
  sortItems,
  toStatusBucket,
  type DocMode,
  type WikiItem,
} from '../historyView'
import type { TaskStatus, TaskSummary } from '../request'

const makeWiki = (overrides: Partial<WikiItem> = {}): WikiItem => ({
  owner: 'octo',
  repo: 'demo',
  platform: 'github',
  wiki_path: '/wiki',
  wiki_url: 'http://example/wiki',
  total_files: 3,
  generated_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
  mode: 'sub',
  ...overrides,
})

interface MakeTaskOptions {
  owner?: string
  repo?: string
  platform?: string
  docMode?: DocMode
  status?: TaskStatus
  updatedAt?: string
  cancelRequested?: boolean
  queuePosition?: number | null
  taskId?: string
}

const makeTask = (options: MakeTaskOptions = {}): TaskSummary => {
  const {
    owner = 'octo',
    repo = 'demo',
    platform = 'github',
    docMode = 'sub',
    status = 'succeeded',
    updatedAt = '2026-01-01T00:00:00Z',
    cancelRequested = false,
    queuePosition = null,
    taskId = `task-${owner}-${repo}-${docMode}-${status}`,
  } = options
  return {
    task_id: taskId,
    request_snapshot: {
      normalized_request: {
        platform,
        owner,
        repo,
        doc_mode: docMode,
        quality_mode: 'smart',
        analysis_scope: 'full',
        update_strategy: 'auto',
        need_update: false,
        agent_max_workers: 4,
        log: false,
      },
      artifact_key: `${platform}:${owner}/${repo}:${docMode}`,
      request_key: `${platform}:${owner}/${repo}:${docMode}:req`,
      source: 'test',
      operation_id: `op-${taskId}`,
    },
    runtime_snapshot: {
      status,
      stage: 'indexing',
      progress: status === 'succeeded' ? 100 : 40,
      message: '',
      logs: [],
      cancel_requested: cancelRequested,
      queue_position: queuePosition,
      seq: 1,
      created_at: updatedAt,
      updated_at: updatedAt,
    },
  }
}

describe('groupRepoHistory', () => {
  it('merges sub and moe wikis for the same repo into one card', () => {
    const groups = groupRepoHistory(
      [makeWiki({ mode: 'sub' }), makeWiki({ mode: 'moe', updated_at: '2026-02-01T00:00:00Z' })],
      []
    )

    expect(groups).toHaveLength(1)
    expect(groups[0].modes).toEqual(['sub', 'moe'])
    // No active task, so the first published mode (sub) is displayed.
    expect(groups[0].selectedMode).toBe('sub')
    expect(groups[0].currentInfo?.mode).toBe('sub')
    // updatedAt reflects the most recent of the merged modes.
    expect(Date.parse(groups[0].updatedAt)).toBe(Date.parse('2026-02-01T00:00:00Z'))
  })

  it('prefers the mode with an active task and yields no published doc when only a task exists', () => {
    const groups = groupRepoHistory(
      [makeWiki({ mode: 'sub' })],
      [makeTask({ docMode: 'moe', status: 'running', updatedAt: '2026-03-01T00:00:00Z' })]
    )

    expect(groups).toHaveLength(1)
    expect(groups[0].modes).toEqual(['sub', 'moe'])
    expect(groups[0].selectedMode).toBe('moe')
    expect(groups[0].currentInfo).toBeNull()
    expect(deriveCardView(groups[0]).statusBucket).toBe('active')
  })

  it('skips wikis with no files', () => {
    expect(groupRepoHistory([makeWiki({ total_files: 0 })], [])).toHaveLength(0)
  })

  it('orders cards by most recently updated first', () => {
    const groups = groupRepoHistory(
      [
        makeWiki({ owner: 'zeta', repo: 'a', updated_at: '2026-05-01T00:00:00Z' }),
        makeWiki({ owner: 'alpha', repo: 'b', updated_at: '2026-01-01T00:00:00Z' }),
      ],
      []
    )

    expect(groups.map((group) => `${group.owner}/${group.repo}`)).toEqual(['zeta/a', 'alpha/b'])
  })
})

describe('deriveCardView', () => {
  it('marks a published-only repo as published and deletable but not retryable', () => {
    const [group] = groupRepoHistory([makeWiki({ total_files: 7 })], [])
    const view = deriveCardView(group)

    expect(view.statusClass).toBe('published')
    expect(view.statusLabel).toBe('published')
    expect(view.statusBucket).toBe('published')
    expect(view.hasPublishedDocs).toBe(true)
    expect(view.canRetry).toBe(false)
    expect(view.canDelete).toBe(true)
    expect(view.currentTask).toBeNull()
  })

  it('treats a terminal task without docs as failed, retryable, and deletable', () => {
    const [group] = groupRepoHistory([], [makeTask({ status: 'failed' })])
    const view = deriveCardView(group)

    expect(view.statusBucket).toBe('failed')
    expect(view.statusLabel).toBe('failed')
    expect(view.hasPublishedDocs).toBe(false)
    expect(view.canRetry).toBe(true)
    expect(view.canDelete).toBe(true)
  })

  it('keeps a succeeded task without a matching wiki in the published bucket', () => {
    const [group] = groupRepoHistory([], [makeTask({ status: 'succeeded' })])
    const view = deriveCardView(group)

    expect(view.statusLabel).toBe('succeeded')
    expect(view.statusBucket).toBe('published')
    expect(view.hasPublishedDocs).toBe(false)
    expect(view.canDelete).toBe(true)
  })

  it('labels a queued task with its position and a canceling run distinctly', () => {
    const [queued] = groupRepoHistory([], [makeTask({ status: 'queued', queuePosition: 2 })])
    expect(deriveCardView(queued).statusLabel).toBe('queued #2')
    expect(deriveCardView(queued).statusBucket).toBe('active')

    const [canceling] = groupRepoHistory(
      [],
      [makeTask({ status: 'running', cancelRequested: true })]
    )
    const view = deriveCardView(canceling)
    expect(view.statusClass).toBe('canceling')
    expect(view.statusLabel).toBe('canceling')
    expect(view.statusBucket).toBe('active')
  })
})

describe('toStatusBucket', () => {
  it('maps every displayed status class into one of the four buckets', () => {
    expect(toStatusBucket('running')).toBe('active')
    expect(toStatusBucket('queued')).toBe('active')
    expect(toStatusBucket('canceling')).toBe('active')
    expect(toStatusBucket('published')).toBe('published')
    expect(toStatusBucket('succeeded')).toBe('published')
    expect(toStatusBucket('failed')).toBe('failed')
    expect(toStatusBucket('canceled')).toBe('failed')
    // Unknown classes default to published rather than disappearing from filters.
    expect(toStatusBucket('mystery')).toBe('published')
  })
})

describe('matchesSearch', () => {
  it('matches owner/repo case-insensitively and treats an empty query as match-all', () => {
    const [group] = groupRepoHistory([makeWiki({ owner: 'My-Org', repo: 'Cool-Repo' })], [])

    expect(matchesSearch(group, '')).toBe(true)
    expect(matchesSearch(group, '   ')).toBe(true)
    expect(matchesSearch(group, 'cool')).toBe(true)
    expect(matchesSearch(group, 'MY-ORG/cool')).toBe(true)
    expect(matchesSearch(group, 'nope')).toBe(false)
  })
})

describe('sortItems', () => {
  it('sorts by name ascending and by recent descending without mutating the input', () => {
    const groups = groupRepoHistory(
      [
        makeWiki({ owner: 'zeta', repo: 'a', updated_at: '2026-05-01T00:00:00Z' }),
        makeWiki({ owner: 'alpha', repo: 'b', updated_at: '2026-01-01T00:00:00Z' }),
      ],
      []
    )
    const originalOrder = groups.map((group) => `${group.owner}/${group.repo}`)

    expect(sortItems(groups, 'name').map((group) => `${group.owner}/${group.repo}`)).toEqual([
      'alpha/b',
      'zeta/a',
    ])
    expect(sortItems(groups, 'recent').map((group) => `${group.owner}/${group.repo}`)).toEqual([
      'zeta/a',
      'alpha/b',
    ])
    // sortItems returns a copy; the caller's array is untouched.
    expect(groups.map((group) => `${group.owner}/${group.repo}`)).toEqual(originalOrder)
  })
})

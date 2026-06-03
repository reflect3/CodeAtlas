import { describe, expect, it } from 'vitest'

import { buildCodeReferenceUrl, codeReferenceRevision } from '../codeReferences'
import type { RagCodeReference } from '../request'

const reference = (overrides: Partial<RagCodeReference> = {}): RagCodeReference => ({
  id: 'C1',
  path: 'src/main app.ts',
  start_line: 10,
  end_line: 12,
  symbol: 'main',
  kind: 'function',
  ...overrides,
})

describe('code reference links', () => {
  it('uses commit metadata for Gitee code links instead of hardcoding master', () => {
    const url = buildCodeReferenceUrl(reference({ commit: 'abc123' }), {
      owner: 'my org',
      repo: 'demo_repo',
      platform: 'gitee',
    })

    expect(url).toBe('https://gitee.com/my%20org/demo_repo/blob/abc123/src/main%20app.ts#L10-L12')
    expect(url).not.toContain('/blob/master/')
  })

  it('falls back to branch or source branch when commit is absent', () => {
    expect(codeReferenceRevision(reference({ branch: 'main' }))).toBe('main')
    expect(codeReferenceRevision(reference({ source_branch: 'dev' }))).toBe('dev')
  })

  it('ignores blank revision fields before falling back', () => {
    expect(codeReferenceRevision(reference({ commit: '   ', branch: 'main' }))).toBe('main')
    expect(
      codeReferenceRevision(reference({ commit: '', branch: ' ', source_branch: 'dev' }))
    ).toBe('dev')
    expect(
      buildCodeReferenceUrl(reference({ commit: '   ', branch: 'main' }), {
        owner: 'owner',
        repo: 'repo',
        platform: 'gitee',
      })
    ).toBe('https://gitee.com/owner/repo/blob/main/src/main%20app.ts#L10-L12')
  })

  it('does not guess a Gitee revision when backend metadata is missing', () => {
    expect(
      buildCodeReferenceUrl(reference(), {
        owner: 'owner',
        repo: 'repo',
        platform: 'gitee',
      })
    ).toBe('')
  })

  it('keeps GitHub HEAD fallback for older payloads', () => {
    expect(
      buildCodeReferenceUrl(reference({ start_line: 5, end_line: 5 }), {
        owner: 'owner',
        repo: 'repo',
        platform: 'github',
      })
    ).toBe('https://github.com/owner/repo/blob/HEAD/src/main%20app.ts#L5')
  })
})

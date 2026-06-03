import { describe, expect, it } from 'vitest'

import {
  buildRepoDetailLocation,
  findRepoRouteSectionIndex,
  findRepoRouteSectionIndexByIdentity,
  hasRepoRouteQueryIdentity,
  resolveRepoRoute,
} from '../repoRoute'

describe('repo route helpers', () => {
  it('preserves owner and repo names that contain underscores', () => {
    const location = buildRepoDetailLocation({
      owner: 'my_org',
      repo: 'my_repo',
      mode: 'sub',
      platform: 'github',
      source: 'history',
    })

    expect(location).toMatchObject({
      name: 'RepoDetail',
      params: { repoId: 'my_org_my_repo' },
      query: {
        owner: 'my_org',
        repo: 'my_repo',
        mode: 'sub',
        platform: 'github',
        source: 'history',
      },
    })

    const resolved = resolveRepoRoute('my_org_my_repo', {
      owner: 'my_org',
      repo: 'my_repo',
    })

    expect(resolved).toEqual({
      repoId: 'my_org_my_repo',
      owner: 'my_org',
      repo: 'my_repo',
    })
  })

  it('keeps legacy owner_repo links working when query fields are absent', () => {
    expect(resolveRepoRoute('owner_repo_name', {})).toEqual({
      repoId: 'owner_repo_name',
      owner: 'owner',
      repo: 'repo_name',
    })
  })

  it('does not reuse colliding legacy repoId sections when query identifies another repo', () => {
    const sections = [
      { id: 'a_b_c', owner: 'a_b', repo: 'c', platform: 'github' },
      { id: 'a_b_c', owner: 'a', repo: 'b_c', platform: 'gitee' },
    ]
    const resolved = resolveRepoRoute('a_b_c', {
      owner: 'a',
      repo: 'b_c',
    })

    expect(hasRepoRouteQueryIdentity({ owner: 'a', repo: 'b_c' })).toBe(true)
    expect(
      findRepoRouteSectionIndex(sections, resolved, {
        platform: 'github',
        allowLegacyIdFallback: false,
      })
    ).toBe(-1)
  })

  it('matches the exact section identity when same-platform sections share a legacy repoId', () => {
    const sections = [
      { id: 'a_b_c', owner: 'a_b', repo: 'c', platform: 'github' },
      { id: 'a_b_c', owner: 'a', repo: 'b_c', platform: 'github' },
    ]

    expect(findRepoRouteSectionIndexByIdentity(sections, sections[1])).toBe(1)
  })

  it('still falls back by legacy repoId when query fields are absent', () => {
    const sections = [{ id: 'a_b_c', owner: 'a_b', repo: 'c', platform: 'github' }]
    const resolved = resolveRepoRoute('a_b_c', {})

    expect(hasRepoRouteQueryIdentity({})).toBe(false)
    expect(
      findRepoRouteSectionIndex(sections, resolved, {
        platform: 'github',
        allowLegacyIdFallback: true,
      })
    ).toBe(0)
  })
})

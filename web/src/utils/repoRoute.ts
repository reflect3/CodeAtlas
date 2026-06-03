import type { LocationQuery, LocationQueryRaw, RouteLocationRaw } from 'vue-router'

export interface ResolvedRepoRoute {
  repoId: string
  owner: string
  repo: string
}

export interface RepoRouteSectionIdentity {
  id: string
  owner: string
  repo: string
  platform: string
}

export interface RepoDetailLocationOptions {
  owner: string
  repo: string
  mode?: string
  platform?: string
  source?: string
  query?: LocationQueryRaw
}

const firstQueryValue = (value: LocationQuery[string]) => {
  if (Array.isArray(value)) return value[0] || ''
  return value || ''
}

export const repoRouteId = (owner: string, repo: string) => `${owner}_${repo}`

export const hasRepoRouteQueryIdentity = (query: LocationQuery = {}) => {
  const owner = String(firstQueryValue(query.owner)).trim()
  const repo = String(firstQueryValue(query.repo)).trim()
  return Boolean(owner && repo)
}

export const resolveRepoRoute = (
  repoIdParam: unknown,
  query: LocationQuery = {}
): ResolvedRepoRoute => {
  const repoId = typeof repoIdParam === 'string' ? repoIdParam : ''
  const owner = String(firstQueryValue(query.owner)).trim()
  const repo = String(firstQueryValue(query.repo)).trim()
  if (owner && repo) {
    return {
      repoId: repoId || repoRouteId(owner, repo),
      owner,
      repo,
    }
  }

  const separator = repoId.indexOf('_')
  if (separator === -1) return { repoId, owner: '', repo: '' }
  return {
    repoId,
    owner: repoId.slice(0, separator),
    repo: repoId.slice(separator + 1),
  }
}

export const findRepoRouteSectionIndex = <T extends RepoRouteSectionIdentity>(
  sections: readonly T[],
  resolved: ResolvedRepoRoute,
  {
    platform,
    allowLegacyIdFallback,
  }: {
    platform: string
    allowLegacyIdFallback: boolean
  }
) => {
  const matchesPlatform = (section: RepoRouteSectionIdentity) => section.platform === platform
  const exactIndex = sections.findIndex(
    (section) =>
      section.owner === resolved.owner && section.repo === resolved.repo && matchesPlatform(section)
  )
  if (exactIndex >= 0) return exactIndex
  if (!allowLegacyIdFallback) return -1
  return sections.findIndex((section) => section.id === resolved.repoId && matchesPlatform(section))
}

export const findRepoRouteSectionIndexByIdentity = <T extends RepoRouteSectionIdentity>(
  sections: readonly T[],
  identity: RepoRouteSectionIdentity
) =>
  findRepoRouteSectionIndex(
    sections,
    {
      repoId: identity.id,
      owner: identity.owner,
      repo: identity.repo,
    },
    {
      platform: identity.platform,
      allowLegacyIdFallback: false,
    }
  )

export const buildRepoDetailLocation = ({
  owner,
  repo,
  mode,
  platform,
  source,
  query = {},
}: RepoDetailLocationOptions): RouteLocationRaw => ({
  name: 'RepoDetail',
  params: { repoId: repoRouteId(owner, repo) },
  query: {
    ...query,
    owner,
    repo,
    ...(mode ? { mode } : {}),
    ...(platform ? { platform } : {}),
    ...(source ? { source } : {}),
  },
})

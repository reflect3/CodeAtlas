import type { RagCodeReference } from './request'

export interface CodeReferenceUrlOptions {
  owner?: string
  repo?: string
  platform?: string
}

const encodeUrlPath = (path: string) =>
  path
    .split('/')
    .map((part) => encodeURIComponent(part))
    .join('/')

const codeReferenceLineAnchor = (reference: Pick<RagCodeReference, 'start_line' | 'end_line'>) =>
  reference.start_line === reference.end_line
    ? `#L${reference.start_line}`
    : `#L${reference.start_line}-L${reference.end_line}`

export const codeReferenceRevision = (reference: Partial<RagCodeReference>) => {
  for (const value of [reference.commit, reference.branch, reference.source_branch]) {
    const revision = String(value || '').trim()
    if (revision) return revision
  }
  return ''
}

export const buildCodeReferenceUrl = (
  reference: RagCodeReference,
  { owner, repo, platform = 'github' }: CodeReferenceUrlOptions
): string => {
  const ownerValue = owner?.trim()
  const repoValue = repo?.trim()
  const path = reference.path?.trim()
  if (!ownerValue || !repoValue || !path) return ''

  const normalizedPlatform = platform.toLowerCase()
  const encodedOwner = encodeURIComponent(ownerValue)
  const encodedRepo = encodeURIComponent(repoValue)
  const encodedPath = encodeUrlPath(path)
  const lineAnchor = codeReferenceLineAnchor(reference)
  const revision = codeReferenceRevision(reference)

  if (normalizedPlatform === 'gitee') {
    if (!revision) return ''
    return `https://gitee.com/${encodedOwner}/${encodedRepo}/blob/${encodeURIComponent(
      revision
    )}/${encodedPath}${lineAnchor}`
  }

  const githubRevision = revision || 'HEAD'
  return `https://github.com/${encodedOwner}/${encodedRepo}/blob/${encodeURIComponent(
    githubRevision
  )}/${encodedPath}${lineAnchor}`
}

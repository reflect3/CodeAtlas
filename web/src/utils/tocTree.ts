// Pure helpers for building and matching the RepoDetail file-outline (TOC) tree.
// All URL resolution is injected via `resolveUrl` so this module stays free of
// axios/request.ts/env dependencies and is directly unit-testable.

export interface HeadingItem {
  level: number
  title: string
  id: string
}

export interface FileItem {
  name: string
  url?: string
  headings?: HeadingItem[]
  expanded?: boolean
  depth: number
  isDir: boolean
  children?: FileItem[]
  fullPath: string
}

export type UrlResolver = (path: string) => string

// Minimal shape of a reference; structurally compatible with request.ts `RagSource`.
export interface ReferenceLike {
  url?: string | null
  path?: string | null
}

export const buildTocItems = (
  files: unknown[],
  options: {
    resolveUrl: UrlResolver
    resolvedUrlWithHeadings?: { url: string; headings?: HeadingItem[] }
  }
): FileItem[] => {
  const { resolveUrl } = options
  const rootChildren: FileItem[] = []

  const ensureDir = (
    children: FileItem[],
    name: string,
    depth: number,
    parentPath: string
  ): FileItem => {
    let node = children.find((it) => it.isDir && it.name === name)
    if (!node) {
      node = {
        name,
        isDir: true,
        depth,
        expanded: true,
        children: [],
        fullPath: parentPath ? `${parentPath}/${name}` : name,
      }
      children.push(node)
    }
    return node
  }

  for (const f of files as Record<string, unknown>[]) {
    const rec = f || {}
    const rawPath = String(rec.path ?? rec.name ?? rec.url ?? '').trim()
    const rawUrl = String(rec.url ?? '').trim()
    if (!rawPath && !rawUrl) continue

    const isMd = /\.md$/i.test(rawPath || rawUrl)
    if (!isMd) continue

    const segments = (rawPath || rawUrl).split(/[/\\]/).filter(Boolean)
    if (!segments.length) continue

    let children = rootChildren
    let depth = 0
    let parentPath = ''

    for (let i = 0; i < segments.length - 1; i++) {
      const seg = segments[i]
      if (!seg) continue
      const dir = ensureDir(children, seg, depth, parentPath || '')
      children = dir.children || (dir.children = [])
      parentPath = dir.fullPath ?? seg
      depth += 1
    }

    const baseName = segments[segments.length - 1] || rawPath || rawUrl
    let displayName = baseName.replace(/\.md$/i, '')
    displayName = displayName.replace(/_doc$/i, '')
    const url = resolveUrl(rawUrl || rawPath)

    const item: FileItem = {
      name: displayName,
      url,
      depth,
      isDir: false,
      expanded: false,
      fullPath: rawPath || rawUrl,
    }

    children.push(item)
  }

  if (options.resolvedUrlWithHeadings) {
    const { url, headings } = options.resolvedUrlWithHeadings
    const attach = (nodes: FileItem[]) => {
      for (const node of nodes) {
        if (!node.isDir && node.url === url && headings?.length) {
          node.headings = headings.map((h) => ({
            level: h.level,
            title: h.title,
            id: h.id,
          }))
          return true
        }
        if (node.children && node.children.length && attach(node.children)) return true
      }
      return false
    }
    attach(rootChildren)
  }

  return rootChildren
}

// Collect all headings from the TOC tree recursively
export const collectHeadingsMap = (items?: FileItem[]): Map<string, HeadingItem[]> => {
  const map = new Map<string, HeadingItem[]>()
  if (!items) return map
  const walk = (nodes: FileItem[]) => {
    for (const node of nodes) {
      if (!node.isDir && node.url && node.headings && node.headings.length) {
        map.set(node.url, node.headings)
      }
      if (node.children) walk(node.children)
    }
  }
  walk(items)
  return map
}

// Restore headings to the new TOC tree
export const restoreHeadingsToItems = (
  items: FileItem[],
  headingsMap: Map<string, HeadingItem[]>
) => {
  const walk = (nodes: FileItem[]) => {
    for (const node of nodes) {
      if (!node.isDir && node.url) {
        const headings = headingsMap.get(node.url)
        if (headings) {
          node.headings = headings
        }
      }
      if (node.children) walk(node.children)
    }
  }
  walk(items)
}

// Find first markdown file
export const findFirstMarkdownFile = (items?: FileItem[]): FileItem | null => {
  if (!items || items.length === 0) return null
  for (const item of items) {
    if (!item.isDir && item.url) return item
    if (item.children) {
      const found = findFirstMarkdownFile(item.children)
      if (found) return found
    }
  }
  return null
}

export const normalizeReferencePath = (value?: string | null) =>
  String(value || '')
    .replace(/\\/g, '/')
    .replace(/^\/+/, '')
    .split('#')[0]

// Pure matching core for `findTocItemByReference`: searches the given items for
// the first node matching the reference by resolved URL or normalized path.
export const matchTocItemByReference = (
  items: FileItem[] | undefined,
  reference: ReferenceLike,
  options: { resolveUrl: UrlResolver }
): FileItem | null => {
  const { resolveUrl } = options
  const refUrl = reference.url ? resolveUrl(reference.url).split('#')[0] : ''
  const refPath = normalizeReferencePath(reference.path)
  const refUrlPath = normalizeReferencePath(reference.url)

  const visit = (nodes?: FileItem[]): FileItem | null => {
    for (const item of nodes || []) {
      if (item.isDir) {
        const child = visit(item.children)
        if (child) return child
        continue
      }

      const itemUrl = item.url ? resolveUrl(item.url).split('#')[0] : ''
      const itemFullPath = normalizeReferencePath(item.fullPath)
      const itemUrlPath = normalizeReferencePath(item.url)

      if (refUrl && itemUrl === refUrl) return item
      if (refPath && itemFullPath === refPath) return item
      if (refPath && itemUrlPath.endsWith(`/${refPath}`)) return item
      if (refUrlPath && itemUrlPath.endsWith(refUrlPath)) return item
    }
    return null
  }

  return visit(items)
}

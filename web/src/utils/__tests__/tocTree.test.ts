import { describe, expect, it } from 'vitest'
import {
  buildTocItems,
  collectHeadingsMap,
  findFirstMarkdownFile,
  matchTocItemByReference,
  normalizeReferencePath,
  restoreHeadingsToItems,
} from '../tocTree'

// Mimics resolveBackendStaticUrl: idempotent for absolute urls, prefixes relatives.
const resolveUrl = (p: string) => {
  const s = String(p)
  return /^https?:\/\//.test(s) ? s : `https://api.test/${s.replace(/^\/+/, '')}`
}

describe('buildTocItems', () => {
  it('keeps only markdown files and resolves their urls', () => {
    const items = buildTocItems(
      [
        { path: 'a.md', url: '/static/a.md' },
        { path: 'b.png', url: '/static/b.png' },
      ],
      { resolveUrl }
    )
    expect(items).toHaveLength(1)
    expect(items[0]).toMatchObject({ name: 'a', isDir: false, url: 'https://api.test/static/a.md' })
  })

  it('nests files under directory nodes and strips _doc/.md from display names', () => {
    const items = buildTocItems(
      [{ path: 'guide/intro_doc.md', url: '/static/guide/intro_doc.md' }],
      {
        resolveUrl,
      }
    )
    expect(items).toHaveLength(1)
    const dir = items[0]
    expect(dir).toMatchObject({ name: 'guide', isDir: true, expanded: true })
    expect(dir.children).toHaveLength(1)
    expect(dir.children?.[0]).toMatchObject({ name: 'intro', fullPath: 'guide/intro_doc.md' })
  })

  it('skips entries that have neither a path nor a url', () => {
    expect(buildTocItems([{}], { resolveUrl })).toHaveLength(0)
  })

  it('attaches headings to the node whose resolved url matches', () => {
    const items = buildTocItems([{ path: 'a.md', url: '/static/a.md' }], {
      resolveUrl,
      resolvedUrlWithHeadings: {
        url: 'https://api.test/static/a.md',
        headings: [{ level: 1, title: 'T', id: 't' }],
      },
    })
    expect(items[0].headings).toEqual([{ level: 1, title: 'T', id: 't' }])
  })
})

describe('collectHeadingsMap + restoreHeadingsToItems', () => {
  it('round-trips headings keyed by url onto a freshly rebuilt tree', () => {
    const oldTree = buildTocItems([{ path: 'a.md', url: '/static/a.md' }], {
      resolveUrl,
      resolvedUrlWithHeadings: {
        url: 'https://api.test/static/a.md',
        headings: [{ level: 2, title: 'H', id: 'h' }],
      },
    })
    const map = collectHeadingsMap(oldTree)
    expect(map.get('https://api.test/static/a.md')).toEqual([{ level: 2, title: 'H', id: 'h' }])

    const newTree = buildTocItems([{ path: 'a.md', url: '/static/a.md' }], { resolveUrl })
    expect(newTree[0].headings).toBeUndefined()
    restoreHeadingsToItems(newTree, map)
    expect(newTree[0].headings).toEqual([{ level: 2, title: 'H', id: 'h' }])
  })

  it('returns an empty map for undefined items', () => {
    expect(collectHeadingsMap(undefined).size).toBe(0)
  })
})

describe('findFirstMarkdownFile', () => {
  it('returns the first file node in DFS order, descending into directories', () => {
    const tree = buildTocItems(
      [
        { path: 'docs/a.md', url: '/s/docs/a.md' },
        { path: 'b.md', url: '/s/b.md' },
      ],
      { resolveUrl }
    )
    expect(findFirstMarkdownFile(tree)?.name).toBe('a')
  })

  it('returns null for empty or undefined input', () => {
    expect(findFirstMarkdownFile([])).toBeNull()
    expect(findFirstMarkdownFile(undefined)).toBeNull()
  })
})

describe('normalizeReferencePath', () => {
  it('normalizes slashes, strips leading slashes, and drops the hash fragment', () => {
    expect(normalizeReferencePath('\\a\\b.md#frag')).toBe('a/b.md')
    expect(normalizeReferencePath('/x/y.md')).toBe('x/y.md')
    expect(normalizeReferencePath(null)).toBe('')
    expect(normalizeReferencePath(undefined)).toBe('')
  })
})

describe('matchTocItemByReference', () => {
  const tree = buildTocItems(
    [
      { path: 'guide/intro.md', url: '/static/guide/intro.md' },
      { path: 'readme.md', url: '/static/readme.md' },
    ],
    { resolveUrl }
  )

  it('matches by resolved url', () => {
    const found = matchTocItemByReference(tree, { url: '/static/guide/intro.md' }, { resolveUrl })
    expect(found?.name).toBe('intro')
  })

  it('matches by normalized full path', () => {
    const found = matchTocItemByReference(tree, { path: 'guide/intro.md' }, { resolveUrl })
    expect(found?.name).toBe('intro')
  })

  it('matches by url path suffix when only the basename is given', () => {
    const found = matchTocItemByReference(tree, { path: 'intro.md' }, { resolveUrl })
    expect(found?.name).toBe('intro')
  })

  it('returns null when nothing matches or items are missing', () => {
    expect(
      matchTocItemByReference(tree, { url: '/x/none.md', path: 'none.md' }, { resolveUrl })
    ).toBeNull()
    expect(matchTocItemByReference(undefined, { path: 'x' }, { resolveUrl })).toBeNull()
  })
})

import { describe, expect, it } from 'vitest'
import {
  escapeHtml,
  extractTitleFromMarkdown,
  renderMarkdown,
  withPartialNotice,
} from '../markdown'

describe('escapeHtml', () => {
  it('escapes the five HTML-sensitive characters', () => {
    expect(escapeHtml(`<a href="x">Tom & Jerry's</a>`)).toBe(
      '&lt;a href=&quot;x&quot;&gt;Tom &amp; Jerry&#39;s&lt;/a&gt;'
    )
  })

  it('coerces non-strings via String()', () => {
    expect(escapeHtml(123 as unknown as string)).toBe('123')
  })
})

describe('extractTitleFromMarkdown', () => {
  it('returns the first H1 text, trimmed', () => {
    expect(extractTitleFromMarkdown('intro line\n\n#    Title Here   \n\n## Sub')).toBe(
      'Title Here'
    )
  })

  it('ignores deeper headings and returns empty when there is no H1', () => {
    expect(extractTitleFromMarkdown('## Only H2\n### H3')).toBe('')
  })
})

describe('renderMarkdown', () => {
  it('renders HTML and extracts headings with ids in document order', () => {
    const { html, headings } = renderMarkdown('# Hello World\n\nsome text\n\n## Section Two')
    expect(html).toContain('Hello World')
    expect(headings).toHaveLength(2)
    expect(headings[0]).toMatchObject({ level: 1, title: 'Hello World' })
    expect(headings[1]).toMatchObject({ level: 2, title: 'Section Two' })
    expect(headings[0].id).toBeTruthy()
    expect(headings[1].id).toBeTruthy()
  })

  it('renders a mermaid fenced block into a zoomable, escaped container', () => {
    const { html } = renderMarkdown('```mermaid\ngraph TD; A-->B;\n```')
    expect(html).toContain('class="mermaid-container"')
    expect(html).toContain('<div class="mermaid">')
    expect(html).toContain('mermaid-zoom-btn')
    // The diagram source is HTML-escaped inside the .mermaid div.
    expect(html).toContain('graph TD; A--&gt;B;')
  })

  it('routes ordinary code fences through the highlight.js wrapper', () => {
    const { html } = renderMarkdown('```js\nconst x = 1\n```')
    expect(html).toContain('<pre class="hljs">')
  })
})

describe('withPartialNotice', () => {
  it('prepends the notice only for partial-wiki file urls', () => {
    const html = '<p>body</p>'
    expect(withPartialNotice(html, 'http://x/partial-wiki/files/a.md')).toBe(
      `<blockquote>未发布部分产物</blockquote>${html}`
    )
  })

  it('returns html unchanged for normal urls or a missing url', () => {
    const html = '<p>body</p>'
    expect(withPartialNotice(html, 'http://x/wikis/a.md')).toBe(html)
    expect(withPartialNotice(html)).toBe(html)
  })
})

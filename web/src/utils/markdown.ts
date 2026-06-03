import MarkdownIt from 'markdown-it'
import anchor from 'markdown-it-anchor'
import hljs from 'highlight.js'

export const escapeHtml = (value: string) =>
  String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')

export const extractTitleFromMarkdown = (content: string) => {
  const lines = content.split('\n')
  for (const line of lines) {
    const trimmed = line.trim()
    if (trimmed.startsWith('# ')) {
      return trimmed.slice(2).trim()
    }
  }
  return ''
}

// Markdown renderer + TOC extractor (markdown-it + markdown-it-anchor).
// Module-level singleton so the configured instance and fence rule are shared.
export const md = new MarkdownIt({
  html: false,
  linkify: true,
  typographer: true,
  highlight: (str, lang) => {
    if (lang && hljs.getLanguage(lang)) {
      try {
        return `<pre class="hljs"><code>${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`
      } catch (__) {
        return `<pre class="hljs"><code>${escapeHtml(str)}</code></pre>`
      }
    }
    return `<pre class="hljs"><code>${escapeHtml(str)}</code></pre>`
  },
}).use(anchor, {
  permalink: false,
  // keep default slugify behavior
})

type FenceRule = Exclude<typeof md.renderer.rules.fence, undefined>
type FenceParams = Parameters<FenceRule>

const builtInFence = md.renderer.rules.fence?.bind(md.renderer.rules)
const defaultFence: FenceRule = builtInFence
  ? (builtInFence as FenceRule)
  : (((
      tokens: FenceParams[0],
      idx: FenceParams[1],
      options: FenceParams[2],
      env: FenceParams[3],
      self: FenceParams[4]
    ) => self.renderToken(tokens, idx, options)) as FenceRule)

md.renderer.rules.fence = (
  tokens: FenceParams[0],
  idx: FenceParams[1],
  options: FenceParams[2],
  env: FenceParams[3],
  self: FenceParams[4]
) => {
  const token = tokens[idx]
  if (!token) {
    return defaultFence(tokens, idx, options, env, self)
  }
  const info = (token.info || '').trim()
  if (info === 'mermaid') {
    const content = token.content || ''
    const zoomIconSvg =
      '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
      '<path fill="currentColor" d="M15.5 14h-.79l-.28-.27A6.471 6.471 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79L19 20.5 20.5 19 15.5 14zm-6 0C8.01 14 6 11.99 6 9.5S8.01 5 10.5 5 15 7.01 15 9.5 12.99 14 10.5 14zm1-7h-2v2H8v2h1.5v1.5h2V11H13V9.5h-1.5V7z"/></svg>'
    return `<div class="mermaid-container"><div class="mermaid">${escapeHtml(
      content
    )}</div><button class="mermaid-zoom-btn" title="Zoom" aria-label="Zoom diagram">${zoomIconSvg}</button></div>`
  }
  return defaultFence(tokens, idx, options, env, self)
}

export const renderMarkdown = (markdown: string) => {
  const env: Record<string, unknown> = {}
  const html = md.render(markdown, env)

  // parse tokens to extract headings and their ids
  const tokens = md.parse(markdown, env)
  const headings: { level: number; title: string; id: string }[] = []
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i]
    if (!t) continue
    if (t.type === 'heading_open') {
      const level = Number(t.tag.replace('h', '')) || 1
      // try to find id in attrs
      let id = ''
      if (Array.isArray(t.attrs)) {
        const attrs = t.attrs as [string, string][]
        const idAttr = attrs.find((a) => a[0] === 'id')
        if (idAttr) id = String(idAttr[1])
      }
      // next token should be inline with content
      const inline = tokens[i + 1]
      const title = inline && inline.type === 'inline' ? String(inline.content || '') : ''
      if (id && title) headings.push({ level, title, id })
    }
  }

  return { html, headings }
}

export const withPartialNotice = (html: string, url?: string) => {
  if (!url || !url.includes('/partial-wiki/files/')) return html
  return `<blockquote>未发布部分产物</blockquote>${html}`
}

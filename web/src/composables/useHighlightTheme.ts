import { watch, type Ref } from 'vue'
import highlightLight from 'highlight.js/styles/github.css?inline'
import highlightDark from 'highlight.js/styles/atom-one-dark.css?inline'

// Swaps the highlight.js stylesheet between light/dark based on `isDarkMode`.
// Returns `updateHighlightStyle` so the caller can apply it once on mount.
export function useHighlightTheme(isDarkMode?: Ref<boolean>) {
  const updateHighlightStyle = () => {
    const styleId = 'highlight-theme-style'
    let styleEl = document.getElementById(styleId)
    if (!styleEl) {
      styleEl = document.createElement('style')
      styleEl.id = styleId
      document.head.appendChild(styleEl)
    }
    const isDark = isDarkMode?.value ?? false
    styleEl.textContent = isDark ? highlightDark : highlightLight
  }

  watch(
    () => isDarkMode?.value,
    () => {
      updateHighlightStyle()
    }
  )

  return { updateHighlightStyle }
}

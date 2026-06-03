import { ref, computed, nextTick } from 'vue'
import mermaid from 'mermaid'

// Mermaid rendering + the zoom modal (pan/zoom) for diagrams inside DocContent.
// `getContainer` returns the element that holds rendered `.mermaid` blocks.
export function useMermaidZoom(getContainer: () => HTMLElement | null) {
  const ensureMermaid = () => {
    if (typeof window === 'undefined') return false
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'strict',
      theme: 'default',
    })
    return true
  }

  const zoomModalVisible = ref(false)
  const zoomSvgHtml = ref('')
  const zoomScale = ref(1)
  const zoomTranslate = ref({ x: 0, y: 0 })
  const isDragging = ref(false)
  const dragStart = ref({ x: 0, y: 0 })
  const lastTranslate = ref({ x: 0, y: 0 })

  const openZoomModal = (html: string) => {
    zoomSvgHtml.value = html
    zoomModalVisible.value = true
    zoomScale.value = 1.5
    zoomTranslate.value = { x: 0, y: 0 }
    lastTranslate.value = { x: 0, y: 0 }
    document.body.style.overflow = 'hidden'
  }

  const closeZoomModal = () => {
    zoomModalVisible.value = false
    document.body.style.overflow = ''
  }

  const handleZoom = (e: WheelEvent) => {
    const delta = e.deltaY > 0 ? 0.9 : 1.1
    zoomScale.value = Math.max(0.1, Math.min(5, zoomScale.value * delta))
  }

  const startDrag = (e: MouseEvent) => {
    isDragging.value = true
    dragStart.value = { x: e.clientX, y: e.clientY }
    lastTranslate.value = { ...zoomTranslate.value }
  }

  const onDrag = (e: MouseEvent) => {
    if (!isDragging.value) return
    const dx = e.clientX - dragStart.value.x
    const dy = e.clientY - dragStart.value.y
    zoomTranslate.value = {
      x: lastTranslate.value.x + dx,
      y: lastTranslate.value.y + dy,
    }
  }

  const stopDrag = () => {
    isDragging.value = false
  }

  const zoomStyle = computed(() => ({
    transform: `translate(${zoomTranslate.value.x}px, ${zoomTranslate.value.y}px) scale(${zoomScale.value})`,
    transformOrigin: 'center center',
    cursor: isDragging.value ? 'grabbing' : 'grab',
  }))

  const attachZoomListeners = () => {
    const container = getContainer()
    if (!container) return
    const btns = container.querySelectorAll('.mermaid-zoom-btn')
    btns.forEach((btn) => {
      const newBtn = btn.cloneNode(true)
      if (btn.parentNode) {
        btn.parentNode.replaceChild(newBtn, btn)
        newBtn.addEventListener('click', (e) => {
          const target = e.currentTarget as HTMLElement
          const container = target.closest('.mermaid-container')
          const mermaidDiv = container?.querySelector('.mermaid')
          if (mermaidDiv) {
            openZoomModal(mermaidDiv.innerHTML)
          }
        })
      }
    })
  }

  const renderMermaidDiagrams = async () => {
    await nextTick()
    const container = getContainer()
    if (!container) return
    const nodes = container.querySelectorAll<HTMLElement>('.mermaid')
    if (!nodes.length || !ensureMermaid()) return
    try {
      await mermaid.run({ nodes })
      attachZoomListeners()
    } catch (error) {
      console.warn('Failed to render mermaid diagrams', error)
    }
  }

  return {
    zoomModalVisible,
    zoomSvgHtml,
    zoomStyle,
    closeZoomModal,
    handleZoom,
    startDrag,
    onDrag,
    stopDrag,
    renderMermaidDiagrams,
  }
}

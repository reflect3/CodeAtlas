<template>
  <button
    class="theme-toggle"
    @click="handleToggle"
    :aria-label="isDarkMode ? 'Switch to light mode' : 'Switch to dark mode'"
  >
    <i :class="isDarkMode ? 'fas fa-sun' : 'fas fa-moon'"></i>
  </button>
</template>

<script setup lang="ts">
import { inject, nextTick, type Ref } from 'vue'

interface ViewTransition {
  ready: Promise<void>
  finished: Promise<void>
}

interface DocumentWithViewTransition extends Document {
  startViewTransition?: (updateCallback: () => Promise<void> | void) => ViewTransition
}

const { isDarkMode, toggleTheme } = inject('theme') as {
  isDarkMode: Ref<boolean>
  toggleTheme: () => void
}

const handleToggle = async (event: MouseEvent) => {
  const viewTransitionDocument = document as DocumentWithViewTransition

  if (!viewTransitionDocument.startViewTransition) {
    toggleTheme()
    return
  }

  const rect = (event.currentTarget as HTMLElement).getBoundingClientRect()
  const x = rect.left + rect.width / 2
  const y = rect.top + rect.height / 2
  const endRadius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))

  const isDarkBefore = isDarkMode.value

  if (isDarkBefore) {
    document.documentElement.classList.add('theme-transition-back')
  }

  const transition = viewTransitionDocument.startViewTransition(async () => {
    toggleTheme()
    await nextTick()
  })

  try {
    await transition.ready

    const clipPath = [`circle(0px at ${x}px ${y}px)`, `circle(${endRadius}px at ${x}px ${y}px)`]

    // If was Light (false) -> Going Dark (true)
    // New view (Dark) expands
    if (!isDarkBefore) {
      document.documentElement.animate(
        {
          clipPath: clipPath,
        },
        {
          duration: 400,
          easing: 'ease-in',
          pseudoElement: '::view-transition-new(root)',
        }
      )
    } else {
      // Was Dark (true) -> Going Light (false)
      // Old view (Dark) shrinks
      document.documentElement.animate(
        {
          clipPath: clipPath.reverse(),
        },
        {
          duration: 400,
          easing: 'ease-out',
          pseudoElement: '::view-transition-old(root)',
          fill: 'forwards',
        }
      )
    }
  } finally {
    transition.finished.then(() => {
      document.documentElement.classList.remove('theme-transition-back')
    })
  }
}
</script>

<style scoped>
.theme-toggle {
  background: transparent;
  border: none;
  cursor: pointer;
  font-size: 16px;
  width: 40px;
  height: 40px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  transition:
    background 0.25s ease,
    transform 0.25s ease,
    color 0.25s ease;
  color: var(--text-color);
  box-shadow: none;
}

.theme-toggle:hover {
  background: rgba(0, 0, 0, 0.06);
  transform: scale(1.05);
}

.theme-toggle i {
  transition: transform 0.3s;
}

.theme-toggle:hover i {
  transform: scale(1.1);
}
</style>

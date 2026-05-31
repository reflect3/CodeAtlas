<template>
  <div class="top-controls">
    <ThemeToggle />
    <!-- <HomeButton /> -->
    <TaskCenterButton />
    <HistoryButton />
  </div>
</template>

<script setup lang="ts">
import ThemeToggle from './ThemeToggle.vue'
import HistoryButton from './HistoryButton.vue'
import TaskCenterButton from './TaskCenterButton.vue'
</script>

<style scoped>
.top-controls {
  position: fixed;
  top: 16px;
  right: var(--page-pad-x, 24px);
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 4px;
  background: var(--card-bg);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-pill);
  box-shadow: var(--shadow-card);
  z-index: 1000;
}
</style>

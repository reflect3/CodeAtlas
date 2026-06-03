<template>
  <div class="top-controls">
    <ThemeToggle />
    <!-- <HomeButton /> -->
    <TaskCenterButton />
    <HistoryButton />
    <button class="new-repo-button" @click="goHome" aria-label="New repo" title="New repo">
      <i class="fas fa-plus"></i>
    </button>
  </div>
</template>

<script setup lang="ts">
import { useRouter } from 'vue-router'
import ThemeToggle from './ThemeToggle.vue'
import HistoryButton from './HistoryButton.vue'
import TaskCenterButton from './TaskCenterButton.vue'

const router = useRouter()

const goHome = () => {
  router.push('/')
}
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

.new-repo-button {
  width: 40px;
  height: 40px;
  background: transparent;
  border: none;
  border-radius: 50%;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--text-color);
  box-shadow: none;
  transition:
    background 0.25s ease,
    transform 0.25s ease,
    color 0.25s ease;
}

.new-repo-button:hover {
  background: rgba(0, 0, 0, 0.06);
  transform: translateY(-1px);
}

.new-repo-button i {
  font-size: 16px;
  line-height: 1;
}
</style>

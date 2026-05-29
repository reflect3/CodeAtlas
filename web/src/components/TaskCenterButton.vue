<template>
  <button class="task-button" @click="goTasks" aria-label="Task center" title="Tasks">
    <i class="fas fa-list-check"></i>
  </button>
</template>

<script setup lang="ts">
import { useRouter } from 'vue-router'

const router = useRouter()

const goTasks = () => {
  router.push({ name: 'Tasks' })
}
</script>

<style scoped>
.task-button {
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

.task-button:hover {
  background: rgba(0, 0, 0, 0.06);
  transform: translateY(-1px);
}

.task-button i {
  font-size: 16px;
  line-height: 1;
}
</style>

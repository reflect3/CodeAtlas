<!-- TRELLIS:START -->
# Trellis Instructions

These instructions are for AI assistants working in this project.

This project is managed by Trellis. The working knowledge you need lives under `.trellis/`:

- `.trellis/workflow.md` — development phases, when to create tasks, skill routing
- `.trellis/spec/` — package- and layer-scoped coding guidelines (read before writing code in a given layer)
- `.trellis/workspace/` — per-developer journals and session traces
- `.trellis/tasks/` — active and archived tasks (PRDs, research, jsonl context)

If a Trellis command is available on your platform (e.g. `/trellis:finish-work`, `/trellis:continue`), prefer it over manual steps. Not every platform exposes every command.

If you're using Codex or another agent-capable tool, additional project-scoped helpers may live in:
- `.agents/skills/` — reusable Trellis skills
- `.codex/agents/` — optional custom subagents

Managed by Trellis. Edits outside this block are preserved; edits inside may be overwritten by a future `trellis update`.

<!-- TRELLIS:END -->

# Agent Notes

## Frontend Vue 3 Checks

- The frontend under `web/` is a Vue 3 app. Named `v-model` usage such as `v-model:mode` and `v-model:url` is valid and should not be rewritten to Vue 2 syntax.
- If the editor reports `vue/no-v-model-argument`, check ESLint/Vue parser settings first. This usually means a tool is treating the project as Vue 2.
- Vue SFC imports like `import TopControls from './TopControls.vue'` rely on the `*.vue` module declaration in `web/env.d.ts`. A `has no default export` diagnostic for a `.vue` file is usually a tooling/type-shim issue, especially if `pnpm build` passes.
- Verify frontend changes from `web/` with `pnpm build`. `pnpm lint` may still show Prettier warnings in unrelated files; distinguish warnings from blocking errors.

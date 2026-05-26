# Agent Notes

## Frontend Vue 3 Checks

- The frontend under `web/` is a Vue 3 app. Named `v-model` usage such as `v-model:mode` and `v-model:url` is valid and should not be rewritten to Vue 2 syntax.
- If the editor reports `vue/no-v-model-argument`, check ESLint/Vue parser settings first. This usually means a tool is treating the project as Vue 2.
- Vue SFC imports like `import TopControls from './TopControls.vue'` rely on the `*.vue` module declaration in `web/env.d.ts`. A `has no default export` diagnostic for a `.vue` file is usually a tooling/type-shim issue, especially if `npm run build` passes.
- Verify frontend changes from `web/` with `npm run build`. `npm run lint` may still show Prettier warnings in unrelated files; distinguish warnings from blocking errors.

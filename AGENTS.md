# AGENTS.md

## Commands

Bun is the package manager (lockfile: `bun.lock`); do not use npm/pnpm/yarn.

- `bun i`
- `bun run dev` — dev server at http://localhost:3000; never registers a service worker
- `bun run lint` — rslint; lint only, it does not typecheck
- `bun type` — typecheck (TypeScript 7; no npm script alias)

Full verification: `bun fmt --check && bun run lint && bunx tsc --noEmit && bun run build`.

## Solid 2, not Solid 1

This template uses `solid-js@2` and `@solidjs/web@2`.

- Render with `render` from `@solidjs/web` (`src/index.tsx`), not `solid-js/web`.
- Reactivity (`createSignal`, `createStore`, control flow) comes from `solid-js`; DOM/JSX and renderer APIs come from `@solidjs/web`.
- JSX types and compiler are configured via `jsxImportSource: "@solidjs/web"`; use `class`, not `className`.
- Repo-local skills live in `.agents/skills/`: use `solidjs-v2` for API guidance and `solidjs-v2-reviewer` for Solid diffs. `pwa`, `responsive-design`, `animate`, `apple-design`, and `emil-design-eng` cover the UI side.

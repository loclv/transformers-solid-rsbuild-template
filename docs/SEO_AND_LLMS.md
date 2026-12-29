# SEO, Social Metadata & `llms.txt` Guide

This document describes how search engine metadata, social share cards, structured data, crawler policies, and LLM discovery files are configured in NeuronLab.

## 1. Where Metadata Lives

| Concern                                                                                                      | File                          | Notes                                                        |
| ------------------------------------------------------------------------------------------------------------ | ----------------------------- | ------------------------------------------------------------ |
| Build-time `<html lang="en">`, `<title>`, meta tags, OpenGraph, Twitter/X, JSON-LD, favicon, `llms.txt` link | `rsbuild.config.ts`           | Generated via `html.tags` and `modifyHTML` plugin            |
| Runtime locale-synced SEO (`lang`, `title`, `description`, `og:*`, `twitter:*`, `canonical`, `hreflang`)     | `src/seo.ts`                  | Invoked by `I18nProvider` (`src/i18n/index.tsx`)             |
| Localized page titles & descriptions (`en`, `ja`, `vi`, `zh`)                                                | `src/i18n/locales/*.ts`       | Contract enforced in `src/i18n/types.ts`                     |
| OpenGraph / Twitter social preview image                                                                     | `public/og-image.jpg`         | `1376×768` JPEG; excluded from offline PWA precache          |
| LLM-friendly project overview (`llmstxt.org`)                                                                | `public/llms.txt`             | Linked from `<head>` via `rel="alternate" type="text/plain"` |
| Crawler access rules                                                                                         | `public/robots.txt`           | Allows indexing and references `/llms.txt`                   |
| PWA manifest                                                                                                 | `public/manifest.webmanifest` | Kept in sync with `rsbuild.config.ts`                        |
| HTTP content-type & cache headers                                                                            | `public/_headers`             | Sets UTF-8 `text/plain` for `/llms.txt` and `/robots.txt`    |

## 2. OpenGraph Correctness Note

Rsbuild's `html.meta` shorthand renders string entries as `<meta name="..." content="...">`. OpenGraph tags **must** use the `property` attribute (`<meta property="og:title" ...>`), so all `og:*` tags are declared via `html.tags` in `rsbuild.config.ts`.

## 3. Optional Production Origin (`SITE_URL` / `APP_URL`)

Social crawlers that do not execute JavaScript prefer absolute URLs for `og:image`, `og:url`, `canonical`, and `hreflang`. At build time, `rsbuild.config.ts` reads `process.env.SITE_URL` (falling back to `process.env.APP_URL`):

```bash
SITE_URL=https://neuronlab.example.com bun run build
```

When set, the build emits:

- Absolute `og:url`, `og:image`, `twitter:image`, and JSON-LD `url`/`image`
- `<link rel="canonical" href="https://neuronlab.example.com/">`
- `<link rel="alternate" hreflang="x-default|en|ja|vi|zh" ...>`

When unset, the build still succeeds cleanly with root-relative `/og-image.jpg`, and `src/seo.ts` dynamically populates `canonical`, `og:url`, and `hreflang` from `window.location.origin + window.location.pathname` at runtime.

## 4. Schema.org Structured Data

`rsbuild.config.ts` embeds a `WebApplication` JSON-LD block describing:

- `name`, `alternateName`, `description`
- `applicationCategory`: `EducationalApplication`
- `inLanguage`: `['en', 'ja', 'vi', 'zh']`
- `isAccessibleForFree`: `true` and free `Offer` (`$0 USD`)
- `featureList` summarizing the lab's interactive capabilities

## 5. Service Worker Interaction

In `scripts/sw.js`, precached static files (such as `/llms.txt` and `/robots.txt`) are served directly before the SPA `/index.html` navigation fallback, and any path with a non-HTML static extension (`.txt`, `.xml`, `.json`, `.webmanifest`, `.png`, `.jpg`, etc.) is excluded from navigation rewriting.

`public/og-image.jpg` is intentionally excluded from `PRECACHE_MANIFEST` in `scripts/build-sw.mjs` to keep the offline app shell fast while remaining available at `/og-image.jpg` in `dist/`.

## 6. Verification Checklist

1. Run `bun run build`.
2. Inspect `dist/index.html` for `<html lang="en">`, `property="og:*"`, `name="twitter:*"`, `application/ld+json`, and `href="/llms.txt"`.
3. Verify `dist/llms.txt`, `dist/robots.txt`, and `dist/og-image.jpg` exist.
4. Run `node --test scripts/pwa.test.mjs` to confirm manifest, offline shell, and static-file bypass behavior.

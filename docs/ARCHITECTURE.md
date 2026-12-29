# NeuronLab Architecture & Engineering Notes

This document summarizes the reactive data flow, i18n & SEO synchronization, training data input pipeline, performance optimizations, and defensive edge-case handling across NeuronLab.

## 1. Module Overview

- `src/seo.ts` — Runtime synchronizer for `<html lang>`, `<title>`, `<meta name="description">`, OpenGraph (`property="og:*"`), Twitter/X card tags, `<link rel="canonical">`, and `hreflang` alternates.
- `src/i18n/` — Pure 5-level locale resolver (`resolveLocale.ts`), strongly typed translation contract (`types.ts`), locale dictionaries (`locales/{en,ja,vi,zh}.ts`), and SolidJS 2 `I18nProvider` (`index.tsx`).
- `src/ml/` — Transformers.js `DigitNeuralNetwork` (`network.ts`), dataset sanitization, starter patterns, multi-format training data parser & JSON exporter (`dataset.ts`), fast 2D decision boundary synthesis (`decisionBoundary.ts`), reactive state controller (`createNeuronLab.ts`), and color/formatting helpers (`visuals.ts`).
- `src/components/` — Modular SolidJS 2 views (`DrawingPad`, `NetworkGraph`, `NeuronInspector`, `TrainingLab`, `ConfusionMatrix`, `DecisionBoundary`, `DatasetGallery`, `DatasetAnalytics`, `TrainingDataInput`, `LanguageSwitcher`, `Icons`, and the isolated React/Recharts bridge `LossAccuracyChart`).
- `public/` — Static assets copied verbatim to `dist/`: `manifest.webmanifest`, `icons/`, `og-image.jpg`, `favicon.png`, `llms.txt`, `robots.txt`, and `_headers`.

## 2. i18n & SEO Sync Flow

```mermaid
sequenceDiagram
	participant User
	participant Switcher as LanguageSwitcher
	participant I18n as I18nProvider
	participant Storage as localStorage['lang']
	participant SEO as syncDocumentSeo
	participant DOM as head & html[lang]

	User->>Switcher: Click 日本語 button
	Switcher->>I18n: setLocale('ja')
	I18n->>Storage: setItem('lang', 'ja')
	I18n->>SEO: syncDocumentSeo('ja', title, description)
	SEO->>DOM: Update html[lang], title, description, og:*, twitter:*, canonical, hreflang
	Note over Storage,I18n: Other tabs receive window 'storage' event and sync live
```

### Edge Cases Handled in i18n

- **Regional subtags & aliases:** `ja-JP`, `zh-Hans-CN`, `zh-TW`, `vi_VN`, `en-GB`, `jp`, `vn`, `cn` normalize deterministically to `'ja' | 'zh' | 'vi' | 'en'`.
- **Restricted storage:** `localStorage` reads/writes are wrapped in `try/catch` so private browsing or disabled storage falls back gracefully without throwing.
- **URL query vs path precedence:** `?lang=` takes precedence over `?l=`, which takes precedence over leading path segment `/ja`, while any valid saved preference in `localStorage` overrides URL parameters per the 5-level priority contract.
- **Dynamic sample names:** Starter samples translate by stable `id`, and default student sample names (`Your 0 #1`) adapt dynamically when switching languages while preserving custom labels.

## 3. Training Data Input & Import Pipeline

```mermaid
flowchart LR
	Draw[DrawingPad Canvas] --> Add[addSample]
	Text[TrainingDataInput Textarea / File] --> Parse[parseTrainingInput]
	Parse -->|JSON / 8x8 ASCII / 64-number vector| Validate[Normalize & Clamp 0..1]
	Validate --> Preview[Live 8x8 Preview]
	Validate --> Import[importSamples append / replace]
	Add --> Store[(localStorage neuronlab_01_dataset_v1)]
	Import --> Store
	Store --> Eval[net.evaluate]
```

See [`TRAINING_DATA.md`](TRAINING_DATA.md) for accepted formats, validation rules, and starter dataset details.

## 4. Drawing & Inference Performance Pipeline

```mermaid
flowchart LR
	Move[Pointer Move] --> Paint[Immediate 2D Canvas Stroke]
	Move --> RAF{rAF Scheduled?}
	RAF -->|No| Schedule[requestAnimationFrame]
	RAF -->|Yes| Coalesce[Coalesce Frame]
	Schedule --> Extract[RawImage -> 8x8 Tensor]
	Up[Pointer Up] --> Flush[Cancel rAF & Flush Immediately]
	Extract --> Forward[DigitNeuralNetwork.forward]
	Flush --> Forward
```

### Key Performance Optimizations

1. **Canvas redraw isolation (`DrawingPad.tsx`):** The external-sync effect tracks only `canvasEl` and `canvasVersion` and reads `props.pixels` inside Solid 2's untracked `apply` callback. Freehand strokes are never overwritten by 8×8 re-renders.
2. **rAF tensor batching (`DrawingPad.tsx`):** `canvasToInputTensor()` is coalesced to one extraction per animation frame during dragging and flushed immediately on `pointerup`.
3. **Zero-allocation inner loops (`network.ts` & `decisionBoundary.ts`):** `DigitNeuralNetwork.forward()` reuses pre-allocated row scratch buffers, and `computeFeatureSpaceGrid` / `computePixelPairGrid` reuse a single `Float64Array` across all 1,024 grid cells.
4. **Offscreen heatmap caching (`DecisionBoundary.tsx`):** The 32×32 probability grid and 50% contour are rendered once per weight/mode change onto an offscreen canvas; pointer hover blits the cached bitmap and redraws only markers at 60fps.
5. **Single-pass dataset aggregation (`DatasetGallery.tsx`):** Class and student counts are computed in one `createMemo` loop.
6. **Lean PWA precache (`scripts/build-sw.mjs`):** Excludes social preview binary `og-image.jpg` from the offline precache while serving precached crawler/text assets (`/llms.txt`, `/robots.txt`) directly rather than falling back to `/index.html`.

## 5. Edge-Case Safeguards

- **Empty dataset protection:** Auto-training, burst training, and step controls disable when `samples().length === 0`, and deleting the final sample immediately halts any active training timer.
- **Corrupted `localStorage` dataset:** `loadSavedDataset()` validates every record, clamps finite pixel values into `[0, 1]`, and falls back to the starter dataset if no valid samples remain.
- **Manual import validation (`dataset.ts` & `TrainingDataInput.tsx`):** Rejects empty imports, malformed JSON, invalid labels (only `0`/`1`), non-finite pixel values, and wrong dimensions; auto-normalizes `[0, 255]` vectors to `[0, 1]`; and deduplicates IDs when appending.
- **Chart.js live tooltips (`DatasetAnalytics.tsx`):** Doughnut tooltip callbacks read live count/locale references instead of stale mount-time closures.
- **Duplicate pixel-pair prevention (`DecisionBoundary.tsx`):** Selecting the same pixel index on both axes automatically swaps X and Y axes.
- **Async ONNX safety (`TrainingLab.tsx`):** Validates ink and presence of both classes before downloading the ViT model, and guards async state writes with an `onCleanup` disposal flag.

## 6. Related Guides

- [`TRAINING_DATA.md`](TRAINING_DATA.md) — Input formats, file import/export, and dataset schema.
- [`SEO_AND_LLMS.md`](SEO_AND_LLMS.md) — Metadata, OpenGraph, JSON-LD, `llms.txt`, and deployment config.

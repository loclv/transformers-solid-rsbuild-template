---
name: transformers-js
description: Implementation patterns, tensor APIs, vision pipelines, and browser performance practices for @huggingface/transformers (v4.x) in client-side TypeScript web apps.
---

# Transformers.js (`@huggingface/transformers`)

Reference target: `@huggingface/transformers@^4.4.0` running in browser SPAs (Rsbuild / Vite + SolidJS / TypeScript).

## Core capabilities

### 1. Low-level Tensors & math helpers

Use `Tensor` and built-in math primitives directly when building custom or educational neural networks in the browser without downloading external ONNX weights:

```ts
import { Tensor, cos_sim, dot, randn, softmax } from '@huggingface/transformers';

// Allocate parameters as real Float32 Tensors
const w1 = randn([6, 64]).mul_(0.35);
const b1 = new Tensor('float32', new Float32Array(6), [6]);

// Typed signature note: dot() expects number[] arguments in v4 typings
const z = dot(weightRow, inputPixels) + (b1.data as Float32Array)[0];
const probs = softmax([z0, z1]); // normalized probabilities summing to 1
const similarity = cos_sim(vecA, vecB); // [-1, 1] cosine similarity
```

**Performance rule:** Do not allocate a new `number[]` slice per neuron inside hot loops (`forward()`, training epochs). Copy tensor rows into pre-allocated scratch arrays before calling `dot()`, and read `.data as Float32Array` directly when updating weights in place.

### 2. Canvas & image preprocessing with `RawImage`

Convert HTML `<canvas>` drawings into normalized grayscale tensors:

```ts
import { RawImage, Tensor } from '@huggingface/transformers';

export function canvasToGrayscaleTensor(canvas: HTMLCanvasElement): Tensor {
	const raw = RawImage.fromCanvas(canvas).grayscale();
	// Downsample raw.data (Uint8ClampedArray) and invert if drawing dark ink on white canvas
	const pixels = new Float32Array(64);
	// ... area-average into 8x8 ...
	return new Tensor('float32', pixels, [1, 8, 8]);
}
```

**Performance rule:** On `pointermove`, paint to the 2D canvas immediately for zero-latency ink, and batch `RawImage.fromCanvas(canvas)` extraction with `requestAnimationFrame` (flushing once on `pointerup` / `pointercancel`).

### 3. Pretrained ONNX pipelines (`pipeline()`)

When loading a pretrained Hugging Face model in a browser PWA:

```ts
import { RawImage, env, pipeline, type Tensor } from '@huggingface/transformers';

env.allowLocalModels = false; // Prevent 404 fetches against local /models/ in SPAs

let cachedExtractor:
	| ((image: RawImage, options?: { pooling?: string; normalize?: boolean }) => Promise<Tensor>)
	| null = null;

export async function extractImageEmbedding(image: RawImage, onProgress?: (info: { status?: string; progress?: number }) => void) {
	if (!cachedExtractor) {
		const loaded = await pipeline('image-feature-extraction', 'Xenova/vit-base-patch16-224', {
			dtype: 'q8', // Quantized weights drastically reduce download size & RAM
			progress_callback: onProgress,
		});
		cachedExtractor = loaded as unknown as typeof cachedExtractor;
	}
	return cachedExtractor!(image, { pooling: 'mean', normalize: true });
}
```

## Browser & PWA caveats

- **Always cache pipeline instances at module scope** so repeated inferences do not re-initialize ONNX Runtime sessions or re-download weights.
- **Keep `env.allowLocalModels = false`** unless models are intentionally bundled under `public/models/`.
- **Do not precache remote Hugging Face model weights in the app-shell service worker.** Keep the PWA service worker scoped to same-origin build assets; let ONNX Runtime / browser Cache API handle model downloads on demand.
- **Validate inputs before loading a model:** check that the canvas has ink and required reference samples exist before triggering an expensive network download.
- **Guard against component unmount:** track disposal (`onCleanup`) before updating reactive state from async `progress_callback` or resolved `pipeline()` promises.
- **Handle offline / restricted networks gracefully:** wrap `pipeline()` calls in `try/catch` and surface a localized, actionable error message.

## Data flow overview

```mermaid
flowchart LR
	Canvas[HTML Canvas] --> RawImage[RawImage.fromCanvas]
	RawImage --> Gray[grayscale + 8x8 downsample]
	Gray --> Tensor[Tensor float32 1x8x8]
	Tensor --> LocalNet[Local MLP: dot + sigmoid + softmax]
	RawImage -. optional .-> ViT[ONNX Pipeline: ViT q8]
	ViT --> CosSim[cos_sim prototype match]
```

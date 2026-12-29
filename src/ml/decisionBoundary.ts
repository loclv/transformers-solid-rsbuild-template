import { GRID_SIZE, INPUT_SIZE } from './dataset';
import { HIDDEN_SIZE, type NetworkWeightsSnapshot } from './network';

export interface PixelFeatures2D {
	x: number; // Center Spine Ink [0, 1]
	y: number; // Outer Ring Ink [0, 1]
}

function buildMask(rows: string[]): Float32Array {
	const map: Record<string, number> = {
		'.': 0,
		':': 0.35,
		'+': 0.68,
		'#': 1,
	};
	const out = new Float32Array(INPUT_SIZE);
	for (let r = 0; r < GRID_SIZE; r++) {
		const row = rows[r] ?? '........';
		for (let c = 0; c < GRID_SIZE; c++) {
			out[r * GRID_SIZE + c] = map[row[c] ?? '.'] ?? 0;
		}
	}
	return out;
}

/** Canonical vertical center-spine template (dominant feature of handwritten '1'). */
export const CENTER_SPINE_MASK = buildMask([
	'...++...',
	'...##...',
	'...##...',
	'...##...',
	'...##...',
	'...##...',
	'...##...',
	'...++...',
]);

/** Canonical outer oval-ring template (dominant feature of handwritten '0'). */
export const OUTER_RING_MASK = buildMask([
	'..+##+..',
	'.+#++#+.',
	'.#+..+#.',
	'.#+..+#.',
	'.#+..+#.',
	'.#+..+#.',
	'.+#++#+.',
	'..+##+..',
]);

// Precompute weighted mask sums for normalized [0, 1] feature extraction
const CENTER_CORE_INDICES: number[] = [];
const OUTER_RING_INDICES: number[] = [];

for (let r = 0; r < GRID_SIZE; r++) {
	for (let c = 0; c < GRID_SIZE; c++) {
		const idx = r * GRID_SIZE + c;
		// Interior center spine (strictly inside the hollow of a 0)
		if ((c === 3 || c === 4) && r >= 2 && r <= 5) {
			CENTER_CORE_INDICES.push(idx);
		}
		// Side & cap ring pixels (outer wall of a 0, blank for a straight 1)
		const isSideWall = (c === 1 || c === 6) && r >= 1 && r <= 6;
		const isCornerArc =
			(c === 2 || c === 5) && (r === 0 || r === 1 || r === 6 || r === 7);
		if (isSideWall || isCornerArc) {
			OUTER_RING_INDICES.push(idx);
		}
	}
}

/**
 * Project any 8x8 digit into 2 interpretable pixel features:
 * x = Center Spine Ink [0, 1], y = Outer Ring Ink [0, 1].
 */
export function extractPixelFeatures(
	pixels: readonly number[],
): PixelFeatures2D {
	let centerSum = 0;
	for (const idx of CENTER_CORE_INDICES) {
		centerSum += pixels[idx] ?? 0;
	}
	let ringSum = 0;
	for (const idx of OUTER_RING_INDICES) {
		ringSum += pixels[idx] ?? 0;
	}

	const x = Math.min(1, Math.max(0, centerSum / CENTER_CORE_INDICES.length));
	const y = Math.min(
		1,
		Math.max(0, (ringSum / OUTER_RING_INDICES.length) * 1.35),
	);
	return { x, y };
}

/**
 * Synthesize a 64-pixel input vector from any (Center Spine, Outer Ring) coordinate.
 */
export function synthesizeFeaturePixels(
	centerStrength: number,
	ringStrength: number,
): number[] {
	const out = new Array<number>(INPUT_SIZE);
	for (let i = 0; i < INPUT_SIZE; i++) {
		const val =
			centerStrength * (CENTER_SPINE_MASK[i] ?? 0) +
			ringStrength * (OUTER_RING_MASK[i] ?? 0);
		out[i] = Math.min(1, Math.max(0, val));
	}
	return out;
}

/**
 * Synthesize a 64-pixel input vector by overriding two specific pixels on top of a base image.
 */
export function synthesizePixelPair(
	basePixels: readonly number[],
	pixelA: number,
	pixelB: number,
	valA: number,
	valB: number,
): number[] {
	const out = basePixels.slice(0, INPUT_SIZE);
	while (out.length < INPUT_SIZE) out.push(0);
	out[pixelA] = Math.min(1, Math.max(0, valA));
	out[pixelB] = Math.min(1, Math.max(0, valB));
	return out;
}

function predictProbOneWithScratch(
	weights: NetworkWeightsSnapshot,
	pixels: readonly number[],
	hiddenA: Float64Array,
): number {
	for (let h = 0; h < HIDDEN_SIZE; h++) {
		const row = weights.w1[h];
		let z = weights.b1[h] ?? 0;
		if (row) {
			for (let i = 0; i < INPUT_SIZE; i++) {
				z += (row[i] ?? 0) * (pixels[i] ?? 0);
			}
		}
		const clamped = Math.max(-30, Math.min(30, z));
		hiddenA[h] = 1 / (1 + Math.exp(-clamped));
	}

	let z0 = weights.b2[0] ?? 0;
	let z1 = weights.b2[1] ?? 0;
	const row0 = weights.w2[0];
	const row1 = weights.w2[1];
	for (let h = 0; h < HIDDEN_SIZE; h++) {
		const a = hiddenA[h] ?? 0;
		z0 += (row0?.[h] ?? 0) * a;
		z1 += (row1?.[h] ?? 0) * a;
	}

	// Numerically stable 2-class softmax -> P(1)
	const maxZ = Math.max(z0, z1);
	const e0 = Math.exp(z0 - maxZ);
	const e1 = Math.exp(z1 - maxZ);
	return e1 / (e0 + e1);
}

/**
 * Fast forward pass matching DigitNeuralNetwork.forward()
 * for real-time 2D decision boundary evaluation.
 * Returns P(Digit 1) in [0, 1].
 */
export function predictProbOneFromSnapshot(
	weights: NetworkWeightsSnapshot,
	pixels: readonly number[],
): number {
	return predictProbOneWithScratch(
		weights,
		pixels,
		new Float64Array(HIDDEN_SIZE),
	);
}

export interface DecisionGrid {
	resolution: number;
	/** Row-major grid of P(Digit 1) values where row 0 is y=1 (top) and col 0 is x=0 (left). */
	probs: Float32Array;
}

export function computeFeatureSpaceGrid(
	weights: NetworkWeightsSnapshot,
	resolution: number,
): DecisionGrid {
	const probs = new Float32Array(resolution * resolution);
	const scratch = new Array<number>(INPUT_SIZE);
	const hiddenScratch = new Float64Array(HIDDEN_SIZE);

	for (let row = 0; row < resolution; row++) {
		const y = 1 - row / (resolution - 1);
		for (let col = 0; col < resolution; col++) {
			const x = col / (resolution - 1);
			for (let i = 0; i < INPUT_SIZE; i++) {
				const v =
					x * (CENTER_SPINE_MASK[i] ?? 0) + y * (OUTER_RING_MASK[i] ?? 0);
				scratch[i] = v > 1 ? 1 : v;
			}
			probs[row * resolution + col] = predictProbOneWithScratch(
				weights,
				scratch,
				hiddenScratch,
			);
		}
	}

	return { resolution, probs };
}

export function computePixelPairGrid(
	weights: NetworkWeightsSnapshot,
	basePixels: readonly number[],
	pixelA: number,
	pixelB: number,
	resolution: number,
): DecisionGrid {
	const probs = new Float32Array(resolution * resolution);
	const scratch = basePixels.slice(0, INPUT_SIZE);
	while (scratch.length < INPUT_SIZE) scratch.push(0);
	const hiddenScratch = new Float64Array(HIDDEN_SIZE);

	for (let row = 0; row < resolution; row++) {
		const valB = 1 - row / (resolution - 1);
		scratch[pixelB] = valB;
		for (let col = 0; col < resolution; col++) {
			const valA = col / (resolution - 1);
			scratch[pixelA] = valA;
			probs[row * resolution + col] = predictProbOneWithScratch(
				weights,
				scratch,
				hiddenScratch,
			);
		}
	}

	return { resolution, probs };
}

export function formatPixelCoord(index: number): string {
	const r = Math.floor(index / GRID_SIZE) + 1;
	const c = (index % GRID_SIZE) + 1;
	return `(${r}, ${c})`;
}

import { RawImage, Tensor } from '@huggingface/transformers';

export type DigitLabel = 0 | 1;

export interface TrainingSample {
	id: string;
	label: DigitLabel;
	pixels: number[]; // length 64, values in [0, 1]
	name: string;
	source: 'starter' | 'student';
}

export const GRID_SIZE = 8;
export const INPUT_SIZE = GRID_SIZE * GRID_SIZE; // 64
const STORAGE_KEY = 'neuronlab_01_dataset_v1';

/**
 * Parse an 8x8 ASCII art pattern into a normalized 64-element float vector.
 * Characters: '.' = 0.0, ':' = 0.35, '+' = 0.65, '#' = 1.0
 */
function parsePattern(rows: string[]): number[] {
	const map: Record<string, number> = {
		'.': 0,
		':': 0.35,
		'+': 0.68,
		'#': 1,
	};
	const out: number[] = [];
	for (let r = 0; r < GRID_SIZE; r++) {
		const row = rows[r] ?? '........';
		for (let c = 0; c < GRID_SIZE; c++) {
			out.push(map[row[c] ?? '.'] ?? 0);
		}
	}
	return out;
}

export function createStarterDataset(): TrainingSample[] {
	return [
		{
			id: 'starter-0-classic',
			label: 0,
			name: 'Classic Oval 0',
			source: 'starter',
			pixels: parsePattern([
				'..+##+..',
				'.+#++#+.',
				'.#+..+#.',
				'.#+..+#.',
				'.#+..+#.',
				'.#+..+#.',
				'.+#++#+.',
				'..+##+..',
			]),
		},
		{
			id: 'starter-0-wide',
			label: 0,
			name: 'Wide Round 0',
			source: 'starter',
			pixels: parsePattern([
				'.:+##+:.',
				'+#+::+#+',
				'#+....+#',
				'#+....+#',
				'#+....+#',
				'#+....+#',
				'+#+::+#+',
				'.:+##+:.',
			]),
		},
		{
			id: 'starter-0-tall',
			label: 0,
			name: 'Narrow 0',
			source: 'starter',
			pixels: parsePattern([
				'..+##+..',
				'..#++#..',
				'.:#..#:.',
				'.:#..#:.',
				'.:#..#:.',
				'.:#..#:.',
				'..#++#..',
				'..+##+..',
			]),
		},
		{
			id: 'starter-0-tilted',
			label: 0,
			name: 'Tilted 0',
			source: 'starter',
			pixels: parsePattern([
				'...+##+.',
				'..+#++#.',
				'.+#..:#.',
				'.#+..+#.',
				'.#+..#+.',
				'.#:..#+.',
				'.#++#+..',
				'.+##+...',
			]),
		},
		{
			id: 'starter-0-small',
			label: 0,
			name: 'Compact 0',
			source: 'starter',
			pixels: parsePattern([
				'........',
				'..+##+..',
				'.+#..#+.',
				'.#+..+#.',
				'.#+..+#.',
				'.+#..#+.',
				'..+##+..',
				'........',
			]),
		},
		{
			id: 'starter-0-left',
			label: 0,
			name: 'Off-Center 0',
			source: 'starter',
			pixels: parsePattern([
				'.+##+...',
				'+#++#+..',
				'#+..+#..',
				'#+..+#..',
				'#+..+#..',
				'#+..+#..',
				'+#++#+..',
				'.+##+...',
			]),
		},
		{
			id: 'starter-1-straight',
			label: 1,
			name: 'Straight 1',
			source: 'starter',
			pixels: parsePattern([
				'...+#...',
				'...##...',
				'...##...',
				'...##...',
				'...##...',
				'...##...',
				'...##...',
				'...+#...',
			]),
		},
		{
			id: 'starter-1-serif',
			label: 1,
			name: 'Serif 1',
			source: 'starter',
			pixels: parsePattern([
				'...+#...',
				'..+##...',
				'.+:##...',
				'...##...',
				'...##...',
				'...##...',
				'..+##+..',
				'..####..',
			]),
		},
		{
			id: 'starter-1-slanted',
			label: 1,
			name: 'Slanted 1',
			source: 'starter',
			pixels: parsePattern([
				'....+#..',
				'...+##..',
				'...##:..',
				'...##...',
				'..+##...',
				'..##:...',
				'..##....',
				'.+##....',
			]),
		},
		{
			id: 'starter-1-left',
			label: 1,
			name: 'Left-Aligned 1',
			source: 'starter',
			pixels: parsePattern([
				'..+#....',
				'..##....',
				'..##....',
				'..##....',
				'..##....',
				'..##....',
				'..##....',
				'..+#....',
			]),
		},
		{
			id: 'starter-1-right',
			label: 1,
			name: 'Right-Aligned 1',
			source: 'starter',
			pixels: parsePattern([
				'....+#..',
				'....##..',
				'....##..',
				'....##..',
				'....##..',
				'....##..',
				'....##..',
				'....+#..',
			]),
		},
		{
			id: 'starter-1-hook',
			label: 1,
			name: 'Hooked 1',
			source: 'starter',
			pixels: parsePattern([
				'...##...',
				'..###...',
				'.+:##...',
				'...##...',
				'...##...',
				'...##...',
				'...##...',
				'..+##+..',
			]),
		},
	];
}

export function loadSavedDataset(): TrainingSample[] {
	try {
		const raw = localStorage.getItem(STORAGE_KEY);
		if (!raw) return createStarterDataset();
		const parsed = JSON.parse(raw) as TrainingSample[];
		if (!Array.isArray(parsed) || parsed.length === 0) {
			return createStarterDataset();
		}
		return parsed.filter(
			(item) =>
				(item.label === 0 || item.label === 1) &&
				Array.isArray(item.pixels) &&
				item.pixels.length === INPUT_SIZE,
		);
	} catch {
		return createStarterDataset();
	}
}

export function saveDataset(samples: TrainingSample[]): void {
	try {
		localStorage.setItem(STORAGE_KEY, JSON.stringify(samples));
	} catch {
		// Ignore quota errors in restricted environments
	}
}

/**
 * Convert an HTML canvas drawing into an 8x8 grayscale float32 Tensor
 * using @huggingface/transformers RawImage + Tensor pipeline.
 * Ink drawn on a white canvas is inverted so ink = 1.0 and background = 0.0.
 */
export function canvasToInputTensor(canvas: HTMLCanvasElement): {
	tensor: Tensor;
	pixels: number[];
	rawImage: RawImage;
} {
	// Read canvas via Transformers.js RawImage.fromCanvas
	const fullImage = RawImage.fromCanvas(canvas);
	const gray = fullImage.grayscale();
	const srcWidth = gray.width;
	const srcHeight = gray.height;
	const srcData = gray.data;

	// Area-average downsample to 8x8 for crisp, anti-aliased stroke fidelity
	const pixels = new Float32Array(INPUT_SIZE);
	const cellW = srcWidth / GRID_SIZE;
	const cellH = srcHeight / GRID_SIZE;

	for (let gy = 0; gy < GRID_SIZE; gy++) {
		const y0 = Math.floor(gy * cellH);
		const y1 = Math.max(y0 + 1, Math.floor((gy + 1) * cellH));
		for (let gx = 0; gx < GRID_SIZE; gx++) {
			const x0 = Math.floor(gx * cellW);
			const x1 = Math.max(x0 + 1, Math.floor((gx + 1) * cellW));
			let sum = 0;
			let count = 0;
			for (let y = y0; y < y1; y++) {
				for (let x = x0; x < x1; x++) {
					const brightness = srcData[y * srcWidth + x] / 255;
					// Invert: dark ink strokes -> high activation (1.0), white canvas -> 0.0
					sum += 1 - brightness;
					count++;
				}
			}
			const rawVal = count > 0 ? sum / count : 0;
			// Gentle contrast boost so thin hand-drawn strokes read clearly
			pixels[gy * GRID_SIZE + gx] = Math.min(1, Math.max(0, rawVal * 1.45));
		}
	}

	const tensor = new Tensor('float32', pixels, [1, GRID_SIZE, GRID_SIZE]);
	return {
		tensor,
		pixels: Array.from(pixels),
		rawImage: gray,
	};
}

/**
 * Create a Transformers.js 8x8 Tensor directly from a 64-element pixel array.
 */
export function pixelsToTensor(pixels: number[]): Tensor {
	return new Tensor('float32', Float32Array.from(pixels), [
		1,
		GRID_SIZE,
		GRID_SIZE,
	]);
}

/**
 * Render an 8x8 pixel array onto an HTML canvas for crisp visual display.
 */
export function drawPixelsToCanvas(
	canvas: HTMLCanvasElement,
	pixels: number[],
): void {
	const ctx = canvas.getContext('2d');
	if (!ctx) return;
	const { width, height } = canvas;
	ctx.fillStyle = '#ffffff';
	ctx.fillRect(0, 0, width, height);

	const cellW = width / GRID_SIZE;
	const cellH = height / GRID_SIZE;

	for (let r = 0; r < GRID_SIZE; r++) {
		for (let c = 0; c < GRID_SIZE; c++) {
			const v = Math.min(1, Math.max(0, pixels[r * GRID_SIZE + c] ?? 0));
			if (v <= 0.02) continue;
			const shade = Math.round(255 * (1 - v));
			ctx.fillStyle = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 12)})`;
			// Draw soft rounded strokes so loaded samples feel handwritten
			ctx.beginPath();
			ctx.arc(
				(c + 0.5) * cellW,
				(r + 0.5) * cellH,
				Math.max(cellW, cellH) * 0.52,
				0,
				Math.PI * 2,
			);
			ctx.fill();
		}
	}
}

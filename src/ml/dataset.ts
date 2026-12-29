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
		const parsed = JSON.parse(raw) as unknown;
		if (!Array.isArray(parsed) || parsed.length === 0) {
			return createStarterDataset();
		}
		const sanitized: TrainingSample[] = [];
		for (const item of parsed) {
			if (!item || typeof item !== 'object') continue;
			const candidate = item as Partial<TrainingSample>;
			if (candidate.label !== 0 && candidate.label !== 1) continue;
			if (
				!Array.isArray(candidate.pixels) ||
				candidate.pixels.length !== INPUT_SIZE
			) {
				continue;
			}
			const cleanPixels = candidate.pixels.map((v) =>
				typeof v === 'number' && Number.isFinite(v)
					? Math.min(1, Math.max(0, v))
					: 0,
			);
			sanitized.push({
				id:
					typeof candidate.id === 'string' && candidate.id.trim().length > 0
						? candidate.id
						: `sample-${candidate.label}-${sanitized.length}`,
				label: candidate.label,
				pixels: cleanPixels,
				name:
					typeof candidate.name === 'string' && candidate.name.trim().length > 0
						? candidate.name
						: `Sample ${candidate.label}`,
				source: candidate.source === 'student' ? 'student' : 'starter',
			});
		}
		return sanitized.length > 0 ? sanitized : createStarterDataset();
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

export type TrainingInputErrorCode =
	'empty' | 'invalidJson' | 'invalidSample' | 'invalidPixels' | 'invalidVector';

export type TrainingInputFormat = 'json' | 'ascii' | 'vector';

export type TrainingInputResult =
	| { ok: true; samples: TrainingSample[]; format: TrainingInputFormat }
	| { ok: false; code: TrainingInputErrorCode; detail?: string };

const ASCII_CHAR_MAP: Record<string, number> = {
	'.': 0,
	':': 0.35,
	'+': 0.68,
	'#': 1,
	'0': 0,
	'1': 1,
};

function normalizePixelValues(values: number[]): number[] {
	const maxVal = Math.max(0, ...values);
	const scale = maxVal > 1 && maxVal <= 255 ? 255 : 1;
	return values.map((v) => Math.min(1, Math.max(0, v / scale)));
}

function coerceLabel(raw: unknown, fallback: DigitLabel): DigitLabel | null {
	if (raw === undefined) return fallback;
	if (raw === 0 || raw === '0') return 0;
	if (raw === 1 || raw === '1') return 1;
	return null;
}

function extractPixelsArray(raw: unknown): number[] | null {
	if (!Array.isArray(raw)) return null;
	// Support either flat [64] array or nested 8x8 matrix
	const flat: unknown[] =
		raw.length === GRID_SIZE && raw.every((row) => Array.isArray(row))
			? raw.flat()
			: raw;
	if (flat.length !== INPUT_SIZE) return null;
	const nums: number[] = [];
	for (const item of flat) {
		if (typeof item !== 'number' || !Number.isFinite(item)) return null;
		nums.push(item);
	}
	return normalizePixelValues(nums);
}

/**
 * Parse custom training data entered as:
 * 1. JSON (single object or array of { label, pixels, name? } where pixels is [64] or 8x8)
 * 2. 8x8 ASCII art grid using '.', ':', '+', '#', '0', or '1'
 * 3. 64 comma- or whitespace-separated numbers in [0, 1] (or [0, 255] auto-normalized)
 */
export function parseTrainingInput(
	raw: string,
	fallbackLabel: DigitLabel,
	fallbackName?: string,
): TrainingInputResult {
	const trimmed = raw.trim();
	if (!trimmed) return { ok: false, code: 'empty' };

	const stamp = Date.now();
	const trimmedName = fallbackName?.trim() ?? '';

	// 1. JSON object or array
	if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
		let parsed: unknown;
		try {
			parsed = JSON.parse(trimmed);
		} catch (err) {
			return err instanceof Error
				? { ok: false, code: 'invalidJson', detail: err.message }
				: { ok: false, code: 'invalidJson' };
		}

		const list = Array.isArray(parsed) ? parsed : [parsed];
		if (list.length === 0) {
			return { ok: false, code: 'empty' };
		}

		const samples: TrainingSample[] = [];
		for (let i = 0; i < list.length; i++) {
			const entry = list[i];
			if (!entry || typeof entry !== 'object') {
				return { ok: false, code: 'invalidSample', detail: String(i + 1) };
			}
			const obj = entry as Record<string, unknown>;
			const label = coerceLabel(obj['label'], fallbackLabel);
			if (label === null) {
				return { ok: false, code: 'invalidSample', detail: String(i + 1) };
			}
			const pixels = extractPixelsArray(obj['pixels']);
			if (!pixels) {
				return { ok: false, code: 'invalidPixels', detail: String(i + 1) };
			}
			const rawName = obj['name'];
			const name =
				typeof rawName === 'string' && rawName.trim().length > 0
					? rawName.trim()
					: trimmedName
						? list.length === 1
							? trimmedName
							: `${trimmedName} #${i + 1}`
						: `Imported ${label} #${i + 1}`;
			const rawId = obj['id'];
			const id =
				typeof rawId === 'string' && rawId.trim().length > 0
					? rawId.trim()
					: `student-import-${label}-${stamp}-${i + 1}`;
			samples.push({
				id,
				label,
				pixels,
				name,
				source: obj['source'] === 'starter' ? 'starter' : 'student',
			});
		}
		return { ok: true, samples, format: 'json' };
	}

	// 2. 8x8 ASCII grid ('.', ':', '+', '#', '0', '1')
	const lines = trimmed
		.split(/\r?\n/)
		.map((line) => line.replace(/[\s,|]/g, ''))
		.filter((line) => line.length > 0);
	if (
		lines.length === GRID_SIZE &&
		lines.every((line) => line.length === GRID_SIZE && /^[.:+#01]+$/.test(line))
	) {
		const pixels: number[] = [];
		for (const line of lines) {
			for (const ch of line) {
				pixels.push(ASCII_CHAR_MAP[ch] ?? 0);
			}
		}
		return {
			ok: true,
			format: 'ascii',
			samples: [
				{
					id: `student-import-${fallbackLabel}-${stamp}-1`,
					label: fallbackLabel,
					pixels,
					name: trimmedName || `Imported ${fallbackLabel}`,
					source: 'student',
				},
			],
		};
	}

	// 3. 64 comma- or whitespace-separated numbers
	const tokens = trimmed.split(/[\s,;]+/).filter((tok) => tok.length > 0);
	if (tokens.length !== INPUT_SIZE) {
		return { ok: false, code: 'invalidVector', detail: String(tokens.length) };
	}
	const nums: number[] = [];
	for (const tok of tokens) {
		const val = Number(tok);
		if (!Number.isFinite(val)) {
			return { ok: false, code: 'invalidPixels', detail: tok };
		}
		nums.push(val);
	}
	return {
		ok: true,
		format: 'vector',
		samples: [
			{
				id: `student-import-${fallbackLabel}-${stamp}-1`,
				label: fallbackLabel,
				pixels: normalizePixelValues(nums),
				name: trimmedName || `Imported ${fallbackLabel}`,
				source: 'student',
			},
		],
	};
}

/** Serialize training samples to readable JSON with pixels rounded to 3 decimals. */
export function exportDatasetJson(samples: TrainingSample[]): string {
	const clean = samples.map((s) => ({
		id: s.id,
		label: s.label,
		name: s.name,
		source: s.source,
		pixels: s.pixels.map((v) => Math.round(v * 1000) / 1000),
	}));
	return JSON.stringify(clean, null, 2);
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
					const brightness = (srcData[y * srcWidth + x] ?? 255) / 255;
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

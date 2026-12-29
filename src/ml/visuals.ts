import { INPUT_SIZE } from './dataset';
import { HIDDEN_SIZE, OUTPUT_SIZE } from './network';

export const PIXEL_INDICES: readonly number[] = Array.from(
	{ length: INPUT_SIZE },
	(_, i) => i,
);

export const HIDDEN_INDICES: readonly number[] = Array.from(
	{ length: HIDDEN_SIZE },
	(_, i) => i,
);

export const OUTPUT_INDICES: readonly number[] = Array.from(
	{ length: OUTPUT_SIZE },
	(_, i) => i,
);

/** Format a signed floating-point number with an explicit + or - prefix. */
export function formatSigned(value: number, digits = 2): string {
	return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

/** Format a ratio as an integer percentage string, or an em-dash if denominator is zero. */
export function formatPercent(numerator: number, denominator: number): string {
	if (denominator === 0) return '—';
	return `${Math.round((numerator / denominator) * 100)}%`;
}

/** Dark slate ink fill for a normalized pixel activation in [0, 1]. */
export function inkShade(value: number): string {
	return `rgba(15, 23, 42, ${(0.04 + value * 0.92).toFixed(2)})`;
}

/** Semantic stroke color for a synapse weight: blue for positive (+w), red for negative (-w). */
export function weightStrokeColor(weight: number, alpha = 0.85): string {
	return weight >= 0
		? `rgba(2, 132, 199, ${alpha})`
		: `rgba(220, 38, 38, ${alpha})`;
}

/** Heatmap fill color for a weight cell normalized against the neuron's max |w|. */
export function weightHeatmapBg(weight: number, maxAbs: number): string {
	const norm = Math.min(1, Math.abs(weight) / Math.max(0.25, maxAbs));
	const alpha = 0.08 + norm * 0.86;
	return weight >= 0
		? `rgba(2, 132, 199, ${alpha.toFixed(2)})`
		: `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
}

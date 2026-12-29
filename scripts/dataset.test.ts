import { describe, expect, test } from 'bun:test';
import {
	createStarterDataset,
	exportDatasetJson,
	parseTrainingInput,
} from '../src/ml/dataset';

describe('parseTrainingInput', () => {
	test('parses an 8x8 ASCII art grid with fallback label and name', () => {
		const grid = [
			'..+##+..',
			'.+#++#+.',
			'.#+..+#.',
			'.#+..+#.',
			'.#+..+#.',
			'.#+..+#.',
			'.+#++#+.',
			'..+##+..',
		].join('\n');

		const res = parseTrainingInput(grid, 0, 'Oval Test');
		expect(res.ok).toBe(true);
		if (!res.ok) return;
		expect(res.format).toBe('ascii');
		expect(res.samples).toHaveLength(1);
		expect(res.samples[0].label).toBe(0);
		expect(res.samples[0].name).toBe('Oval Test');
		expect(res.samples[0].pixels).toHaveLength(64);
		expect(res.samples[0].pixels[0]).toBe(0);
		expect(res.samples[0].pixels[3]).toBe(1);
	});

	test('parses a 64-number vector in 0..255 and normalizes to 0..1', () => {
		const nums = Array.from({ length: 64 }, (_, i) => (i % 2 === 0 ? 0 : 255));
		const res = parseTrainingInput(nums.join(', '), 1);
		expect(res.ok).toBe(true);
		if (!res.ok) return;
		expect(res.format).toBe('vector');
		expect(res.samples[0].label).toBe(1);
		expect(res.samples[0].pixels[0]).toBe(0);
		expect(res.samples[0].pixels[1]).toBe(1);
	});

	test('parses JSON array with nested 8x8 pixel matrices', () => {
		const matrix = Array.from({ length: 8 }, () =>
			Array.from({ length: 8 }, () => 0.5),
		);
		const json = JSON.stringify([
			{ label: 1, name: 'Half Gray', pixels: matrix },
		]);
		const res = parseTrainingInput(json, 0);
		expect(res.ok).toBe(true);
		if (!res.ok) return;
		expect(res.format).toBe('json');
		expect(res.samples[0].name).toBe('Half Gray');
		expect(res.samples[0].label).toBe(1);
		expect(res.samples[0].pixels).toHaveLength(64);
		expect(res.samples[0].pixels[10]).toBe(0.5);
	});

	test('rejects invalid inputs with specific error codes', () => {
		expect(parseTrainingInput('   ', 0)).toEqual({ ok: false, code: 'empty' });
		expect(parseTrainingInput('{bad json', 0).ok).toBe(false);
		expect(parseTrainingInput('1, 2, 3', 0)).toEqual({
			ok: false,
			code: 'invalidVector',
			detail: '3',
		});
		const badLabel = parseTrainingInput(
			JSON.stringify({ label: 9, pixels: new Array(64).fill(0) }),
			0,
		);
		expect(badLabel).toEqual({
			ok: false,
			code: 'invalidSample',
			detail: '1',
		});
	});

	test('round-trips starter dataset through exportDatasetJson', () => {
		const starter = createStarterDataset();
		const exported = exportDatasetJson(starter);
		const reimported = parseTrainingInput(exported, 0);
		expect(reimported.ok).toBe(true);
		if (!reimported.ok) return;
		expect(reimported.samples).toHaveLength(starter.length);
		expect(reimported.samples[0].id).toBe(starter[0].id);
		expect(reimported.samples[0].label).toBe(starter[0].label);
	});
});

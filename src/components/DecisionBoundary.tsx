import { For, Show, createEffect, createMemo, createSignal } from 'solid-js';
import { useI18n } from '../i18n';
import type { TrainingSample } from '../ml/dataset';
import {
	computeFeatureSpaceGrid,
	computePixelPairGrid,
	extractPixelFeatures,
	formatPixelCoord,
	predictProbOneFromSnapshot,
	synthesizeFeaturePixels,
	synthesizePixelPair,
} from '../ml/decisionBoundary';
import type {
	BackpropSummary,
	NetworkWeightsSnapshot,
	SelectedNeuron,
} from '../ml/network';
import { PIXEL_INDICES, inkShade } from '../ml/visuals';
import { ArrowRightIcon, CrosshairIcon, GridIcon } from './Icons';

interface DecisionBoundaryProps {
	weights: NetworkWeightsSnapshot;
	samples: TrainingSample[];
	evaluation: BackpropSummary;
	currentPixels: number[];
	selectedNeuron: SelectedNeuron;
	epoch: number;
	onProbePixels: (pixels: number[]) => void;
}

type BoundaryMode = 'features' | 'pixels';

const GRID_RES = 32;
const CANVAS_W = 420;
const CANVAS_H = 310;
const PAD_L = 44;
const PAD_R = 16;
const PAD_T = 16;
const PAD_B = 36;
const PLOT_W = CANVAS_W - PAD_L - PAD_R;
const PLOT_H = CANVAS_H - PAD_T - PAD_B;

const PIXEL_PRESET_INDICES = [27, 35, 25, 30, 11, 51] as const;

/** Blend between Indigo (Digit 0), neutral white (50% boundary), and Emerald (Digit 1). */
function probToColor(p1: number): string {
	const dist = Math.abs(p1 - 0.5) * 2; // 0 at boundary, 1 at confident extreme
	const strength = Math.pow(dist, 0.72);
	if (p1 >= 0.5) {
		// White (#f8fafc) -> Emerald (#059669)
		const r = Math.round(248 + (5 - 248) * strength * 0.78);
		const g = Math.round(250 + (150 - 250) * strength * 0.78);
		const b = Math.round(252 + (105 - 252) * strength * 0.78);
		return `rgb(${r}, ${g}, ${b})`;
	}
	// White (#f8fafc) -> Indigo (#4338ca)
	const r = Math.round(248 + (67 - 248) * strength * 0.78);
	const g = Math.round(250 + (56 - 250) * strength * 0.78);
	const b = Math.round(252 + (202 - 252) * strength * 0.78);
	return `rgb(${r}, ${g}, ${b})`;
}

export function DecisionBoundary(props: DecisionBoundaryProps) {
	const { t } = useI18n();
	const [mode, setMode] = createSignal<BoundaryMode>('features');
	const [pixelA, setPixelA] = createSignal(27); // (4, 4) center
	const [pixelB, setPixelB] = createSignal(25); // (4, 2) left ring
	const [canvasEl, setCanvasEl] = createSignal<HTMLCanvasElement | undefined>(
		undefined,
	);
	const [probe, setProbe] = createSignal<{ x: number; y: number } | null>(null);
	const [isDragging, setIsDragging] = createSignal(false);

	// Offscreen cache for the 32x32 heatmap + 50% boundary contour so hovering stays 60fps
	let heatmapLayer: HTMLCanvasElement | null = null;

	const grid = createMemo(() => {
		if (mode() === 'features') {
			return computeFeatureSpaceGrid(props.weights, GRID_RES);
		}
		return computePixelPairGrid(
			props.weights,
			props.currentPixels,
			pixelA(),
			pixelB(),
			GRID_RES,
		);
	});

	// Rebuild offscreen heatmap bitmap only when the decision grid changes
	const cachedHeatmap = createMemo(() => {
		const gridData = grid();
		if (typeof document === 'undefined') return null;
		if (!heatmapLayer) {
			heatmapLayer = document.createElement('canvas');
		}
		const dpr = Math.min(2, window.devicePixelRatio || 1);
		const targetW = Math.round(PLOT_W * dpr);
		const targetH = Math.round(PLOT_H * dpr);
		if (heatmapLayer.width !== targetW || heatmapLayer.height !== targetH) {
			heatmapLayer.width = targetW;
			heatmapLayer.height = targetH;
		}
		const ctx = heatmapLayer.getContext('2d');
		if (!ctx) return null;

		ctx.save();
		ctx.scale(dpr, dpr);

		const res = gridData.resolution;
		const cellW = PLOT_W / res;
		const cellH = PLOT_H / res;

		for (let r = 0; r < res; r++) {
			for (let c = 0; c < res; c++) {
				const p1 = gridData.probs[r * res + c] ?? 0.5;
				ctx.fillStyle = probToColor(p1);
				ctx.fillRect(c * cellW, r * cellH, cellW + 0.6, cellH + 0.6);
			}
		}

		// Crisp 50% decision boundary contour segments where neighboring cells cross 0.5
		ctx.strokeStyle = 'rgba(15, 23, 42, 0.78)';
		ctx.lineWidth = 2;
		ctx.beginPath();
		for (let r = 0; r < res; r++) {
			for (let c = 0; c < res; c++) {
				const p = (gridData.probs[r * res + c] ?? 0.5) - 0.5;
				if (c + 1 < res) {
					const pRight = (gridData.probs[r * res + c + 1] ?? 0.5) - 0.5;
					if ((p < 0 && pRight >= 0) || (p >= 0 && pRight < 0)) {
						const x = (c + 1) * cellW;
						const y0 = r * cellH;
						ctx.moveTo(x, y0);
						ctx.lineTo(x, y0 + cellH);
					}
				}
				if (r + 1 < res) {
					const pDown = (gridData.probs[(r + 1) * res + c] ?? 0.5) - 0.5;
					if ((p < 0 && pDown >= 0) || (p >= 0 && pDown < 0)) {
						const x0 = c * cellW;
						const y = (r + 1) * cellH;
						ctx.moveTo(x0, y);
						ctx.lineTo(x0 + cellW, y);
					}
				}
			}
		}
		ctx.stroke();
		ctx.restore();
		return { canvas: heatmapLayer, version: gridData };
	});

	const samplePoints = createMemo(() => {
		const isFeatures = mode() === 'features';
		const pA = pixelA();
		const pB = pixelB();
		return props.samples.map((sample) => {
			const coords = isFeatures
				? extractPixelFeatures(sample.pixels)
				: { x: sample.pixels[pA] ?? 0, y: sample.pixels[pB] ?? 0 };
			const predicted = props.evaluation.sampleLosses[sample.id]?.predicted;
			return {
				id: sample.id,
				label: sample.label,
				x: coords.x,
				y: coords.y,
				misclassified: predicted !== undefined && predicted !== sample.label,
			};
		});
	});

	const currentPoint = createMemo(() => {
		if (mode() === 'features') {
			return extractPixelFeatures(props.currentPixels);
		}
		return {
			x: props.currentPixels[pixelA()] ?? 0,
			y: props.currentPixels[pixelB()] ?? 0,
		};
	});

	const activeCoords = createMemo(() => probe() ?? currentPoint());

	const previewPixels = createMemo(() => {
		const pt = activeCoords();
		if (mode() === 'features') {
			return synthesizeFeaturePixels(pt.x, pt.y);
		}
		return synthesizePixelPair(
			props.currentPixels,
			pixelA(),
			pixelB(),
			pt.x,
			pt.y,
		);
	});

	const previewProbOne = createMemo(() =>
		predictProbOneFromSnapshot(props.weights, previewPixels()),
	);

	// Composite cached heatmap layer, axis labels, training samples, and markers on canvas
	createEffect(
		() => ({
			el: canvasEl(),
			heatmap: cachedHeatmap(),
			points: samplePoints(),
			curr: currentPoint(),
			hovered: probe(),
			currentMode: mode(),
			pA: pixelA(),
			pB: pixelB(),
			copy: t().decisionBoundary,
		}),
		({ el, heatmap, points, curr, hovered, currentMode, pA, pB, copy }) => {
			if (!el) return;
			const ctx = el.getContext('2d');
			if (!ctx) return;

			const dpr = Math.min(2, window.devicePixelRatio || 1);
			if (el.width !== CANVAS_W * dpr || el.height !== CANVAS_H * dpr) {
				el.width = CANVAS_W * dpr;
				el.height = CANVAS_H * dpr;
			}
			ctx.save();
			ctx.scale(dpr, dpr);

			// Clear backdrop
			ctx.fillStyle = '#f8fafc';
			ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

			// Blit cached heatmap + 50% contour bitmap
			if (heatmap) {
				ctx.drawImage(heatmap.canvas, PAD_L, PAD_T, PLOT_W, PLOT_H);
			}

			// Plot border
			ctx.strokeStyle = '#cbd5e1';
			ctx.lineWidth = 1;
			ctx.strokeRect(PAD_L, PAD_T, PLOT_W, PLOT_H);

			// Axis ticks & labels
			ctx.fillStyle = '#64748b';
			ctx.font = "11px 'IBM Plex Mono', ui-monospace, monospace";
			ctx.textAlign = 'center';
			ctx.textBaseline = 'alphabetic';
			ctx.fillText('0.0', PAD_L, PAD_T + PLOT_H + 14);
			ctx.fillText('0.5', PAD_L + PLOT_W / 2, PAD_T + PLOT_H + 14);
			ctx.fillText('1.0', PAD_L + PLOT_W, PAD_T + PLOT_H + 14);

			ctx.textAlign = 'right';
			ctx.fillText('1.0', PAD_L - 6, PAD_T + 8);
			ctx.fillText('0.5', PAD_L - 6, PAD_T + PLOT_H / 2 + 4);
			ctx.fillText('0.0', PAD_L - 6, PAD_T + PLOT_H);

			ctx.fillStyle = '#334155';
			ctx.font = "600 11.5px 'DM Sans', system-ui, sans-serif";
			ctx.textAlign = 'center';
			const xAxisLabel =
				currentMode === 'features'
					? copy.xAxisFeature
					: copy.xAxisPixel(formatPixelCoord(pA));
			ctx.fillText(xAxisLabel, PAD_L + PLOT_W / 2, CANVAS_H - 6);

			ctx.save();
			ctx.translate(13, PAD_T + PLOT_H / 2);
			ctx.rotate(-Math.PI / 2);
			const yAxisLabel =
				currentMode === 'features'
					? copy.yAxisFeature
					: copy.yAxisPixel(formatPixelCoord(pB));
			ctx.fillText(yAxisLabel, 0, 0);
			ctx.restore();

			const toX = (xVal: number) => PAD_L + xVal * PLOT_W;
			const toY = (yVal: number) => PAD_T + (1 - yVal) * PLOT_H;

			// Plot training samples (circles for 0, squares for 1)
			for (const pt of points) {
				const px = toX(pt.x);
				const py = toY(pt.y);
				if (pt.label === 0) {
					ctx.beginPath();
					ctx.arc(px, py, 7.5, 0, Math.PI * 2);
					ctx.fillStyle = '#4338ca';
					ctx.fill();
					ctx.lineWidth = pt.misclassified ? 2.4 : 1.5;
					ctx.strokeStyle = pt.misclassified ? '#dc2626' : '#ffffff';
					ctx.stroke();
				} else {
					const s = 14;
					ctx.fillStyle = '#059669';
					ctx.fillRect(px - s / 2, py - s / 2, s, s);
					ctx.lineWidth = pt.misclassified ? 2.4 : 1.5;
					ctx.strokeStyle = pt.misclassified ? '#dc2626' : '#ffffff';
					ctx.strokeRect(px - s / 2, py - s / 2, s, s);
				}

				ctx.fillStyle = '#ffffff';
				ctx.font = "700 10px 'IBM Plex Mono', monospace";
				ctx.textAlign = 'center';
				ctx.textBaseline = 'middle';
				ctx.fillText(String(pt.label), px, py + 0.5);
			}

			// Plot current drawing crosshair marker
			const cx = toX(curr.x);
			const cy = toY(curr.y);
			ctx.strokeStyle = '#0f172a';
			ctx.lineWidth = 2;
			ctx.beginPath();
			ctx.arc(cx, cy, 10, 0, Math.PI * 2);
			ctx.stroke();
			ctx.beginPath();
			ctx.moveTo(cx - 14, cy);
			ctx.lineTo(cx - 6, cy);
			ctx.moveTo(cx + 6, cy);
			ctx.lineTo(cx + 14, cy);
			ctx.moveTo(cx, cy - 14);
			ctx.lineTo(cx, cy - 6);
			ctx.moveTo(cx, cy + 6);
			ctx.lineTo(cx, cy + 14);
			ctx.stroke();

			// Plot hovered probe indicator if active
			if (hovered) {
				const hx = toX(hovered.x);
				const hy = toY(hovered.y);
				ctx.beginPath();
				ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
				ctx.fillStyle = '#0284c7';
				ctx.fill();
				ctx.lineWidth = 2;
				ctx.strokeStyle = '#ffffff';
				ctx.stroke();
			}

			ctx.restore();
		},
	);

	function pointerToCoords(
		event: PointerEvent,
	): { x: number; y: number } | null {
		const el = canvasEl();
		if (!el) return null;
		const rect = el.getBoundingClientRect();
		const sx =
			((event.clientX - rect.left) / Math.max(1, rect.width)) * CANVAS_W;
		const sy =
			((event.clientY - rect.top) / Math.max(1, rect.height)) * CANVAS_H;
		const x = Math.min(1, Math.max(0, (sx - PAD_L) / PLOT_W));
		const y = Math.min(1, Math.max(0, 1 - (sy - PAD_T) / PLOT_H));
		return { x, y };
	}

	function applyProbeToPad(coords: { x: number; y: number }): void {
		const synthesized =
			mode() === 'features'
				? synthesizeFeaturePixels(coords.x, coords.y)
				: synthesizePixelPair(
						props.currentPixels,
						pixelA(),
						pixelB(),
						coords.x,
						coords.y,
					);
		props.onProbePixels(synthesized);
	}

	function handlePointerDown(event: PointerEvent): void {
		if (event.pointerType === 'mouse' && event.button !== 0) return;
		const coords = pointerToCoords(event);
		if (!coords) return;
		const el = canvasEl();
		try {
			el?.setPointerCapture(event.pointerId);
		} catch {
			// Ignore synthetic capture failures
		}
		setIsDragging(true);
		setProbe(coords);
		applyProbeToPad(coords);
	}

	function handlePointerMove(event: PointerEvent): void {
		const coords = pointerToCoords(event);
		if (!coords) return;
		setProbe(coords);
		if (isDragging()) {
			applyProbeToPad(coords);
		}
	}

	function handlePointerUp(event: PointerEvent): void {
		setIsDragging(false);
		const el = canvasEl();
		if (el && el.hasPointerCapture(event.pointerId)) {
			el.releasePointerCapture(event.pointerId);
		}
	}

	function handleSelectPixelA(next: number): void {
		if (next === pixelB()) {
			setPixelB(pixelA());
		}
		setPixelA(next);
	}

	function handleSelectPixelB(next: number): void {
		if (next === pixelA()) {
			setPixelA(pixelB());
		}
		setPixelB(next);
	}

	const predictedLabel = (): 0 | 1 => (previewProbOne() >= 0.5 ? 1 : 0);
	const confidencePct = () =>
		Math.round(
			(predictedLabel() === 1 ? previewProbOne() : 1 - previewProbOne()) * 100,
		);

	const canAdoptSelectedPixel = () => props.selectedNeuron.layer === 'input';

	const isPreset = (idx: number) =>
		(PIXEL_PRESET_INDICES as readonly number[]).includes(idx);

	return (
		<section class="panel boundary-panel" id="boundary-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">{t().decisionBoundary.title}</h2>
					<p class="panel-subtitle">{t().decisionBoundary.subtitle}</p>
				</div>

				<div
					class="tool-group"
					role="group"
					aria-label={t().decisionBoundary.modeGroupAria}
				>
					<button
						type="button"
						class={['seg-btn', { active: mode() === 'features' }]}
						aria-pressed={mode() === 'features' ? 'true' : 'false'}
						onClick={() => setMode('features')}
					>
						<GridIcon size={13} />
						<span>{t().decisionBoundary.featureSpace}</span>
					</button>
					<button
						type="button"
						class={['seg-btn', { active: mode() === 'pixels' }]}
						aria-pressed={mode() === 'pixels' ? 'true' : 'false'}
						onClick={() => setMode('pixels')}
					>
						<CrosshairIcon size={13} />
						<span>{t().decisionBoundary.pixelPair}</span>
					</button>
				</div>
			</div>

			<div class="boundary-grid">
				{/* Left: Interactive 2D Heatmap Canvas */}
				<div class="boundary-canvas-col">
					<canvas
						ref={setCanvasEl}
						class="boundary-canvas"
						aria-label={t().decisionBoundary.canvasAria}
						onPointerDown={handlePointerDown}
						onPointerMove={handlePointerMove}
						onPointerUp={handlePointerUp}
						onPointerCancel={handlePointerUp}
						onPointerLeave={() => {
							if (!isDragging()) setProbe(null);
						}}
					/>

					<div class="boundary-legend">
						<span class="legend-item">
							<span class="swatch swatch-zero" aria-hidden="true" />
							{t().decisionBoundary.legendZero}
						</span>
						<span class="legend-sep" aria-hidden="true">
							·
						</span>
						<span class="legend-item">
							<span class="swatch swatch-acc" aria-hidden="true" />
							{t().decisionBoundary.legendOne}
						</span>
						<span class="legend-sep" aria-hidden="true">
							·
						</span>
						<span class="legend-item">
							<span class="swatch swatch-line" aria-hidden="true" />
							{t().decisionBoundary.legendBoundary}
						</span>
					</div>
				</div>

				{/* Right: Live Synthetic Probe Preview + Controls + Explanation */}
				<div class="boundary-side-col">
					<div class="probe-card">
						<div class="mini-label-row">
							<span class="section-kicker">
								{probe()
									? t().decisionBoundary.hoveredProbeTitle
									: t().decisionBoundary.currentLocationTitle}
							</span>
							<span class="mono-meta">
								{props.epoch === 0
									? t().decisionBoundary.untrained
									: t().decisionBoundary.epochTag(props.epoch)}
							</span>
						</div>

						<div class="probe-preview-row">
							<div
								class="probe-grid-8"
								aria-label={t().decisionBoundary.probeGridAria}
							>
								<For each={PIXEL_INDICES}>
									{(idx) => (
										<span
											class="thumb-cell"
											style={{
												background: inkShade(previewPixels()[idx] ?? 0),
											}}
										/>
									)}
								</For>
							</div>

							<div class="probe-stats">
								<div class="formula-row">
									<span>
										{mode() === 'features'
											? t().decisionBoundary.centerSpineAxis
											: t().decisionBoundary.pixelALabel(
													formatPixelCoord(pixelA()),
												)}
									</span>
									<span class="mono-val">{activeCoords().x.toFixed(2)}</span>
								</div>
								<div class="formula-row">
									<span>
										{mode() === 'features'
											? t().decisionBoundary.outerRingAxis
											: t().decisionBoundary.pixelBLabel(
													formatPixelCoord(pixelB()),
												)}
									</span>
									<span class="mono-val">{activeCoords().y.toFixed(2)}</span>
								</div>
								<div class="formula-row total-row">
									<span>{t().decisionBoundary.classification}</span>
									<span
										class={[
											'mono-val',
											predictedLabel() === 0 ? 'zero-text' : 'one-text',
										]}
									>
										{t().decisionBoundary.digitWithConf(
											predictedLabel(),
											confidencePct(),
										)}
									</span>
								</div>
								<div class="formula-row">
									<span>P(0) / P(1)</span>
									<span class="mono-meta">
										{Math.round((1 - previewProbOne()) * 100)}% /{' '}
										{Math.round(previewProbOne() * 100)}%
									</span>
								</div>
							</div>
						</div>
					</div>

					<Show when={mode() === 'pixels'}>
						<div class="divider" />
						<div class="pixel-pair-controls">
							<span class="section-kicker">
								{t().decisionBoundary.sweepTitle}
							</span>
							<div class="pair-select-row">
								<label class="pair-select-field">
									<span class="mini-label">
										{t().decisionBoundary.xAxisSelectLabel}
									</span>
									<select
										class="lab-select"
										value={pixelA()}
										onChange={(e) =>
											handleSelectPixelA(Number(e.currentTarget.value))
										}
									>
										<Show when={!isPreset(pixelA())}>
											<option value={pixelA()}>
												{t().decisionBoundary.customPixel(
													formatPixelCoord(pixelA()),
												)}
											</option>
										</Show>
										<For each={PIXEL_PRESET_INDICES}>
											{(idx) => (
												<option value={idx}>
													{t().decisionBoundary.pixelPresets[idx]}
												</option>
											)}
										</For>
									</select>
								</label>

								<label class="pair-select-field">
									<span class="mini-label">
										{t().decisionBoundary.yAxisSelectLabel}
									</span>
									<select
										class="lab-select"
										value={pixelB()}
										onChange={(e) =>
											handleSelectPixelB(Number(e.currentTarget.value))
										}
									>
										<Show when={!isPreset(pixelB())}>
											<option value={pixelB()}>
												{t().decisionBoundary.customPixel(
													formatPixelCoord(pixelB()),
												)}
											</option>
										</Show>
										<For each={PIXEL_PRESET_INDICES}>
											{(idx) => (
												<option value={idx}>
													{t().decisionBoundary.pixelPresets[idx]}
												</option>
											)}
										</For>
									</select>
								</label>
							</div>
							<Show when={canAdoptSelectedPixel()}>
								<button
									type="button"
									class="btn-link"
									onClick={() => {
										if (props.selectedNeuron.layer === 'input') {
											handleSelectPixelA(props.selectedNeuron.index);
										}
									}}
								>
									<span>
										{t().decisionBoundary.setXToInspected(
											formatPixelCoord(props.selectedNeuron.index),
										)}
									</span>
									<ArrowRightIcon size={13} />
								</button>
							</Show>
						</div>
					</Show>

					<div class="divider" />

					<div class="boundary-explainer">
						<span class="section-kicker">
							{t().decisionBoundary.howToReadTitle}
						</span>
						<p class="helper-caption">
							{mode() === 'features'
								? t().decisionBoundary.featureExplainer
								: t().decisionBoundary.pixelExplainer}
						</p>
					</div>
				</div>
			</div>
		</section>
	);
}

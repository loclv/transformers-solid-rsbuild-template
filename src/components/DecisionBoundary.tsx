import { For, Show, createEffect, createMemo, createSignal } from 'solid-js';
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

const PIXEL_PRESETS = [
	{ index: 27, label: 'Center (4, 4)' },
	{ index: 35, label: 'Lower Center (5, 4)' },
	{ index: 25, label: 'Left Wall (4, 2)' },
	{ index: 30, label: 'Right Wall (4, 7)' },
	{ index: 11, label: 'Top Arch (2, 4)' },
	{ index: 51, label: 'Bottom Arch (7, 4)' },
] as const;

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
	const [mode, setMode] = createSignal<BoundaryMode>('features');
	const [pixelA, setPixelA] = createSignal(27); // (4, 4) center
	const [pixelB, setPixelB] = createSignal(25); // (4, 2) left ring
	const [canvasEl, setCanvasEl] = createSignal<HTMLCanvasElement | undefined>(
		undefined,
	);
	const [probe, setProbe] = createSignal<{ x: number; y: number } | null>(null);
	const [isDragging, setIsDragging] = createSignal(false);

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

	// Draw heatmap, 50% boundary contour, training samples, and markers on canvas
	createEffect(
		() => ({
			el: canvasEl(),
			gridData: grid(),
			points: samplePoints(),
			curr: currentPoint(),
			hovered: probe(),
			currentMode: mode(),
			pA: pixelA(),
			pB: pixelB(),
		}),
		({ el, gridData, points, curr, hovered, currentMode, pA, pB }) => {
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

			// Draw 2D probability heatmap cells
			const res = gridData.resolution;
			const cellW = PLOT_W / res;
			const cellH = PLOT_H / res;

			for (let r = 0; r < res; r++) {
				for (let c = 0; c < res; c++) {
					const p1 = gridData.probs[r * res + c];
					ctx.fillStyle = probToColor(p1);
					ctx.fillRect(
						PAD_L + c * cellW,
						PAD_T + r * cellH,
						cellW + 0.6,
						cellH + 0.6,
					);
				}
			}

			// Draw crisp 50% decision boundary contour segments where neighboring cells cross 0.5
			ctx.strokeStyle = 'rgba(15, 23, 42, 0.78)';
			ctx.lineWidth = 2;
			ctx.beginPath();
			for (let r = 0; r < res; r++) {
				for (let c = 0; c < res; c++) {
					const p = gridData.probs[r * res + c] - 0.5;
					if (c + 1 < res) {
						const pRight = gridData.probs[r * res + c + 1] - 0.5;
						if ((p < 0 && pRight >= 0) || (p >= 0 && pRight < 0)) {
							const x = PAD_L + (c + 1) * cellW;
							const y0 = PAD_T + r * cellH;
							ctx.moveTo(x, y0);
							ctx.lineTo(x, y0 + cellH);
						}
					}
					if (r + 1 < res) {
						const pDown = gridData.probs[(r + 1) * res + c] - 0.5;
						if ((p < 0 && pDown >= 0) || (p >= 0 && pDown < 0)) {
							const x0 = PAD_L + c * cellW;
							const y = PAD_T + (r + 1) * cellH;
							ctx.moveTo(x0, y);
							ctx.lineTo(x0 + cellW, y);
						}
					}
				}
			}
			ctx.stroke();

			// Plot border & subtle inner gridlines
			ctx.strokeStyle = '#cbd5e1';
			ctx.lineWidth = 1;
			ctx.strokeRect(PAD_L, PAD_T, PLOT_W, PLOT_H);

			// Axis ticks & labels
			ctx.fillStyle = '#64748b';
			ctx.font = "11px 'IBM Plex Mono', ui-monospace, monospace";
			ctx.textAlign = 'center';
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
					? 'Center Spine Ink (typical of 1) →'
					: `Pixel A ${formatPixelCoord(pA)} brightness →`;
			ctx.fillText(xAxisLabel, PAD_L + PLOT_W / 2, CANVAS_H - 6);

			ctx.save();
			ctx.translate(13, PAD_T + PLOT_H / 2);
			ctx.rotate(-Math.PI / 2);
			const yAxisLabel =
				currentMode === 'features'
					? 'Outer Ring Ink (typical of 0) →'
					: `Pixel B ${formatPixelCoord(pB)} →`;
			ctx.fillText(yAxisLabel, 0, 0);
			ctx.restore();

			const toX = (xVal: number) => PAD_L + xVal * PLOT_W;
			const toY = (yVal: number) => PAD_T + (1 - yVal) * PLOT_H;

			// Plot training samples (circles for 0, rounded squares for 1)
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
		const coords = pointerToCoords(event);
		if (!coords) return;
		const el = canvasEl();
		el?.setPointerCapture(event.pointerId);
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

	const predictedLabel = () => (previewProbOne() >= 0.5 ? 1 : 0);
	const confidencePct = () =>
		Math.round(
			(predictedLabel() === 1 ? previewProbOne() : 1 - previewProbOne()) * 100,
		);

	const canAdoptSelectedPixel = () => props.selectedNeuron.layer === 'input';

	return (
		<section class="panel boundary-panel" id="boundary-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">2D Decision Boundary Heatmap</h2>
					<p class="panel-subtitle">
						See how the network divides the 2D feature plane into Digit 0 and
						Digit 1 regions — click or drag anywhere on the map to synthesize
						that pixel combination live
					</p>
				</div>

				<div
					class="tool-group"
					role="group"
					aria-label="Decision boundary projection mode"
				>
					<button
						type="button"
						class={['seg-btn', { active: mode() === 'features' }]}
						aria-pressed={mode() === 'features' ? 'true' : 'false'}
						onClick={() => setMode('features')}
					>
						Feature Space
					</button>
					<button
						type="button"
						class={['seg-btn', { active: mode() === 'pixels' }]}
						aria-pressed={mode() === 'pixels' ? 'true' : 'false'}
						onClick={() => setMode('pixels')}
					>
						Pixel Pair
					</button>
				</div>
			</div>

			<div class="boundary-grid">
				{/* Left: Interactive 2D Heatmap Canvas */}
				<div class="boundary-canvas-col">
					<canvas
						ref={setCanvasEl}
						class="boundary-canvas"
						aria-label="Interactive 2D neural network decision boundary heatmap. Click or drag to test feature combinations."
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
							Digit 0 region (○ = training 0)
						</span>
						<span class="legend-sep" aria-hidden="true">
							·
						</span>
						<span class="legend-item">
							<span class="swatch swatch-acc" aria-hidden="true" />
							Digit 1 region (■ = training 1)
						</span>
						<span class="legend-sep" aria-hidden="true">
							·
						</span>
						<span class="legend-item">
							<span class="swatch swatch-line" aria-hidden="true" />
							50% decision boundary (⌖ = your drawing)
						</span>
					</div>
				</div>

				{/* Right: Live Synthetic Probe Preview + Controls + Explanation */}
				<div class="boundary-side-col">
					<div class="probe-card">
						<div class="mini-label-row">
							<span class="section-kicker">
								{probe() ? 'Hovered Probe Point' : 'Current Drawing Location'}
							</span>
							<span class="mono-meta">
								{props.epoch === 0 ? 'Untrained' : `Epoch ${props.epoch}`}
							</span>
						</div>

						<div class="probe-preview-row">
							<div
								class="probe-grid-8"
								aria-label="8 by 8 synthesized pixel grid at probed coordinates"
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
											? 'Center Spine (x)'
											: `Pixel A ${formatPixelCoord(pixelA())}`}
									</span>
									<span class="mono-val">{activeCoords().x.toFixed(2)}</span>
								</div>
								<div class="formula-row">
									<span>
										{mode() === 'features'
											? 'Outer Ring (y)'
											: `Pixel B ${formatPixelCoord(pixelB())}`}
									</span>
									<span class="mono-val">{activeCoords().y.toFixed(2)}</span>
								</div>
								<div class="formula-row total-row">
									<span>Classification</span>
									<span
										class={[
											'mono-val',
											predictedLabel() === 0 ? 'zero-text' : 'one-text',
										]}
									>
										Digit {predictedLabel()} ({confidencePct()}%)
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
								Choose 2 Pixels to Sweep (0.0 → 1.0)
							</span>
							<div class="pair-select-row">
								<label class="pair-select-field">
									<span class="mini-label">X-Axis Pixel A</span>
									<select
										class="lab-select"
										value={pixelA()}
										onChange={(e) => setPixelA(Number(e.currentTarget.value))}
									>
										<Show
											when={!PIXEL_PRESETS.some((p) => p.index === pixelA())}
										>
											<option value={pixelA()}>
												Custom {formatPixelCoord(pixelA())}
											</option>
										</Show>
										<For each={PIXEL_PRESETS}>
											{(p) => <option value={p.index}>{p.label}</option>}
										</For>
									</select>
								</label>

								<label class="pair-select-field">
									<span class="mini-label">Y-Axis Pixel B</span>
									<select
										class="lab-select"
										value={pixelB()}
										onChange={(e) => setPixelB(Number(e.currentTarget.value))}
									>
										<For each={PIXEL_PRESETS}>
											{(p) => <option value={p.index}>{p.label}</option>}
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
											setPixelA(props.selectedNeuron.index);
										}
									}}
								>
									Set X-Axis to inspected pixel{' '}
									{formatPixelCoord(props.selectedNeuron.index)} →
								</button>
							</Show>
						</div>
					</Show>

					<div class="divider" />

					<div class="boundary-explainer">
						<span class="section-kicker">How to Read This Map</span>
						<p class="helper-caption">
							{mode() === 'features'
								? 'Each point combines Center Spine ink (x) and Outer Ring ink (y) into a real 8×8 tensor passed through all 6 hidden neurons. The dark contour marks where P(0) = P(1) = 50%. Watch this curve bend between the 0 cluster (top-left) and 1 cluster (bottom-right) as you train!'
								: 'Sweeps the brightness of two individual pixels on top of your current drawing. Steep color shifts mean those two pixels carry strong weights in the hidden layer.'}
						</p>
					</div>
				</div>
			</div>
		</section>
	);
}

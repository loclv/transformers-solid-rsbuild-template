import { For, Show, createEffect, createSignal, onCleanup } from 'solid-js';
import {
	GRID_SIZE,
	canvasToInputTensor,
	drawPixelsToCanvas,
	type DigitLabel,
} from '../ml/dataset';
import type {
	ForwardTrace,
	SelectedNeuron,
	SimilarExample,
} from '../ml/network';
import { inkShade } from '../ml/visuals';

interface DrawingPadProps {
	pixels: number[];
	canvasVersion: number;
	trace: ForwardTrace;
	closestExamples: SimilarExample[];
	selectedNeuron: SelectedNeuron;
	epoch: number;
	sampleCounts: { zeros: number; ones: number };
	onPixelsChange: (pixels: number[]) => void;
	onAddSample: (label: DigitLabel) => void;
	onLoadPreset: (label: DigitLabel) => void;
	onClear: () => void;
	onSelectNeuron: (neuron: SelectedNeuron) => void;
	onLoadSamplePixels: (pixels: number[]) => void;
}

const CANVAS_PX = 192;

export function DrawingPad(props: DrawingPadProps) {
	const [canvasEl, setCanvasEl] = createSignal<HTMLCanvasElement | undefined>(
		undefined,
	);
	const [isDrawing, setIsDrawing] = createSignal(false);
	const [tool, setTool] = createSignal<'pen' | 'eraser'>('pen');
	const [addedNotice, setAddedNotice] = createSignal<string | null>(null);

	let lastPoint: { x: number; y: number } | null = null;
	let noticeTimer: number | undefined;

	onCleanup(() => {
		window.clearTimeout(noticeTimer);
	});

	// Sync canvas whenever an external sample or clear triggers canvasVersion change
	createEffect(
		() => ({
			el: canvasEl(),
			version: props.canvasVersion,
			pixels: props.pixels,
		}),
		({ el, pixels }) => {
			if (!el) return;
			drawPixelsToCanvas(el, pixels);
		},
	);

	function getCanvasCoords(event: PointerEvent): { x: number; y: number } {
		const el = canvasEl();
		if (!el) return { x: 0, y: 0 };
		const rect = el.getBoundingClientRect();
		const scaleX = CANVAS_PX / Math.max(1, rect.width);
		const scaleY = CANVAS_PX / Math.max(1, rect.height);
		return {
			x: (event.clientX - rect.left) * scaleX,
			y: (event.clientY - rect.top) * scaleY,
		};
	}

	function strokeTo(point: { x: number; y: number }, isStart: boolean): void {
		const el = canvasEl();
		if (!el) return;
		const ctx = el.getContext('2d');
		if (!ctx) return;

		ctx.lineCap = 'round';
		ctx.lineJoin = 'round';
		ctx.strokeStyle = tool() === 'pen' ? '#0f172a' : '#ffffff';
		ctx.lineWidth = tool() === 'pen' ? 19 : 26;

		ctx.beginPath();
		if (isStart || !lastPoint) {
			ctx.moveTo(point.x, point.y);
			ctx.lineTo(point.x + 0.1, point.y + 0.1);
		} else {
			ctx.moveTo(lastPoint.x, lastPoint.y);
			ctx.lineTo(point.x, point.y);
		}
		ctx.stroke();
		lastPoint = point;

		// Run canvas through Transformers.js RawImage -> 8x8 Tensor
		const { pixels } = canvasToInputTensor(el);
		props.onPixelsChange(pixels);
	}

	function handlePointerDown(event: PointerEvent): void {
		const el = canvasEl();
		if (!el) return;
		el.setPointerCapture(event.pointerId);
		setIsDrawing(true);
		lastPoint = null;
		strokeTo(getCanvasCoords(event), true);
	}

	function handlePointerMove(event: PointerEvent): void {
		if (!isDrawing()) return;
		strokeTo(getCanvasCoords(event), false);
	}

	function handlePointerUp(event: PointerEvent): void {
		if (!isDrawing()) return;
		setIsDrawing(false);
		lastPoint = null;
		const el = canvasEl();
		if (el && el.hasPointerCapture(event.pointerId)) {
			el.releasePointerCapture(event.pointerId);
		}
	}

	function handleSave(label: DigitLabel): void {
		const hasInk = props.pixels.some((p) => p > 0.08);
		if (!hasInk) {
			setAddedNotice('Draw a digit on the pad first.');
			window.clearTimeout(noticeTimer);
			noticeTimer = window.setTimeout(() => setAddedNotice(null), 2200);
			return;
		}
		props.onAddSample(label);
		setAddedNotice(`Added to training data as "${label}".`);
		window.clearTimeout(noticeTimer);
		noticeTimer = window.setTimeout(() => setAddedNotice(null), 2200);
	}

	const hasInk = () => props.pixels.some((p) => p > 0.06);
	const prob0Pct = () => Math.round(props.trace.probs[0] * 100);
	const prob1Pct = () => Math.round(props.trace.probs[1] * 100);

	return (
		<section class="panel drawing-panel" id="draw-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">Draw a 0 or 1</h2>
					<p class="panel-subtitle">
						Sketch on the pad or load a sample — converted live via{' '}
						<code class="mono-inline">RawImage → Tensor [1, 8, 8]</code>
					</p>
				</div>
				<div class="tool-group" role="group" aria-label="Drawing tool">
					<button
						type="button"
						class={['seg-btn', { active: tool() === 'pen' }]}
						aria-pressed={tool() === 'pen' ? 'true' : 'false'}
						onClick={() => setTool('pen')}
					>
						Pen
					</button>
					<button
						type="button"
						class={['seg-btn', { active: tool() === 'eraser' }]}
						aria-pressed={tool() === 'eraser' ? 'true' : 'false'}
						onClick={() => setTool('eraser')}
					>
						Eraser
					</button>
				</div>
			</div>

			<div class="canvas-stage">
				<div class="canvas-column">
					<div class="canvas-frame">
						<canvas
							ref={setCanvasEl}
							width={CANVAS_PX}
							height={CANVAS_PX}
							class="draw-canvas"
							aria-label="Handwritten digit drawing pad"
							onPointerDown={handlePointerDown}
							onPointerMove={handlePointerMove}
							onPointerUp={handlePointerUp}
							onPointerCancel={handlePointerUp}
						/>
						<Show when={!hasInk()}>
							<div class="canvas-hint" aria-hidden="true">
								Draw 0 or 1 here
							</div>
						</Show>
					</div>

					<div class="canvas-quick-actions">
						<button
							type="button"
							class="btn-secondary"
							onClick={() => props.onLoadPreset(0)}
						>
							Sample 0
						</button>
						<button
							type="button"
							class="btn-secondary"
							onClick={() => props.onLoadPreset(1)}
						>
							Sample 1
						</button>
						<button
							type="button"
							class="btn-ghost"
							onClick={() => props.onClear()}
						>
							Clear
						</button>
					</div>
				</div>

				<div class="tensor-preview-col">
					<div class="mini-label-row">
						<span class="mini-label">8×8 Input Tensor</span>
						<span class="mono-meta">64 neurons</span>
					</div>
					<div
						class="pixel-grid-8"
						role="grid"
						aria-label="8 by 8 input tensor pixels"
					>
						<For each={props.pixels} keyed={false}>
							{(val, idx) => {
								const isSelected = () =>
									props.selectedNeuron.layer === 'input' &&
									props.selectedNeuron.index === idx;
								const row = Math.floor(idx / GRID_SIZE);
								const col = idx % GRID_SIZE;
								return (
									<button
										type="button"
										class={['pixel-cell', { selected: isSelected() }]}
										style={{
											background: inkShade(val()),
										}}
										title={`Input x[${row},${col}] = ${val().toFixed(2)} — click to inspect`}
										aria-label={`Input pixel row ${row + 1} column ${col + 1}, value ${val().toFixed(2)}`}
										onClick={() =>
											props.onSelectNeuron({ layer: 'input', index: idx })
										}
									/>
								);
							}}
						</For>
					</div>
					<p class="helper-caption">
						Click any pixel cell to inspect its input value and weights.
					</p>
				</div>
			</div>

			<div class="divider" />

			<div class="prediction-box">
				<div class="prediction-head">
					<span class="section-kicker">Live Network Prediction</span>
					<span class="mono-meta">
						{props.epoch === 0 ? 'Untrained weights' : `Epoch ${props.epoch}`}
					</span>
				</div>

				<Show
					when={hasInk()}
					fallback={
						<p class="empty-prediction">
							Draw a 0 or 1 above (or click Sample 0 / Sample 1) to watch
							signals flow through every neuron.
						</p>
					}
				>
					<div class="prediction-result-row">
						<div
							class={[
								'predicted-digit-badge',
								props.trace.predicted === 0 ? 'digit-zero' : 'digit-one',
							]}
						>
							{props.trace.predicted}
						</div>
						<div class="prediction-bars">
							<div class="prob-row">
								<div class="prob-labels">
									<span class="prob-name">
										Digit 0{' '}
										<Show when={props.trace.predicted === 0}>
											<span class="winner-text">· Predicted</span>
										</Show>
									</span>
									<span class="mono-val">{prob0Pct()}%</span>
								</div>
								<div class="prob-track">
									<div
										class="prob-fill zero-fill"
										style={{ width: `${prob0Pct()}%` }}
									/>
								</div>
							</div>

							<div class="prob-row">
								<div class="prob-labels">
									<span class="prob-name">
										Digit 1{' '}
										<Show when={props.trace.predicted === 1}>
											<span class="winner-text">· Predicted</span>
										</Show>
									</span>
									<span class="mono-val">{prob1Pct()}%</span>
								</div>
								<div class="prob-track">
									<div
										class="prob-fill one-fill"
										style={{ width: `${prob1Pct()}%` }}
									/>
								</div>
							</div>
						</div>
					</div>
				</Show>
			</div>

			<div class="divider" />

			<div class="add-data-box">
				<div class="prediction-head">
					<span class="section-kicker">Teach the Network (Add Data)</span>
					<span class="mono-meta">
						{props.sampleCounts.zeros} zeros · {props.sampleCounts.ones} ones
					</span>
				</div>
				<div class="add-data-actions">
					<button
						type="button"
						class="btn-add-zero"
						onClick={() => handleSave(0)}
					>
						Add Drawing as "0"
					</button>
					<button
						type="button"
						class="btn-add-one"
						onClick={() => handleSave(1)}
					>
						Add Drawing as "1"
					</button>
				</div>
				<Show when={addedNotice()}>
					{(msg) => <p class="save-feedback">{msg()}</p>}
				</Show>
			</div>

			<Show when={props.closestExamples.length > 0}>
				<div class="divider" />
				<div class="similar-box">
					<div class="prediction-head">
						<span class="section-kicker">Closest Training Examples</span>
						<span class="mono-meta">cos_sim()</span>
					</div>
					<div class="similar-list">
						<For each={props.closestExamples}>
							{(item) => (
								<button
									type="button"
									class="similar-item"
									onClick={() => props.onLoadSamplePixels(item.sample.pixels)}
									title="Click to load this example onto the canvas"
								>
									<span class="similar-name">
										Label {item.sample.label} · {item.sample.name}
									</span>
									<span class="mono-val">
										{Math.round(Math.max(0, item.similarity) * 100)}% match
									</span>
								</button>
							)}
						</For>
					</div>
				</div>
			</Show>
		</section>
	);
}

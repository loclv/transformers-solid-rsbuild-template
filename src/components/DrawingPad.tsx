import {
	For,
	Show,
	createEffect,
	createSignal,
	onCleanup,
	untrack,
} from 'solid-js';
import { useI18n } from '../i18n';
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
import {
	EraserIcon,
	PenIcon,
	PlusCircleIcon,
	SparklesIcon,
	TrashIcon,
} from './Icons';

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

type SaveNotice =
	{ kind: 'drawFirst' } | { kind: 'added'; digit: DigitLabel } | null;

const CANVAS_PX = 192;

export function DrawingPad(props: DrawingPadProps) {
	const { t, localizeSampleName } = useI18n();
	const [canvasEl, setCanvasEl] = createSignal<HTMLCanvasElement | undefined>(
		undefined,
	);
	const [isDrawing, setIsDrawing] = createSignal(false);
	const [tool, setTool] = createSignal<'pen' | 'eraser'>('pen');
	const [addedNotice, setAddedNotice] = createSignal<SaveNotice>(null);

	let lastPoint: { x: number; y: number } | null = null;
	let noticeTimer: number | undefined;
	let extractRaf: number | undefined;

	function flushTensorExtraction(): void {
		if (extractRaf !== undefined) {
			window.cancelAnimationFrame(extractRaf);
			extractRaf = undefined;
		}
		const el = canvasEl();
		if (!el) return;
		const { pixels } = canvasToInputTensor(el);
		props.onPixelsChange(pixels);
	}

	function scheduleTensorExtraction(): void {
		if (extractRaf !== undefined) return;
		extractRaf = window.requestAnimationFrame(() => {
			extractRaf = undefined;
			const el = canvasEl();
			if (!el) return;
			const { pixels } = canvasToInputTensor(el);
			props.onPixelsChange(pixels);
		});
	}

	onCleanup(() => {
		window.clearTimeout(noticeTimer);
		if (extractRaf !== undefined) {
			window.cancelAnimationFrame(extractRaf);
			extractRaf = undefined;
		}
	});

	// Sync canvas ONLY when an external sample load or clear increments canvasVersion.
	// Reading props.pixels inside the untracked apply callback avoids overwriting
	// smooth freehand strokes with 8x8 circles on every pointer move.
	createEffect(
		() => ({
			el: canvasEl(),
			version: props.canvasVersion,
		}),
		({ el }) => {
			if (!el) return;
			drawPixelsToCanvas(
				el,
				untrack(() => props.pixels),
			);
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

		// Batch Transformers.js RawImage -> 8x8 Tensor extraction to animation frames
		scheduleTensorExtraction();
	}

	function handlePointerDown(event: PointerEvent): void {
		if (event.pointerType === 'mouse' && event.button !== 0) return;
		const el = canvasEl();
		if (!el) return;
		try {
			el.setPointerCapture(event.pointerId);
		} catch {
			// Ignore capture errors on synthetic pointer events
		}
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
		flushTensorExtraction();
		const el = canvasEl();
		if (el && el.hasPointerCapture(event.pointerId)) {
			el.releasePointerCapture(event.pointerId);
		}
	}

	function handleSave(label: DigitLabel): void {
		const hasInk = props.pixels.some((p) => p > 0.08);
		if (!hasInk) {
			setAddedNotice({ kind: 'drawFirst' });
			window.clearTimeout(noticeTimer);
			noticeTimer = window.setTimeout(() => setAddedNotice(null), 2200);
			return;
		}
		props.onAddSample(label);
		setAddedNotice({ kind: 'added', digit: label });
		window.clearTimeout(noticeTimer);
		noticeTimer = window.setTimeout(() => setAddedNotice(null), 2200);
	}

	const hasInk = () => props.pixels.some((p) => p > 0.06);
	const prob0Pct = () => Math.round(props.trace.probs[0] * 100);
	const prob1Pct = () => Math.round(props.trace.probs[1] * 100);

	const noticeText = () => {
		const notice = addedNotice();
		if (!notice) return null;
		return notice.kind === 'drawFirst'
			? t().drawingPad.drawFirstNotice
			: t().drawingPad.addedNotice(notice.digit);
	};

	return (
		<section class="panel drawing-panel" id="draw-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">{t().drawingPad.title}</h2>
					<p class="panel-subtitle">
						{t().drawingPad.subtitlePrefix}{' '}
						<code class="mono-inline">RawImage → Tensor [1, 8, 8]</code>
					</p>
				</div>
				<div
					class="tool-group"
					role="group"
					aria-label={t().drawingPad.toolGroupAria}
				>
					<button
						type="button"
						class={['seg-btn', { active: tool() === 'pen' }]}
						aria-pressed={tool() === 'pen' ? 'true' : 'false'}
						onClick={() => setTool('pen')}
					>
						<PenIcon size={13} />
						<span>{t().drawingPad.pen}</span>
					</button>
					<button
						type="button"
						class={['seg-btn', { active: tool() === 'eraser' }]}
						aria-pressed={tool() === 'eraser' ? 'true' : 'false'}
						onClick={() => setTool('eraser')}
					>
						<EraserIcon size={13} />
						<span>{t().drawingPad.eraser}</span>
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
							aria-label={t().drawingPad.canvasAria}
							onPointerDown={handlePointerDown}
							onPointerMove={handlePointerMove}
							onPointerUp={handlePointerUp}
							onPointerCancel={handlePointerUp}
						/>
						<Show when={!hasInk()}>
							<div class="canvas-hint" aria-hidden="true">
								{t().drawingPad.canvasHint}
							</div>
						</Show>
					</div>

					<div class="canvas-quick-actions">
						<button
							type="button"
							class="btn-secondary"
							disabled={props.sampleCounts.zeros === 0}
							onClick={() => props.onLoadPreset(0)}
						>
							<SparklesIcon size={13} />
							<span>{t().drawingPad.sampleDigit(0)}</span>
						</button>
						<button
							type="button"
							class="btn-secondary"
							disabled={props.sampleCounts.ones === 0}
							onClick={() => props.onLoadPreset(1)}
						>
							<SparklesIcon size={13} />
							<span>{t().drawingPad.sampleDigit(1)}</span>
						</button>
						<button
							type="button"
							class="btn-ghost"
							onClick={() => props.onClear()}
						>
							<TrashIcon size={13} />
							<span>{t().drawingPad.clear}</span>
						</button>
					</div>
				</div>

				<div class="tensor-preview-col">
					<div class="mini-label-row">
						<span class="mini-label">{t().drawingPad.inputTensorLabel}</span>
						<span class="mono-meta">{t().drawingPad.neuronsCount(64)}</span>
					</div>
					<div
						class="pixel-grid-8"
						role="grid"
						aria-label={t().drawingPad.pixelGridAria}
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
										title={t().drawingPad.pixelTitle(
											row,
											col,
											val().toFixed(2),
										)}
										aria-label={t().drawingPad.pixelAria(
											row + 1,
											col + 1,
											val().toFixed(2),
										)}
										onClick={() =>
											props.onSelectNeuron({ layer: 'input', index: idx })
										}
									/>
								);
							}}
						</For>
					</div>
					<p class="helper-caption">{t().drawingPad.pixelHelper}</p>
				</div>
			</div>

			<div class="divider" />

			<div class="prediction-box">
				<div class="prediction-head">
					<span class="section-kicker">{t().drawingPad.livePrediction}</span>
					<span class="mono-meta">
						{props.epoch === 0
							? t().drawingPad.untrainedWeights
							: t().drawingPad.epochCount(props.epoch)}
					</span>
				</div>

				<Show
					when={hasInk()}
					fallback={
						<p class="empty-prediction">{t().drawingPad.emptyPrediction}</p>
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
										{t().drawingPad.digitLabel(0)}{' '}
										<Show when={props.trace.predicted === 0}>
											<span class="winner-text">
												{t().drawingPad.predictedTag}
											</span>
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
										{t().drawingPad.digitLabel(1)}{' '}
										<Show when={props.trace.predicted === 1}>
											<span class="winner-text">
												{t().drawingPad.predictedTag}
											</span>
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
					<span class="section-kicker">{t().drawingPad.teachTitle}</span>
					<span class="mono-meta">
						{t().drawingPad.countsSummary(
							props.sampleCounts.zeros,
							props.sampleCounts.ones,
						)}
					</span>
				</div>
				<div class="add-data-actions">
					<button
						type="button"
						class="btn-add-zero"
						onClick={() => handleSave(0)}
					>
						<PlusCircleIcon size={15} />
						<span>{t().drawingPad.addDrawingAs(0)}</span>
					</button>
					<button
						type="button"
						class="btn-add-one"
						onClick={() => handleSave(1)}
					>
						<PlusCircleIcon size={15} />
						<span>{t().drawingPad.addDrawingAs(1)}</span>
					</button>
				</div>
				<Show when={noticeText()}>
					{(msg) => <p class="save-feedback">{msg()}</p>}
				</Show>
			</div>

			<Show when={props.closestExamples.length > 0}>
				<div class="divider" />
				<div class="similar-box">
					<div class="prediction-head">
						<span class="section-kicker">{t().drawingPad.closestTitle}</span>
						<span class="mono-meta">cos_sim()</span>
					</div>
					<div class="similar-list">
						<For each={props.closestExamples}>
							{(item) => (
								<button
									type="button"
									class="similar-item"
									onClick={() => props.onLoadSamplePixels(item.sample.pixels)}
									title={t().drawingPad.loadExampleTitle}
								>
									<span class="similar-name">
										{t().drawingPad.labelAndName(
											item.sample.label,
											localizeSampleName(item.sample),
										)}
									</span>
									<span class="mono-val">
										{t().drawingPad.matchPct(
											Math.round(Math.max(0, item.similarity) * 100),
										)}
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

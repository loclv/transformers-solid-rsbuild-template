import {
	For,
	Match,
	Show,
	Switch,
	createEffect,
	createMemo,
	createSignal,
} from 'solid-js';
import { useI18n } from '../i18n';
import { GRID_SIZE } from '../ml/dataset';
import {
	analyzeHiddenNeuron,
	type BackpropSummary,
	type ForwardTrace,
	type NetworkWeightsSnapshot,
	type SelectedNeuron,
} from '../ml/network';
import {
	HIDDEN_INDICES,
	PIXEL_INDICES,
	formatSigned,
	weightHeatmapBg,
} from '../ml/visuals';

interface NeuronInspectorProps {
	selected: SelectedNeuron;
	trace: ForwardTrace;
	weights: NetworkWeightsSnapshot;
	lastBackprop: BackpropSummary | null;
	epoch: number;
	onSelectNeuron: (neuron: SelectedNeuron) => void;
	onBiasChange: (
		layer: 'hidden' | 'output',
		index: number,
		value: number,
	) => void;
}

const SIGMOID_W = 210;
const SIGMOID_H = 92;
const SIGMOID_PAD_X = 24;
const SIGMOID_PAD_Y = 12;
const SIGMOID_PLOT_W = SIGMOID_W - SIGMOID_PAD_X * 2;
const SIGMOID_PLOT_H = SIGMOID_H - SIGMOID_PAD_Y * 2;

function sigmoidToX(zVal: number): number {
	const clamped = Math.max(-6, Math.min(6, zVal));
	return SIGMOID_PAD_X + ((clamped + 6) / 12) * SIGMOID_PLOT_W;
}

function sigmoidToY(aVal: number): number {
	return SIGMOID_PAD_Y + (1 - aVal) * SIGMOID_PLOT_H;
}

const SIGMOID_CURVE_PATH = Array.from({ length: 49 }, (_, i) => {
	const zv = -6 + (i / 48) * 12;
	const av = 1 / (1 + Math.exp(-zv));
	return `${i === 0 ? 'M' : 'L'} ${sigmoidToX(zv).toFixed(1)} ${sigmoidToY(av).toFixed(1)}`;
}).join(' ');

function SigmoidPlot(props: { z: number; a: number }) {
	const { t } = useI18n();
	return (
		<svg
			class="sigmoid-svg"
			viewBox={`0 0 ${SIGMOID_W} ${SIGMOID_H}`}
			role="img"
			aria-label={t().inspector.sigmoidAria(
				props.z.toFixed(2),
				props.a.toFixed(2),
			)}
		>
			<line
				x1={SIGMOID_PAD_X}
				y1={sigmoidToY(0.5)}
				x2={SIGMOID_W - SIGMOID_PAD_X}
				y2={sigmoidToY(0.5)}
				stroke="#e2e8f0"
				stroke-dasharray="3 3"
			/>
			<line
				x1={sigmoidToX(0)}
				y1={SIGMOID_PAD_Y}
				x2={sigmoidToX(0)}
				y2={SIGMOID_H - SIGMOID_PAD_Y}
				stroke="#cbd5e1"
			/>
			<line
				x1={SIGMOID_PAD_X}
				y1={SIGMOID_H - SIGMOID_PAD_Y}
				x2={SIGMOID_W - SIGMOID_PAD_X}
				y2={SIGMOID_H - SIGMOID_PAD_Y}
				stroke="#cbd5e1"
			/>
			<path
				d={SIGMOID_CURVE_PATH}
				fill="none"
				stroke="#0284c7"
				stroke-width="2"
			/>
			<line
				x1={sigmoidToX(props.z)}
				y1={sigmoidToY(props.a)}
				x2={sigmoidToX(props.z)}
				y2={SIGMOID_H - SIGMOID_PAD_Y}
				stroke="#0f172a"
				stroke-dasharray="2 2"
				stroke-opacity="0.45"
			/>
			<circle
				cx={sigmoidToX(props.z)}
				cy={sigmoidToY(props.a)}
				r={4.5}
				fill="#0f172a"
				stroke="#ffffff"
				stroke-width="1.5"
			/>
			<text
				x={SIGMOID_PAD_X - 4}
				y={SIGMOID_PAD_Y + 4}
				text-anchor="end"
				class="axis-tick"
			>
				1
			</text>
			<text
				x={SIGMOID_PAD_X - 4}
				y={SIGMOID_H - SIGMOID_PAD_Y + 3}
				text-anchor="end"
				class="axis-tick"
			>
				0
			</text>
			<text
				x={sigmoidToX(0)}
				y={SIGMOID_H - 2}
				text-anchor="middle"
				class="axis-tick"
			>
				z=0
			</text>
		</svg>
	);
}

function InputNeuronView(props: {
	index: number;
	trace: ForwardTrace;
	weights: NetworkWeightsSnapshot;
	onSelectNeuron: (neuron: SelectedNeuron) => void;
}) {
	const { t } = useI18n();
	const row = () => Math.floor(props.index / GRID_SIZE);
	const col = () => props.index % GRID_SIZE;
	const xVal = () => props.trace.inputPixels[props.index] ?? 0;

	return (
		<div class="inspector-body">
			<div class="inspector-top">
				<div>
					<p class="inspector-kicker">
						{t().inspector.inputKicker(row() + 1, col() + 1)}
					</p>
					<h3 class="inspector-title">
						{t().inspector.inputTitle(row(), col())}
					</h3>
				</div>
				<div class="inspector-big-metric">
					<span class="metric-caption">{t().inspector.brightness}</span>
					<span class="mono-big">{xVal().toFixed(2)}</span>
				</div>
			</div>

			<p class="inspector-prose">
				{t().inspector.inputProse(row() + 1, col() + 1)}
			</p>

			<div class="divider" />

			<div class="inspector-section">
				<div class="mini-label-row">
					<span class="section-kicker">
						{t().inspector.outgoingWeightsTitle}
					</span>
					<span class="mono-meta">{t().inspector.signalFormula}</span>
				</div>
				<div class="contrib-table">
					<For each={HIDDEN_INDICES}>
						{(h) => {
							const w = () => props.weights.w1[h]?.[props.index] ?? 0;
							const sent = () => w() * xVal();
							return (
								<button
									type="button"
									class="contrib-row"
									onClick={() =>
										props.onSelectNeuron({ layer: 'hidden', index: h })
									}
								>
									<span class="contrib-name">
										{t().inspector.toHiddenNode(h + 1)}
									</span>
									<span
										class={['mono-val', w() >= 0 ? 'pos-text' : 'neg-text']}
									>
										w = {formatSigned(w())}
									</span>
									<span class="mono-val muted-val">
										x·w = {formatSigned(sent())}
									</span>
								</button>
							);
						}}
					</For>
				</div>
				<p class="helper-caption">{t().inspector.inputHelper}</p>
			</div>
		</div>
	);
}

function HiddenNeuronView(props: {
	index: number;
	trace: ForwardTrace;
	weights: NetworkWeightsSnapshot;
	lastBackprop: BackpropSummary | null;
	epoch: number;
	onSelectNeuron: (neuron: SelectedNeuron) => void;
	onBiasChange: (
		layer: 'hidden' | 'output',
		index: number,
		value: number,
	) => void;
}) {
	const { t } = useI18n();
	const [hoveredPixel, setHoveredPixel] = createSignal<number | null>(null);

	// Reset hovered pixel when switching between hidden neurons
	createEffect(
		() => props.index,
		() => {
			setHoveredPixel(null);
		},
	);

	const rowWeights = createMemo(() => props.weights.w1[props.index] ?? []);
	const maxAbs = createMemo(() =>
		Math.max(0.25, ...rowWeights().map((v) => Math.abs(v))),
	);
	const wTo0 = () => props.weights.w2[0]?.[props.index] ?? 0;
	const wTo1 = () => props.weights.w2[1]?.[props.index] ?? 0;
	const z = () => props.trace.hiddenZ[props.index] ?? 0;
	const a = () => props.trace.hiddenA[props.index] ?? 0;
	const bias = () => props.weights.b1[props.index] ?? 0;
	const dotSum = () => z() - bias();
	const gradZ = () => props.lastBackprop?.hiddenGradZ[props.index] ?? 0;
	const avgDeltaW = () =>
		props.lastBackprop?.avgWeightDeltaW1[props.index] ?? 0;

	const analysis = createMemo(() =>
		analyzeHiddenNeuron(rowWeights(), wTo0(), wTo1(), props.epoch),
	);

	const description = createMemo(() => {
		const info = analysis();
		const copy = t().inspector.neuronDesc;
		if (info.kind === 'untrained') {
			return { title: copy.untrainedTitle, summary: copy.untrainedSummary };
		}
		if (info.kind === 'digit1') {
			const pattern =
				info.pattern === 'center'
					? copy.digit1PatternCenter
					: copy.digit1PatternSlim;
			return {
				title: copy.digit1Title,
				summary: copy.digit1Summary(formatSigned(info.weightToOne), pattern),
			};
		}
		if (info.kind === 'digit0') {
			const pattern =
				info.pattern === 'ring'
					? copy.digit0PatternRing
					: copy.digit0PatternCurve;
			return {
				title: copy.digit0Title,
				summary: copy.digit0Summary(formatSigned(info.weightToZero), pattern),
			};
		}
		return { title: copy.supportingTitle, summary: copy.supportingSummary };
	});

	const topContributors = createMemo(() => {
		const weights = rowWeights();
		const pixels = props.trace.inputPixels;
		const items = weights.map((w, idx) => ({
			idx,
			row: Math.floor(idx / GRID_SIZE),
			col: idx % GRID_SIZE,
			prod: (pixels[idx] ?? 0) * w,
		}));
		return {
			positive: items
				.filter((c) => c.prod > 0.01)
				.sort((x, y) => y.prod - x.prod)
				.slice(0, 3),
			negative: items
				.filter((c) => c.prod < -0.01)
				.sort((x, y) => x.prod - y.prod)
				.slice(0, 3),
		};
	});

	const inspectedCell = createMemo(() => {
		const p = hoveredPixel();
		if (p === null) return null;
		const w = rowWeights()[p] ?? 0;
		const x = props.trace.inputPixels[p] ?? 0;
		return {
			r: Math.floor(p / GRID_SIZE),
			c: p % GRID_SIZE,
			w,
			x,
			prod: w * x,
		};
	});

	return (
		<div class="inspector-body">
			<div class="inspector-top">
				<div>
					<p class="inspector-kicker">
						{t().inspector.hiddenLayerPrefix} · {description().title}
					</p>
					<h3 class="inspector-title">
						{t().inspector.hiddenTitle(props.index + 1)}
					</h3>
				</div>
				<div class="inspector-big-metric">
					<span class="metric-caption">{t().inspector.activationCaption}</span>
					<span class="mono-big">{a().toFixed(2)}</span>
				</div>
			</div>

			<p class="inspector-prose">{description().summary}</p>

			<div class="divider" />

			<div class="hidden-visual-split">
				<div class="weight-map-block">
					<div class="mini-label-row">
						<span class="section-kicker">
							{t().inspector.weightFilterTitle}
						</span>
						<span class="mono-meta">W1[{props.index}, :]</span>
					</div>
					<div
						class="weight-grid-8"
						onPointerLeave={() => setHoveredPixel(null)}
					>
						<For each={PIXEL_INDICES}>
							{(pIdx) => {
								const wVal = () => rowWeights()[pIdx] ?? 0;
								const xVal = () => props.trace.inputPixels[pIdx] ?? 0;
								const r = Math.floor(pIdx / GRID_SIZE);
								const c = pIdx % GRID_SIZE;
								return (
									<button
										type="button"
										class={['weight-cell', { 'has-ink': xVal() > 0.35 }]}
										style={{ background: weightHeatmapBg(wVal(), maxAbs()) }}
										aria-label={t().inspector.weightCellAria(
											r + 1,
											c + 1,
											formatSigned(wVal()),
										)}
										onPointerEnter={() => setHoveredPixel(pIdx)}
										onFocus={() => setHoveredPixel(pIdx)}
										onClick={() =>
											props.onSelectNeuron({ layer: 'input', index: pIdx })
										}
									>
										<Show when={xVal() > 0.35}>
											<span class="ink-dot" aria-hidden="true" />
										</Show>
									</button>
								);
							}}
						</For>
					</div>
					<p class="hover-math-line mono-meta">
						<Show
							when={inspectedCell()}
							fallback={t().inspector.hoverMathFallback}
						>
							{(cell) => (
								<>
									{t().inspector.hoverMathDetail(
										cell().r + 1,
										cell().c + 1,
										cell().x.toFixed(2),
										formatSigned(cell().w),
									)}
									<strong>{formatSigned(cell().prod)}</strong>
								</>
							)}
						</Show>
					</p>
				</div>

				<div class="activation-block">
					<div class="mini-label-row">
						<span class="section-kicker">{t().inspector.sigmoidTitle}</span>
						<span class="mono-meta">z = {formatSigned(z())}</span>
					</div>
					<SigmoidPlot z={z()} a={a()} />
					<div class="formula-stack">
						<div class="formula-row">
							<span>{t().inspector.dotProductLabel}</span>
							<span class="mono-val">{formatSigned(dotSum())}</span>
						</div>
						<div class="formula-row">
							<span>{t().inspector.biasLabel}</span>
							<span class="mono-val">{formatSigned(bias())}</span>
						</div>
						<div class="formula-row total-row">
							<span>{t().inspector.preActivationLabel}</span>
							<span class="mono-val">{formatSigned(z())}</span>
						</div>
					</div>
				</div>
			</div>

			<div class="divider" />

			<div class="slider-control">
				<div class="slider-header">
					<label for="bias-slider-hidden" class="section-kicker">
						{t().inspector.adjustHiddenBias(props.index + 1)}
					</label>
					<span class="mono-val">{formatSigned(bias())}</span>
				</div>
				<input
					id="bias-slider-hidden"
					type="range"
					min="-4"
					max="4"
					step="0.05"
					value={bias()}
					onInput={(e) =>
						props.onBiasChange(
							'hidden',
							props.index,
							Number(e.currentTarget.value),
						)
					}
				/>
				<p class="helper-caption">{t().inspector.biasHelper}</p>
			</div>

			<div class="divider" />

			<div class="two-col-mini">
				<div>
					<span class="section-kicker">{t().inspector.outgoingVote}</span>
					<div class="vote-list">
						<button
							type="button"
							class="vote-btn"
							onClick={() =>
								props.onSelectNeuron({ layer: 'output', index: 0 })
							}
						>
							<span>{t().inspector.toOutput(0)}</span>
							<span class={['mono-val', wTo0() >= 0 ? 'pos-text' : 'neg-text']}>
								{formatSigned(wTo0())}
							</span>
						</button>
						<button
							type="button"
							class="vote-btn"
							onClick={() =>
								props.onSelectNeuron({ layer: 'output', index: 1 })
							}
						>
							<span>{t().inspector.toOutput(1)}</span>
							<span class={['mono-val', wTo1() >= 0 ? 'pos-text' : 'neg-text']}>
								{formatSigned(wTo1())}
							</span>
						</button>
					</div>
				</div>

				<div>
					<span class="section-kicker">{t().inspector.lastBackpropStep}</span>
					<div class="backprop-stats">
						<div class="formula-row">
							<span>{t().inspector.errorGradLabel}</span>
							<span class="mono-val">
								{props.lastBackprop
									? formatSigned(gradZ(), 4)
									: t().inspector.notTrainedYet}
							</span>
						</div>
						<div class="formula-row">
							<span>{t().inspector.avgWeightShiftLabel}</span>
							<span class="mono-val">
								{props.lastBackprop ? avgDeltaW().toFixed(4) : '0.0000'}
							</span>
						</div>
					</div>
				</div>
			</div>

			<Show
				when={
					topContributors().positive.length > 0 ||
					topContributors().negative.length > 0
				}
			>
				<div class="divider" />
				<div class="top-contribs">
					<span class="section-kicker">
						{t().inspector.strongestPixelsTitle}
					</span>
					<div class="contrib-summary-grid">
						<For each={topContributors().positive}>
							{(c) => (
								<div class="mini-contrib-item">
									<span>
										{t().inspector.pixelCoordLabel(c.row + 1, c.col + 1)}
									</span>
									<span class="mono-val pos-text">{formatSigned(c.prod)}</span>
								</div>
							)}
						</For>
						<For each={topContributors().negative}>
							{(c) => (
								<div class="mini-contrib-item">
									<span>
										{t().inspector.pixelCoordLabel(c.row + 1, c.col + 1)}
									</span>
									<span class="mono-val neg-text">{formatSigned(c.prod)}</span>
								</div>
							)}
						</For>
					</div>
				</div>
			</Show>
		</div>
	);
}

function OutputNeuronView(props: {
	index: number;
	trace: ForwardTrace;
	weights: NetworkWeightsSnapshot;
	lastBackprop: BackpropSummary | null;
	onSelectNeuron: (neuron: SelectedNeuron) => void;
	onBiasChange: (
		layer: 'hidden' | 'output',
		index: number,
		value: number,
	) => void;
}) {
	const { t } = useI18n();
	const bias = () => props.weights.b2[props.index] ?? 0;
	const z = () => props.trace.outputZ[props.index] ?? 0;
	const prob = () => props.trace.probs[props.index] ?? 0.5;
	const otherIndex = () => (props.index === 0 ? 1 : 0);
	const otherZ = () => props.trace.outputZ[otherIndex()] ?? 0;
	const gradZ = () => props.lastBackprop?.outputGradZ[props.index] ?? 0;
	const avgDeltaW = () =>
		props.lastBackprop?.avgWeightDeltaW2[props.index] ?? 0;

	return (
		<div class="inspector-body">
			<div class="inspector-top">
				<div>
					<p class="inspector-kicker">{t().inspector.outputKicker}</p>
					<h3 class="inspector-title">
						{t().inspector.outputTitle(props.index)}
					</h3>
				</div>
				<div class="inspector-big-metric">
					<span class="metric-caption">{t().inspector.probability}</span>
					<span class="mono-big">{Math.round(prob() * 100)}%</span>
				</div>
			</div>

			<p class="inspector-prose">
				{t().inspector.outputProseBeforeDigit}
				<strong>{props.index}</strong>
				{t().inspector.outputProseMid}
				<code class="mono-inline">softmax([z₀, z₁])</code>
				{t().inspector.outputProseAfterSoftmax}
			</p>

			<div class="divider" />

			<div class="inspector-section">
				<div class="mini-label-row">
					<span class="section-kicker">{t().inspector.weightedVotesTitle}</span>
					<span class="mono-meta">z = Σ(w·a) + b</span>
				</div>
				<div class="contrib-table">
					<For each={HIDDEN_INDICES}>
						{(h) => {
							const w = () => props.weights.w2[props.index]?.[h] ?? 0;
							const a = () => props.trace.hiddenA[h] ?? 0;
							const prod = () => w() * a();
							return (
								<button
									type="button"
									class="contrib-row"
									onClick={() =>
										props.onSelectNeuron({ layer: 'hidden', index: h })
									}
								>
									<span class="contrib-name">
										H{h + 1} (a={a().toFixed(2)})
									</span>
									<span
										class={['mono-val', w() >= 0 ? 'pos-text' : 'neg-text']}
									>
										w = {formatSigned(w())}
									</span>
									<span
										class={['mono-val', prod() >= 0 ? 'pos-text' : 'neg-text']}
									>
										{formatSigned(prod())}
									</span>
								</button>
							);
						}}
					</For>
				</div>
				<div class="formula-stack" style={{ 'margin-top': '10px' }}>
					<div class="formula-row">
						<span>{t().inspector.biasSubLabel(props.index)}</span>
						<span class="mono-val">{formatSigned(bias())}</span>
					</div>
					<div class="formula-row total-row">
						<span>
							{t().inspector.rawLogitLabel(
								props.index,
								otherIndex(),
								formatSigned(otherZ()),
							)}
						</span>
						<span class="mono-val">{formatSigned(z())}</span>
					</div>
					<div class="formula-row">
						<span>{t().inspector.softmaxProbLabel(props.index)}</span>
						<span class="mono-val">{(prob() * 100).toFixed(1)}%</span>
					</div>
				</div>
			</div>

			<div class="divider" />

			<div class="slider-control">
				<div class="slider-header">
					<label for="bias-slider-output" class="section-kicker">
						{t().inspector.adjustOutputBias(props.index)}
					</label>
					<span class="mono-val">{formatSigned(bias())}</span>
				</div>
				<input
					id="bias-slider-output"
					type="range"
					min="-4"
					max="4"
					step="0.05"
					value={bias()}
					onInput={(e) =>
						props.onBiasChange(
							'output',
							props.index,
							Number(e.currentTarget.value),
						)
					}
				/>
			</div>

			<div class="divider" />

			<div class="backprop-stats">
				<div class="formula-row">
					<span>{t().inspector.lastOutputGradLabel}</span>
					<span class="mono-val">
						{props.lastBackprop
							? formatSigned(gradZ(), 4)
							: t().inspector.notTrainedYet}
					</span>
				</div>
				<div class="formula-row">
					<span>{t().inspector.avgOutputShiftLabel}</span>
					<span class="mono-val">
						{props.lastBackprop ? avgDeltaW().toFixed(4) : '0.0000'}
					</span>
				</div>
			</div>
		</div>
	);
}

export function NeuronInspector(props: NeuronInspectorProps) {
	const { t } = useI18n();

	return (
		<aside class="panel inspector-panel" aria-label={t().inspector.asideAria}>
			<Switch>
				<Match when={props.selected.layer === 'input'}>
					<InputNeuronView
						index={props.selected.index}
						trace={props.trace}
						weights={props.weights}
						onSelectNeuron={props.onSelectNeuron}
					/>
				</Match>
				<Match when={props.selected.layer === 'hidden'}>
					<HiddenNeuronView
						index={props.selected.index}
						trace={props.trace}
						weights={props.weights}
						lastBackprop={props.lastBackprop}
						epoch={props.epoch}
						onSelectNeuron={props.onSelectNeuron}
						onBiasChange={props.onBiasChange}
					/>
				</Match>
				<Match when={props.selected.layer === 'output'}>
					<OutputNeuronView
						index={props.selected.index}
						trace={props.trace}
						weights={props.weights}
						lastBackprop={props.lastBackprop}
						onSelectNeuron={props.onSelectNeuron}
						onBiasChange={props.onBiasChange}
					/>
				</Match>
			</Switch>
		</aside>
	);
}

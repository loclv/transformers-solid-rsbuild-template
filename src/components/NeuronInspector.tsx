import { For, Show, createMemo, createSignal } from 'solid-js';
import { GRID_SIZE } from '../ml/dataset';
import {
	HIDDEN_SIZE,
	describeHiddenNeuron,
	type BackpropSummary,
	type ForwardTrace,
	type NetworkWeightsSnapshot,
	type SelectedNeuron,
} from '../ml/network';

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

function fmtSigned(n: number, digits = 2): string {
	return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}`;
}

function weightBg(w: number, maxAbs: number): string {
	const norm = Math.min(1, Math.abs(w) / Math.max(0.25, maxAbs));
	const alpha = 0.08 + norm * 0.86;
	return w >= 0
		? `rgba(2, 132, 199, ${alpha.toFixed(2)})`
		: `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
}

function SigmoidPlot(props: { z: number; a: number }) {
	const W = 210;
	const H = 92;
	const padX = 24;
	const padY = 12;
	const plotW = W - padX * 2;
	const plotH = H - padY * 2;

	const toX = (zVal: number) => {
		const clamped = Math.max(-6, Math.min(6, zVal));
		return padX + ((clamped + 6) / 12) * plotW;
	};
	const toY = (aVal: number) => padY + (1 - aVal) * plotH;

	const curvePath = (() => {
		const pts: string[] = [];
		for (let i = 0; i <= 48; i++) {
			const zv = -6 + (i / 48) * 12;
			const av = 1 / (1 + Math.exp(-zv));
			pts.push(
				`${i === 0 ? 'M' : 'L'} ${toX(zv).toFixed(1)} ${toY(av).toFixed(1)}`,
			);
		}
		return pts.join(' ');
	})();

	return (
		<svg
			class="sigmoid-svg"
			viewBox={`0 0 ${W} ${H}`}
			role="img"
			aria-label={`Sigmoid activation curve at z equals ${props.z.toFixed(2)} and a equals ${props.a.toFixed(2)}`}
		>
			{/* Axes */}
			<line
				x1={padX}
				y1={toY(0.5)}
				x2={W - padX}
				y2={toY(0.5)}
				stroke="#e2e8f0"
				stroke-dasharray="3 3"
			/>
			<line x1={toX(0)} y1={padY} x2={toX(0)} y2={H - padY} stroke="#cbd5e1" />
			<line
				x1={padX}
				y1={H - padY}
				x2={W - padX}
				y2={H - padY}
				stroke="#cbd5e1"
			/>
			{/* Sigmoid curve */}
			<path d={curvePath} fill="none" stroke="#0284c7" stroke-width="2" />
			{/* Drop lines for current (z, a) */}
			<line
				x1={toX(props.z)}
				y1={toY(props.a)}
				x2={toX(props.z)}
				y2={H - padY}
				stroke="#0f172a"
				stroke-dasharray="2 2"
				stroke-opacity="0.45"
			/>
			<circle
				cx={toX(props.z)}
				cy={toY(props.a)}
				r={4.5}
				fill="#0f172a"
				stroke="#ffffff"
				stroke-width="1.5"
			/>
			<text x={padX - 4} y={padY + 4} text-anchor="end" class="axis-tick">
				1
			</text>
			<text x={padX - 4} y={H - padY + 3} text-anchor="end" class="axis-tick">
				0
			</text>
			<text x={toX(0)} y={H - 2} text-anchor="middle" class="axis-tick">
				z=0
			</text>
		</svg>
	);
}

export function NeuronInspector(props: NeuronInspectorProps) {
	const [hoveredPixel, setHoveredPixel] = createSignal<number | null>(null);

	const hiddenIndices = Array.from({ length: HIDDEN_SIZE }, (_, i) => i);
	const pixelIndices = Array.from(
		{ length: GRID_SIZE * GRID_SIZE },
		(_, i) => i,
	);

	// Derived info for Hidden neuron view
	const hiddenInfo = createMemo(() => {
		if (props.selected.layer !== 'hidden') return null;
		const h = props.selected.index;
		const row = props.weights.w1[h] ?? [];
		const maxAbs = Math.max(0.25, ...row.map((v) => Math.abs(v)));
		const wTo0 = props.weights.w2[0]?.[h] ?? 0;
		const wTo1 = props.weights.w2[1]?.[h] ?? 0;
		const z = props.trace.hiddenZ[h] ?? 0;
		const a = props.trace.hiddenA[h] ?? 0;
		const b = props.weights.b1[h] ?? 0;
		const dotSum = z - b;

		const contributions = row.map((w, idx) => {
			const x = props.trace.inputPixels[idx] ?? 0;
			return {
				idx,
				row: Math.floor(idx / GRID_SIZE),
				col: idx % GRID_SIZE,
				x,
				w,
				prod: x * w,
			};
		});

		const topPositive = contributions
			.filter((c) => c.prod > 0.01)
			.sort((aItem, bItem) => bItem.prod - aItem.prod)
			.slice(0, 3);
		const topNegative = contributions
			.filter((c) => c.prod < -0.01)
			.sort((aItem, bItem) => aItem.prod - bItem.prod)
			.slice(0, 3);

		const desc = describeHiddenNeuron(row, wTo0, wTo1, props.epoch);
		const gradZ = props.lastBackprop?.hiddenGradZ[h] ?? 0;
		const avgDeltaW = props.lastBackprop?.avgWeightDeltaW1[h] ?? 0;

		return {
			h,
			row,
			maxAbs,
			wTo0,
			wTo1,
			z,
			a,
			b,
			dotSum,
			topPositive,
			topNegative,
			desc,
			gradZ,
			avgDeltaW,
		};
	});

	// Derived info for Input neuron view
	const inputInfo = createMemo(() => {
		if (props.selected.layer !== 'input') return null;
		const idx = props.selected.index;
		const row = Math.floor(idx / GRID_SIZE);
		const col = idx % GRID_SIZE;
		const x = props.trace.inputPixels[idx] ?? 0;
		const outgoing = hiddenIndices.map((h) => {
			const w = props.weights.w1[h]?.[idx] ?? 0;
			return { h, w, sent: w * x };
		});
		return { idx, row, col, x, outgoing };
	});

	// Derived info for Output neuron view
	const outputInfo = createMemo(() => {
		if (props.selected.layer !== 'output') return null;
		const o = props.selected.index;
		const b = props.weights.b2[o] ?? 0;
		const z = props.trace.outputZ[o] ?? 0;
		const prob = props.trace.probs[o] ?? 0.5;
		const otherZ = props.trace.outputZ[o === 0 ? 1 : 0] ?? 0;
		const incoming = hiddenIndices.map((h) => {
			const w = props.weights.w2[o]?.[h] ?? 0;
			const a = props.trace.hiddenA[h] ?? 0;
			return { h, w, a, prod: w * a };
		});
		const gradZ = props.lastBackprop?.outputGradZ[o] ?? 0;
		const avgDeltaW = props.lastBackprop?.avgWeightDeltaW2[o] ?? 0;
		return { o, b, z, prob, otherZ, incoming, gradZ, avgDeltaW };
	});

	return (
		<aside class="panel inspector-panel" aria-label="Selected neuron inspector">
			{/* INPUT NEURON INSPECTOR */}
			<Show when={inputInfo()} keyed>
				{(info) => (
					<div class="inspector-body">
						<div class="inspector-top">
							<div>
								<p class="inspector-kicker">
									Input Layer · Pixel Sensor ({info.row + 1}, {info.col + 1})
								</p>
								<h3 class="inspector-title">
									Input Neuron x[{info.row}, {info.col}]
								</h3>
							</div>
							<div class="inspector-big-metric">
								<span class="metric-caption">Brightness</span>
								<span class="mono-big">{info.x.toFixed(2)}</span>
							</div>
						</div>

						<p class="inspector-prose">
							An input neuron is simply one pixel from your 8×8 drawing. It
							measures how much ink is at row {info.row + 1}, column{' '}
							{info.col + 1} (0.00 = blank paper, 1.00 = solid ink) and sends
							that number to all 6 hidden neurons.
						</p>

						<div class="divider" />

						<div class="inspector-section">
							<div class="mini-label-row">
								<span class="section-kicker">
									Outgoing Weights to Hidden Layer
								</span>
								<span class="mono-meta">signal = x · w</span>
							</div>
							<div class="contrib-table">
								<For each={info.outgoing}>
									{(edge) => (
										<button
											type="button"
											class="contrib-row"
											onClick={() =>
												props.onSelectNeuron({ layer: 'hidden', index: edge.h })
											}
										>
											<span class="contrib-name">→ Hidden H{edge.h + 1}</span>
											<span
												class={[
													'mono-val',
													edge.w >= 0 ? 'pos-text' : 'neg-text',
												]}
											>
												w = {fmtSigned(edge.w)}
											</span>
											<span class="mono-val muted-val">
												x·w = {fmtSigned(edge.sent)}
											</span>
										</button>
									)}
								</For>
							</div>
							<p class="helper-caption">
								Click any hidden neuron row above to follow this pixel's signal
								forward.
							</p>
						</div>
					</div>
				)}
			</Show>

			{/* HIDDEN NEURON INSPECTOR */}
			<Show when={hiddenInfo()} keyed>
				{(info) => {
					const inspectedCell = () => {
						const p = hoveredPixel();
						if (p === null) return null;
						const r = Math.floor(p / GRID_SIZE);
						const c = p % GRID_SIZE;
						const w = info.row[p] ?? 0;
						const x = props.trace.inputPixels[p] ?? 0;
						return { r, c, w, x, prod: w * x };
					};

					return (
						<div class="inspector-body">
							<div class="inspector-top">
								<div>
									<p class="inspector-kicker">
										Hidden Layer · {info.desc.title}
									</p>
									<h3 class="inspector-title">Hidden Neuron H{info.h + 1}</h3>
								</div>
								<div class="inspector-big-metric">
									<span class="metric-caption">Activation a</span>
									<span class="mono-big">{info.a.toFixed(2)}</span>
								</div>
							</div>

							<p class="inspector-prose">{info.desc.summary}</p>

							<div class="divider" />

							<div class="hidden-visual-split">
								<div class="weight-map-block">
									<div class="mini-label-row">
										<span class="section-kicker">
											8×8 Weight Filter (64 Weights)
										</span>
										<span class="mono-meta">W1[{info.h}, :]</span>
									</div>
									<div
										class="weight-grid-8"
										onPointerLeave={() => setHoveredPixel(null)}
									>
										<For each={pixelIndices}>
											{(pIdx) => {
												const wVal = () => info.row[pIdx] ?? 0;
												const xVal = () => props.trace.inputPixels[pIdx] ?? 0;
												const r = Math.floor(pIdx / GRID_SIZE);
												const c = pIdx % GRID_SIZE;
												return (
													<button
														type="button"
														class={[
															'weight-cell',
															{ 'has-ink': xVal() > 0.35 },
														]}
														style={{
															background: weightBg(wVal(), info.maxAbs),
														}}
														aria-label={`Weight at row ${r + 1} col ${c + 1} is ${fmtSigned(wVal())}`}
														onPointerEnter={() => setHoveredPixel(pIdx)}
														onFocus={() => setHoveredPixel(pIdx)}
														onClick={() =>
															props.onSelectNeuron({
																layer: 'input',
																index: pIdx,
															})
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
											fallback="Hover a square to inspect weight w and pixel x (black dot = ink drawn here)."
										>
											{(cell) => (
												<>
													Pixel ({cell().r + 1},{cell().c + 1}): x=
													{cell().x.toFixed(2)} × w={fmtSigned(cell().w)} ={' '}
													<strong>{fmtSigned(cell().prod)}</strong>
												</>
											)}
										</Show>
									</p>
								</div>

								<div class="activation-block">
									<div class="mini-label-row">
										<span class="section-kicker">Sigmoid Squash σ(z)</span>
										<span class="mono-meta">z = {fmtSigned(info.z)}</span>
									</div>
									<SigmoidPlot z={info.z} a={info.a} />
									<div class="formula-stack">
										<div class="formula-row">
											<span>Dot product Σ(w·x)</span>
											<span class="mono-val">{fmtSigned(info.dotSum)}</span>
										</div>
										<div class="formula-row">
											<span>+ Bias b</span>
											<span class="mono-val">{fmtSigned(info.b)}</span>
										</div>
										<div class="formula-row total-row">
											<span>Pre-activation z</span>
											<span class="mono-val">{fmtSigned(info.z)}</span>
										</div>
									</div>
								</div>
							</div>

							<div class="divider" />

							{/* Interactive Bias Experimentation */}
							<div class="slider-control">
								<div class="slider-header">
									<label for="bias-slider-hidden" class="section-kicker">
										Experiment: Adjust Bias b (H{info.h + 1})
									</label>
									<span class="mono-val">{fmtSigned(info.b)}</span>
								</div>
								<input
									id="bias-slider-hidden"
									type="range"
									min="-4"
									max="4"
									step="0.05"
									value={info.b}
									onInput={(e) =>
										props.onBiasChange(
											'hidden',
											info.h,
											Number(e.currentTarget.value),
										)
									}
								/>
								<p class="helper-caption">
									Bias shifts how easily this neuron fires — drag it to watch a
									= σ(z) and the prediction react live.
								</p>
							</div>

							<div class="divider" />

							<div class="two-col-mini">
								<div>
									<span class="section-kicker">Outgoing Vote</span>
									<div class="vote-list">
										<button
											type="button"
											class="vote-btn"
											onClick={() =>
												props.onSelectNeuron({ layer: 'output', index: 0 })
											}
										>
											<span>To Output "0"</span>
											<span
												class={[
													'mono-val',
													info.wTo0 >= 0 ? 'pos-text' : 'neg-text',
												]}
											>
												{fmtSigned(info.wTo0)}
											</span>
										</button>
										<button
											type="button"
											class="vote-btn"
											onClick={() =>
												props.onSelectNeuron({ layer: 'output', index: 1 })
											}
										>
											<span>To Output "1"</span>
											<span
												class={[
													'mono-val',
													info.wTo1 >= 0 ? 'pos-text' : 'neg-text',
												]}
											>
												{fmtSigned(info.wTo1)}
											</span>
										</button>
									</div>
								</div>

								<div>
									<span class="section-kicker">Last Backprop Step</span>
									<div class="backprop-stats">
										<div class="formula-row">
											<span>Error grad ∂L/∂z</span>
											<span class="mono-val">
												{props.lastBackprop
													? fmtSigned(info.gradZ, 4)
													: 'Not trained yet'}
											</span>
										</div>
										<div class="formula-row">
											<span>Avg weight shift |Δw|</span>
											<span class="mono-val">
												{props.lastBackprop
													? info.avgDeltaW.toFixed(4)
													: '0.0000'}
											</span>
										</div>
									</div>
								</div>
							</div>

							<Show
								when={
									info.topPositive.length > 0 || info.topNegative.length > 0
								}
							>
								<div class="divider" />
								<div class="top-contribs">
									<span class="section-kicker">
										Strongest Active Pixels Right Now
									</span>
									<div class="contrib-summary-grid">
										<For each={info.topPositive}>
											{(c) => (
												<div class="mini-contrib-item">
													<span>
														Pixel ({c.row + 1},{c.col + 1})
													</span>
													<span class="mono-val pos-text">
														{fmtSigned(c.prod)}
													</span>
												</div>
											)}
										</For>
										<For each={info.topNegative}>
											{(c) => (
												<div class="mini-contrib-item">
													<span>
														Pixel ({c.row + 1},{c.col + 1})
													</span>
													<span class="mono-val neg-text">
														{fmtSigned(c.prod)}
													</span>
												</div>
											)}
										</For>
									</div>
								</div>
							</Show>
						</div>
					);
				}}
			</Show>

			{/* OUTPUT NEURON INSPECTOR */}
			<Show when={outputInfo()} keyed>
				{(info) => (
					<div class="inspector-body">
						<div class="inspector-top">
							<div>
								<p class="inspector-kicker">
									Output Layer · Softmax Decision Neuron
								</p>
								<h3 class="inspector-title">Output Neuron "{info.o}"</h3>
							</div>
							<div class="inspector-big-metric">
								<span class="metric-caption">Probability</span>
								<span class="mono-big">{Math.round(info.prob * 100)}%</span>
							</div>
						</div>

						<p class="inspector-prose">
							This output neuron collects the weighted votes of all 6 hidden
							feature detectors to score how strongly your drawing looks like a{' '}
							<strong>{info.o}</strong>. Transformers.js{' '}
							<code class="mono-inline">softmax([z₀, z₁])</code> then turns the
							two scores into probabilities summing to 100%.
						</p>

						<div class="divider" />

						<div class="inspector-section">
							<div class="mini-label-row">
								<span class="section-kicker">
									Weighted Votes from Hidden Layer
								</span>
								<span class="mono-meta">z = Σ(w·a) + b</span>
							</div>
							<div class="contrib-table">
								<For each={info.incoming}>
									{(item) => (
										<button
											type="button"
											class="contrib-row"
											onClick={() =>
												props.onSelectNeuron({ layer: 'hidden', index: item.h })
											}
										>
											<span class="contrib-name">
												H{item.h + 1} (a={item.a.toFixed(2)})
											</span>
											<span
												class={[
													'mono-val',
													item.w >= 0 ? 'pos-text' : 'neg-text',
												]}
											>
												w = {fmtSigned(item.w)}
											</span>
											<span
												class={[
													'mono-val',
													item.prod >= 0 ? 'pos-text' : 'neg-text',
												]}
											>
												{fmtSigned(item.prod)}
											</span>
										</button>
									)}
								</For>
							</div>
							<div class="formula-stack" style={{ 'margin-top': '10px' }}>
								<div class="formula-row">
									<span>Bias b_{info.o}</span>
									<span class="mono-val">{fmtSigned(info.b)}</span>
								</div>
								<div class="formula-row total-row">
									<span>
										Raw Logit z_{info.o} (vs z_{info.o === 0 ? 1 : 0} ={' '}
										{fmtSigned(info.otherZ)})
									</span>
									<span class="mono-val">{fmtSigned(info.z)}</span>
								</div>
								<div class="formula-row">
									<span>Softmax P(Digit {info.o})</span>
									<span class="mono-val">{(info.prob * 100).toFixed(1)}%</span>
								</div>
							</div>
						</div>

						<div class="divider" />

						<div class="slider-control">
							<div class="slider-header">
								<label for="bias-slider-output" class="section-kicker">
									Experiment: Adjust Output Bias b_{info.o}
								</label>
								<span class="mono-val">{fmtSigned(info.b)}</span>
							</div>
							<input
								id="bias-slider-output"
								type="range"
								min="-4"
								max="4"
								step="0.05"
								value={info.b}
								onInput={(e) =>
									props.onBiasChange(
										'output',
										info.o,
										Number(e.currentTarget.value),
									)
								}
							/>
						</div>

						<div class="divider" />

						<div class="backprop-stats">
							<div class="formula-row">
								<span>Last Backprop Gradient ∂L/∂z = p - y</span>
								<span class="mono-val">
									{props.lastBackprop
										? fmtSigned(info.gradZ, 4)
										: 'Not trained yet'}
								</span>
							</div>
							<div class="formula-row">
								<span>Avg Output Weight Shift |Δw|</span>
								<span class="mono-val">
									{props.lastBackprop ? info.avgDeltaW.toFixed(4) : '0.0000'}
								</span>
							</div>
						</div>
					</div>
				)}
			</Show>
		</aside>
	);
}

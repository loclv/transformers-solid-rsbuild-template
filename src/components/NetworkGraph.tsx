import { For, Show, createMemo } from 'solid-js';
import { GRID_SIZE } from '../ml/dataset';
import {
	HIDDEN_SIZE,
	OUTPUT_SIZE,
	type ForwardTrace,
	type NetworkWeightsSnapshot,
	type SelectedNeuron,
} from '../ml/network';

interface NetworkGraphProps {
	trace: ForwardTrace;
	weights: NetworkWeightsSnapshot;
	selectedNeuron: SelectedNeuron;
	showEdgeLabels: boolean;
	pulseTick: number;
	onToggleEdgeLabels: () => void;
	onSelectNeuron: (neuron: SelectedNeuron) => void;
}

const SVG_W = 780;
const SVG_H = 470;

// Layout geometry for the 3 layers
const INPUT_ORIGIN_X = 36;
const INPUT_ORIGIN_Y = 98;
const INPUT_CELL = 24;
const INPUT_GAP = 3;
const INPUT_STEP = INPUT_CELL + INPUT_GAP; // 27px * 8 = 216px
const INPUT_RIGHT_X = INPUT_ORIGIN_X + GRID_SIZE * INPUT_STEP - INPUT_GAP;

const HIDDEN_X = 428;
const HIDDEN_START_Y = 58;
const HIDDEN_GAP_Y = 71;
const HIDDEN_BOX = 48; // renders 8x8 weight heatmap inside!

const OUTPUT_X = 668;
const OUTPUT_YS = [166, 304];
const OUTPUT_R = 38;

function weightColor(w: number, alpha = 0.85): string {
	return w >= 0
		? `rgba(2, 132, 199, ${alpha})` // Cerulean blue for positive (+w)
		: `rgba(220, 38, 38, ${alpha})`; // Coral red for negative (-w)
}

function heatmapCellColor(w: number, maxAbs: number): string {
	const norm = Math.min(1, Math.abs(w) / Math.max(0.25, maxAbs));
	const alpha = 0.08 + norm * 0.86;
	return w >= 0
		? `rgba(2, 132, 199, ${alpha.toFixed(2)})`
		: `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
}

export function NetworkGraph(props: NetworkGraphProps) {
	// Determine which input -> hidden edges to highlight so the diagram is always legible
	const inputToHiddenEdges = createMemo(() => {
		const sel = props.selectedNeuron;
		const w1 = props.weights.w1;
		const pixels = props.trace.inputPixels;
		const edges: {
			inputIdx: number;
			hiddenIdx: number;
			weight: number;
			contribution: number;
			x1: number;
			y1: number;
			x2: number;
			y2: number;
		}[] = [];

		const cellCenter = (idx: number) => {
			const r = Math.floor(idx / GRID_SIZE);
			const c = idx % GRID_SIZE;
			return {
				x: INPUT_ORIGIN_X + c * INPUT_STEP + INPUT_CELL / 2,
				y: INPUT_ORIGIN_Y + r * INPUT_STEP + INPUT_CELL / 2,
			};
		};

		const hiddenLeft = (h: number) => ({
			x: HIDDEN_X - HIDDEN_BOX / 2 - 4,
			y: HIDDEN_START_Y + h * HIDDEN_GAP_Y,
		});

		if (sel.layer === 'input') {
			const start = cellCenter(sel.index);
			for (let h = 0; h < HIDDEN_SIZE; h++) {
				const w = w1[h]?.[sel.index] ?? 0;
				const end = hiddenLeft(h);
				edges.push({
					inputIdx: sel.index,
					hiddenIdx: h,
					weight: w,
					contribution: w * (pixels[sel.index] ?? 0),
					x1: start.x,
					y1: start.y,
					x2: end.x,
					y2: end.y,
				});
			}
			return edges;
		}

		// For hidden or output selection, pick the target hidden neuron(s) and show strongest input weights
		const targetHidden =
			sel.layer === 'hidden'
				? sel.index
				: (() => {
						// Pick hidden neuron with highest |w2| into this output
						let best = 0;
						let bestAbs = -1;
						for (let h = 0; h < HIDDEN_SIZE; h++) {
							const absW = Math.abs(props.weights.w2[sel.index]?.[h] ?? 0);
							if (absW > bestAbs) {
								bestAbs = absW;
								best = h;
							}
						}
						return best;
					})();

		const row = w1[targetHidden] ?? [];
		const scored = row.map((w, idx) => ({
			idx,
			w,
			score: Math.abs(w) * (0.35 + (pixels[idx] ?? 0)),
		}));
		scored.sort((a, b) => b.score - a.score);
		const top = scored.slice(0, 14);
		const end = hiddenLeft(targetHidden);

		for (const item of top) {
			const start = cellCenter(item.idx);
			edges.push({
				inputIdx: item.idx,
				hiddenIdx: targetHidden,
				weight: item.w,
				contribution: item.w * (pixels[item.idx] ?? 0),
				x1: start.x,
				y1: start.y,
				x2: end.x,
				y2: end.y,
			});
		}

		return edges;
	});

	// All 12 Hidden -> Output synapses
	const hiddenToOutputEdges = createMemo(() => {
		const w2 = props.weights.w2;
		const hiddenA = props.trace.hiddenA;
		const sel = props.selectedNeuron;
		const edges: {
			hiddenIdx: number;
			outputIdx: number;
			weight: number;
			signal: number;
			highlighted: boolean;
			x1: number;
			y1: number;
			x2: number;
			y2: number;
		}[] = [];

		for (let h = 0; h < HIDDEN_SIZE; h++) {
			const y1 = HIDDEN_START_Y + h * HIDDEN_GAP_Y;
			const x1 = HIDDEN_X + HIDDEN_BOX / 2 + 4;
			for (let o = 0; o < OUTPUT_SIZE; o++) {
				const w = w2[o]?.[h] ?? 0;
				const y2 = OUTPUT_YS[o];
				const x2 = OUTPUT_X - OUTPUT_R - 4;
				const highlighted =
					(sel.layer === 'hidden' && sel.index === h) ||
					(sel.layer === 'output' && sel.index === o);
				edges.push({
					hiddenIdx: h,
					outputIdx: o,
					weight: w,
					signal: w * (hiddenA[h] ?? 0),
					highlighted,
					x1,
					y1,
					x2,
					y2,
				});
			}
		}
		return edges;
	});

	const hiddenMaxAbs = createMemo(() => {
		return props.weights.w1.map((row) =>
			Math.max(0.25, ...row.map((v) => Math.abs(v))),
		);
	});

	const pixelIndices = Array.from(
		{ length: GRID_SIZE * GRID_SIZE },
		(_, i) => i,
	);
	const hiddenIndices = Array.from({ length: HIDDEN_SIZE }, (_, i) => i);
	const outputIndices = [0, 1];

	return (
		<section class="panel network-panel" id="network-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">Interactive Neural Network</h2>
					<p class="panel-subtitle">
						Click any input pixel, hidden filter (H1–H6), or output neuron to
						inspect its math and learned pattern
					</p>
				</div>
				<button
					type="button"
					class={['btn-secondary', { active: props.showEdgeLabels }]}
					aria-pressed={props.showEdgeLabels ? 'true' : 'false'}
					onClick={() => props.onToggleEdgeLabels()}
				>
					{props.showEdgeLabels ? 'Hide Edge Weights' : 'Show Edge Weights'}
				</button>
			</div>

			<div class="network-legend" aria-label="Weight color legend">
				<span class="legend-item">
					<span class="swatch swatch-pos" aria-hidden="true" />
					Positive weight (+w excites)
				</span>
				<span class="legend-sep" aria-hidden="true">
					·
				</span>
				<span class="legend-item">
					<span class="swatch swatch-neg" aria-hidden="true" />
					Negative weight (-w inhibits)
				</span>
				<span class="legend-sep" aria-hidden="true">
					·
				</span>
				<span class="legend-item">Line thickness = weight strength |w|</span>
			</div>

			<div class="svg-wrapper">
				<svg
					class="network-svg"
					viewBox={`0 0 ${SVG_W} ${SVG_H}`}
					role="img"
					aria-label="Interactive 64 to 6 to 2 neural network graph for handwritten 0 and 1 classification"
				>
					{/* Column titles */}
					<text
						x={INPUT_ORIGIN_X + (INPUT_RIGHT_X - INPUT_ORIGIN_X) / 2}
						y={26}
						text-anchor="middle"
						class="svg-col-title"
					>
						Input Layer (8×8 = 64 Pixels)
					</text>
					<text x={HIDDEN_X} y={26} text-anchor="middle" class="svg-col-title">
						Hidden Layer (6 Feature Neurons)
					</text>
					<text x={OUTPUT_X} y={26} text-anchor="middle" class="svg-col-title">
						Output Layer (0 vs 1)
					</text>

					{/* Soft backing frame behind 8x8 input grid */}
					<rect
						x={INPUT_ORIGIN_X - 10}
						y={INPUT_ORIGIN_Y - 10}
						width={INPUT_RIGHT_X - INPUT_ORIGIN_X + 20}
						height={GRID_SIZE * INPUT_STEP - INPUT_GAP + 20}
						rx={10}
						class="svg-input-frame"
					/>

					{/* Input -> Hidden edges (for currently inspected neuron) */}
					<g class="edges-input-hidden">
						<For each={inputToHiddenEdges()}>
							{(edge) => {
								const mag = Math.min(1, Math.abs(edge.weight) / 1.4);
								const strokeW = 1 + mag * 3.2;
								const alpha = 0.25 + mag * 0.65;
								const cx = (edge.x1 + edge.x2) / 2;
								const pathD = `M ${edge.x1} ${edge.y1} C ${cx} ${edge.y1}, ${cx} ${edge.y2}, ${edge.x2} ${edge.y2}`;
								return (
									<path
										d={pathD}
										fill="none"
										stroke={weightColor(edge.weight, alpha)}
										stroke-width={strokeW.toFixed(2)}
										class="synapse-path"
									/>
								);
							}}
						</For>
					</g>

					{/* Hidden -> Output edges (all 12 synapses) */}
					<g class="edges-hidden-output">
						<For each={hiddenToOutputEdges()}>
							{(edge) => {
								const mag = Math.min(1, Math.abs(edge.weight) / 2.4);
								const strokeW = edge.highlighted
									? 1.8 + mag * 4.4
									: 1 + mag * 2.8;
								const alpha = edge.highlighted
									? 0.45 + mag * 0.55
									: 0.16 + mag * 0.44;
								const cx1 = edge.x1 + (edge.x2 - edge.x1) * 0.45;
								const cx2 = edge.x1 + (edge.x2 - edge.x1) * 0.55;
								const pathD = `M ${edge.x1} ${edge.y1} C ${cx1} ${edge.y1}, ${cx2} ${edge.y2}, ${edge.x2} ${edge.y2}`;
								const midX = edge.x1 + (edge.x2 - edge.x1) * 0.52;
								const midY =
									edge.y1 +
									(edge.y2 - edge.y1) * 0.52 +
									(edge.outputIdx === 0 ? -6 : 10);
								return (
									<g>
										<path
											d={pathD}
											fill="none"
											stroke={weightColor(edge.weight, alpha)}
											stroke-width={strokeW.toFixed(2)}
											class={[
												'synapse-path',
												{
													'synapse-pulse':
														props.pulseTick > 0 && edge.highlighted,
												},
											]}
										/>
										<Show when={props.showEdgeLabels || edge.highlighted}>
											<rect
												x={midX - 21}
												y={midY - 9}
												width={42}
												height={16}
												rx={4}
												class="edge-label-bg"
											/>
											<text
												x={midX}
												y={midY + 3}
												text-anchor="middle"
												class={[
													'edge-label-text',
													edge.weight >= 0 ? 'pos-text' : 'neg-text',
												]}
											>
												{edge.weight >= 0 ? '+' : ''}
												{edge.weight.toFixed(2)}
											</text>
										</Show>
									</g>
								);
							}}
						</For>
					</g>

					{/* Input layer: 64 clickable 8x8 pixels */}
					<g class="layer-input">
						<For each={pixelIndices}>
							{(idx) => {
								const r = Math.floor(idx / GRID_SIZE);
								const c = idx % GRID_SIZE;
								const x = INPUT_ORIGIN_X + c * INPUT_STEP;
								const y = INPUT_ORIGIN_Y + r * INPUT_STEP;
								const val = () => props.trace.inputPixels[idx] ?? 0;
								const isSelected = () =>
									props.selectedNeuron.layer === 'input' &&
									props.selectedNeuron.index === idx;
								return (
									<g
										class="svg-clickable"
										tabindex="0"
										role="button"
										aria-label={`Input neuron row ${r + 1} col ${c + 1}, brightness ${val().toFixed(2)}`}
										onClick={() =>
											props.onSelectNeuron({ layer: 'input', index: idx })
										}
										onKeyDown={(e) => {
											if (e.key === 'Enter' || e.key === ' ') {
												e.preventDefault();
												props.onSelectNeuron({ layer: 'input', index: idx });
											}
										}}
									>
										<rect
											x={x}
											y={y}
											width={INPUT_CELL}
											height={INPUT_CELL}
											rx={4}
											fill={`rgba(15, 23, 42, ${(0.04 + val() * 0.92).toFixed(2)})`}
											stroke={isSelected() ? '#0284c7' : '#cbd5e1'}
											stroke-width={isSelected() ? 2.5 : 1}
										/>
									</g>
								);
							}}
						</For>
						<text
							x={INPUT_ORIGIN_X + (INPUT_RIGHT_X - INPUT_ORIGIN_X) / 2}
							y={INPUT_ORIGIN_Y + GRID_SIZE * INPUT_STEP + 24}
							text-anchor="middle"
							class="svg-helper-note"
						>
							Click any pixel to inspect x[r, c]
						</text>
					</g>

					{/* Hidden layer: 6 neurons, each displaying its live 8x8 learned weight filter */}
					<g class="layer-hidden">
						<For each={hiddenIndices}>
							{(h) => {
								const cy = HIDDEN_START_Y + h * HIDDEN_GAP_Y;
								const boxX = HIDDEN_X - HIDDEN_BOX / 2;
								const boxY = cy - HIDDEN_BOX / 2;
								const miniCell = HIDDEN_BOX / GRID_SIZE; // 6px
								const act = () => props.trace.hiddenA[h] ?? 0;
								const isSelected = () =>
									props.selectedNeuron.layer === 'hidden' &&
									props.selectedNeuron.index === h;
								const wTo0 = () => props.weights.w2[0]?.[h] ?? 0;
								const wTo1 = () => props.weights.w2[1]?.[h] ?? 0;
								const leanLabel = () => {
									const diff = wTo1() - wTo0();
									if (Math.abs(diff) < 0.25) return 'neutral';
									return diff > 0 ? '→ 1' : '→ 0';
								};
								return (
									<g
										class="svg-clickable"
										tabindex="0"
										role="button"
										aria-label={`Hidden neuron H${h + 1}, activation ${act().toFixed(2)}`}
										onClick={() =>
											props.onSelectNeuron({ layer: 'hidden', index: h })
										}
										onKeyDown={(e) => {
											if (e.key === 'Enter' || e.key === ' ') {
												e.preventDefault();
												props.onSelectNeuron({ layer: 'hidden', index: h });
											}
										}}
									>
										{/* Selection halo */}
										<Show when={isSelected()}>
											<rect
												x={boxX - 5}
												y={boxY - 5}
												width={HIDDEN_BOX + 10}
												height={HIDDEN_BOX + 10}
												rx={10}
												fill="rgba(2, 132, 199, 0.1)"
												stroke="#0284c7"
												stroke-width={2}
											/>
										</Show>

										{/* White backdrop for 8x8 weight filter */}
										<rect
											x={boxX}
											y={boxY}
											width={HIDDEN_BOX}
											height={HIDDEN_BOX}
											rx={6}
											fill="#ffffff"
											stroke={isSelected() ? '#0284c7' : '#94a3b8'}
											stroke-width={isSelected() ? 2 : 1.2}
										/>

										{/* 8x8 mini weight heatmap inside the hidden neuron */}
										<For each={pixelIndices}>
											{(pIdx) => {
												const pr = Math.floor(pIdx / GRID_SIZE);
												const pc = pIdx % GRID_SIZE;
												const wVal = () => props.weights.w1[h]?.[pIdx] ?? 0;
												const maxAbs = () => hiddenMaxAbs()[h] ?? 0.5;
												return (
													<rect
														x={boxX + pc * miniCell + 0.5}
														y={boxY + pr * miniCell + 0.5}
														width={miniCell - 1}
														height={miniCell - 1}
														fill={heatmapCellColor(wVal(), maxAbs())}
													/>
												);
											}}
										</For>

										{/* Label + activation on the left of the node */}
										<text
											x={boxX - 10}
											y={cy - 4}
											text-anchor="end"
											class={['svg-node-id', { selected: isSelected() }]}
										>
											H{h + 1}
										</text>
										<text
											x={boxX - 10}
											y={cy + 12}
											text-anchor="end"
											class="svg-node-metric"
										>
											a={act().toFixed(2)}
										</text>

										{/* Activation vertical gauge bar on right edge of box */}
										<rect
											x={boxX + HIDDEN_BOX + 5}
											y={boxY}
											width={5}
											height={HIDDEN_BOX}
											rx={2.5}
											fill="#e2e8f0"
										/>
										<rect
											x={boxX + HIDDEN_BOX + 5}
											y={boxY + HIDDEN_BOX * (1 - act())}
											width={5}
											height={HIDDEN_BOX * act()}
											rx={2.5}
											fill="#0f172a"
										/>

										{/* Subtle lean label */}
										<text
											x={boxX + HIDDEN_BOX + 16}
											y={cy + 4}
											text-anchor="start"
											class="svg-lean-label"
										>
											{leanLabel()}
										</text>
									</g>
								);
							}}
						</For>
					</g>

					{/* Output layer: 2 decision neurons (0 and 1) */}
					<g class="layer-output">
						<For each={outputIndices}>
							{(o) => {
								const cy = OUTPUT_YS[o];
								const prob = () => props.trace.probs[o] ?? 0.5;
								const isWinner = () => props.trace.predicted === o;
								const isSelected = () =>
									props.selectedNeuron.layer === 'output' &&
									props.selectedNeuron.index === o;
								const strokeColor = () => {
									if (isSelected()) return '#0284c7';
									if (isWinner()) return o === 0 ? '#4338ca' : '#059669';
									return '#cbd5e1';
								};
								const fillTint = () => {
									if (o === 0)
										return `rgba(67, 56, 202, ${(0.06 + prob() * 0.2).toFixed(2)})`;
									return `rgba(5, 150, 105, ${(0.06 + prob() * 0.2).toFixed(2)})`;
								};
								return (
									<g
										class="svg-clickable"
										tabindex="0"
										role="button"
										aria-label={`Output neuron for digit ${o}, probability ${Math.round(prob() * 100)} percent`}
										onClick={() =>
											props.onSelectNeuron({ layer: 'output', index: o })
										}
										onKeyDown={(e) => {
											if (e.key === 'Enter' || e.key === ' ') {
												e.preventDefault();
												props.onSelectNeuron({ layer: 'output', index: o });
											}
										}}
									>
										<Show when={isSelected()}>
											<circle
												cx={OUTPUT_X}
												cy={cy}
												r={OUTPUT_R + 7}
												fill="rgba(2, 132, 199, 0.08)"
												stroke="#0284c7"
												stroke-width={2}
											/>
										</Show>
										<circle cx={OUTPUT_X} cy={cy} r={OUTPUT_R} fill="#ffffff" />
										<circle
											cx={OUTPUT_X}
											cy={cy}
											r={OUTPUT_R}
											fill={fillTint()}
											stroke={strokeColor()}
											stroke-width={isSelected() || isWinner() ? 2.8 : 1.5}
										/>
										<text
											x={OUTPUT_X}
											y={cy - 2}
											text-anchor="middle"
											class="svg-output-digit"
										>
											{o}
										</text>
										<text
											x={OUTPUT_X}
											y={cy + 18}
											text-anchor="middle"
											class="svg-output-prob"
										>
											{Math.round(prob() * 100)}%
										</text>
										<text
											x={OUTPUT_X}
											y={cy + OUTPUT_R + 18}
											text-anchor="middle"
											class={['svg-output-status', { winner: isWinner() }]}
										>
											{isWinner() ? `Predicted "${o}"` : `Class "${o}"`}
										</text>
									</g>
								);
							}}
						</For>
					</g>
				</svg>
			</div>
		</section>
	);
}

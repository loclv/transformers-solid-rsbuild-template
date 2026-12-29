import {
	ArcElement,
	BarController,
	BarElement,
	CategoryScale,
	Chart,
	DoughnutController,
	Legend,
	LinearScale,
	Tooltip,
	type ChartConfiguration,
} from 'chart.js';
import { createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import { GRID_SIZE, type TrainingSample } from '../ml/dataset';
import { formatPercent } from '../ml/visuals';

Chart.register(
	ArcElement,
	BarController,
	BarElement,
	CategoryScale,
	DoughnutController,
	Legend,
	LinearScale,
	Tooltip,
);

interface DatasetAnalyticsProps {
	samples: TrainingSample[];
}

type DistributionMode = 'columns' | 'rows' | 'intensity';

const ZERO_FILL = 'rgba(67, 56, 202, 0.82)';
const ZERO_STROKE = '#4338ca';
const ONE_FILL = 'rgba(5, 150, 105, 0.82)';
const ONE_STROKE = '#059669';
const MONO_FONT = "'IBM Plex Mono', ui-monospace, monospace";

function computeProfile(
	samples: readonly TrainingSample[],
	axis: 'columns' | 'rows',
): number[] {
	const totals = new Array<number>(GRID_SIZE).fill(0);
	if (samples.length === 0) return totals;

	for (const sample of samples) {
		for (let r = 0; r < GRID_SIZE; r++) {
			for (let c = 0; c < GRID_SIZE; c++) {
				const v = sample.pixels[r * GRID_SIZE + c] ?? 0;
				totals[axis === 'columns' ? c : r] += v;
			}
		}
	}

	const denom = samples.length * GRID_SIZE;
	return totals.map((sum) => Number(((sum / denom) * 100).toFixed(1)));
}

function computeIntensityHistogram(
	samples: readonly TrainingSample[],
): number[] {
	// Buckets: Blank (0-0.1), Light (0.1-0.4), Medium (0.4-0.75), Solid (0.75-1.0)
	const counts = [0, 0, 0, 0];
	if (samples.length === 0) return counts;

	let totalPixels = 0;
	for (const sample of samples) {
		for (const px of sample.pixels) {
			if (px < 0.1) counts[0]++;
			else if (px < 0.4) counts[1]++;
			else if (px < 0.75) counts[2]++;
			else counts[3]++;
			totalPixels++;
		}
	}

	return counts.map((c) =>
		Number(((c / Math.max(1, totalPixels)) * 100).toFixed(1)),
	);
}

export function DatasetAnalytics(props: DatasetAnalyticsProps) {
	const [distMode, setDistMode] = createSignal<DistributionMode>('columns');
	const [balanceCanvas, setBalanceCanvas] = createSignal<
		HTMLCanvasElement | undefined
	>(undefined);
	const [distCanvas, setDistCanvas] = createSignal<
		HTMLCanvasElement | undefined
	>(undefined);

	const stats = createMemo(() => {
		const zeros: TrainingSample[] = [];
		const ones: TrainingSample[] = [];
		let studentZeros = 0;
		let studentOnes = 0;

		for (const sample of props.samples) {
			if (sample.label === 0) {
				zeros.push(sample);
				if (sample.source === 'student') studentZeros++;
			} else {
				ones.push(sample);
				if (sample.source === 'student') studentOnes++;
			}
		}

		const total = props.samples.length;
		const zeroRatio = total > 0 ? zeros.length / total : 0.5;
		const skew = Math.abs(zeroRatio - 0.5);

		const balanceStatus =
			total === 0
				? { ok: false, text: 'Empty dataset — add 0 and 1 drawings above' }
				: zeros.length === 0 || ones.length === 0
					? {
							ok: false,
							text: `▲ Missing Digit ${zeros.length === 0 ? '0' : '1'} examples`,
						}
					: skew <= 0.12
						? {
								ok: true,
								text: `✓ Well balanced (${formatPercent(zeros.length, total)} vs ${formatPercent(ones.length, total)})`,
							}
						: {
								ok: false,
								text: `▲ Skewed toward Digit ${zeros.length > ones.length ? '0' : '1'} — may bias weights`,
							};

		// Average ink coverage (% of canvas filled) for each class
		const avgInk = (list: TrainingSample[]) => {
			if (list.length === 0) return 0;
			let sum = 0;
			for (const s of list) {
				for (const p of s.pixels) sum += p;
			}
			return Math.round((sum / (list.length * GRID_SIZE * GRID_SIZE)) * 100);
		};

		return {
			zeros,
			ones,
			total,
			studentZeros,
			studentOnes,
			balanceStatus,
			avgInkZero: avgInk(zeros),
			avgInkOne: avgInk(ones),
		};
	});

	const distributionData = createMemo(() => {
		const mode = distMode();
		const { zeros, ones } = stats();
		if (mode === 'columns') {
			return {
				labels: [
					'Col 1',
					'Col 2',
					'Col 3',
					'Col 4',
					'Col 5',
					'Col 6',
					'Col 7',
					'Col 8',
				],
				yTitle: 'Avg Ink %',
				zeroSeries: computeProfile(zeros, 'columns'),
				oneSeries: computeProfile(ones, 'columns'),
				caption:
					'Digit 0 forms two outer wall peaks (Cols 2 & 7) with a hollow center; Digit 1 spikes sharply in the center (Cols 4 & 5).',
			};
		}
		if (mode === 'rows') {
			return {
				labels: [
					'Row 1',
					'Row 2',
					'Row 3',
					'Row 4',
					'Row 5',
					'Row 6',
					'Row 7',
					'Row 8',
				],
				yTitle: 'Avg Ink %',
				zeroSeries: computeProfile(zeros, 'rows'),
				oneSeries: computeProfile(ones, 'rows'),
				caption:
					'Compares top-to-bottom ink density across all 8 rows — top/bottom arches of 0 vs full vertical stem of 1.',
			};
		}
		return {
			labels: [
				'Blank (0–0.1)',
				'Soft (0.1–0.4)',
				'Mid (0.4–0.75)',
				'Solid (0.75–1)',
			],
			yTitle: '% of Pixels',
			zeroSeries: computeIntensityHistogram(zeros),
			oneSeries: computeIntensityHistogram(ones),
			caption:
				'Shows what percentage of each 8×8 grid falls into blank, soft edge, medium, or solid ink intensity.',
		};
	});

	// Chart.js Instance 1: Class Balance Doughnut
	let balanceChart: Chart<'doughnut'> | null = null;
	let balanceHost: HTMLCanvasElement | null = null;

	createEffect(
		() => ({
			el: balanceCanvas(),
			zeroCount: stats().zeros.length,
			oneCount: stats().ones.length,
		}),
		({ el, zeroCount, oneCount }) => {
			if (!el) return;
			const counts = zeroCount + oneCount > 0 ? [zeroCount, oneCount] : [1, 1];
			const bg =
				zeroCount + oneCount > 0
					? [ZERO_FILL, ONE_FILL]
					: ['#e2e8f0', '#e2e8f0'];
			const border =
				zeroCount + oneCount > 0
					? [ZERO_STROKE, ONE_STROKE]
					: ['#cbd5e1', '#cbd5e1'];

			if (balanceHost !== el || !balanceChart) {
				balanceChart?.destroy();
				const config: ChartConfiguration<'doughnut'> = {
					type: 'doughnut',
					data: {
						labels: ['Digit 0', 'Digit 1'],
						datasets: [
							{
								data: counts,
								backgroundColor: bg,
								borderColor: border,
								borderWidth: 1.5,
								hoverOffset: 4,
							},
						],
					},
					options: {
						responsive: true,
						maintainAspectRatio: false,
						cutout: '64%',
						animation: { duration: 180 },
						plugins: {
							legend: { display: false },
							tooltip: {
								backgroundColor: '#0f172a',
								titleFont: { family: MONO_FONT, size: 11 },
								bodyFont: { family: MONO_FONT, size: 12 },
								callbacks: {
									label: (ctx) => {
										const total = zeroCount + oneCount;
										const val = ctx.parsed;
										if (total === 0) return ' 0 samples';
										return ` ${val} samples (${Math.round((val / total) * 100)}%)`;
									},
								},
							},
						},
					},
				};
				balanceChart = new Chart(el, config);
				balanceHost = el;
			} else {
				balanceChart.data.datasets[0].data = counts;
				balanceChart.data.datasets[0].backgroundColor = bg;
				balanceChart.data.datasets[0].borderColor = border;
				balanceChart.update('none');
			}
		},
	);

	// Chart.js Instance 2: Pixel Distribution Grouped Bar Chart
	let distChart: Chart<'bar'> | null = null;
	let distHost: HTMLCanvasElement | null = null;

	createEffect(
		() => ({
			el: distCanvas(),
			dist: distributionData(),
		}),
		({ el, dist }) => {
			if (!el) return;
			if (distHost !== el || !distChart) {
				distChart?.destroy();
				const config: ChartConfiguration<'bar'> = {
					type: 'bar',
					data: {
						labels: dist.labels,
						datasets: [
							{
								label: 'Digit 0',
								data: dist.zeroSeries,
								backgroundColor: ZERO_FILL,
								borderColor: ZERO_STROKE,
								borderWidth: 1,
								borderRadius: 4,
							},
							{
								label: 'Digit 1',
								data: dist.oneSeries,
								backgroundColor: ONE_FILL,
								borderColor: ONE_STROKE,
								borderWidth: 1,
								borderRadius: 4,
							},
						],
					},
					options: {
						responsive: true,
						maintainAspectRatio: false,
						animation: { duration: 180 },
						interaction: { mode: 'index', intersect: false },
						scales: {
							x: {
								grid: { display: false },
								ticks: {
									color: '#64748b',
									font: { family: MONO_FONT, size: 11 },
								},
							},
							y: {
								beginAtZero: true,
								suggestedMax: 80,
								grid: { color: '#e2e8f0' },
								ticks: {
									color: '#64748b',
									font: { family: MONO_FONT, size: 11 },
									callback: (v) => `${v}%`,
								},
							},
						},
						plugins: {
							legend: {
								position: 'top',
								align: 'end',
								labels: {
									boxWidth: 10,
									boxHeight: 10,
									color: '#334155',
									font: { family: "'DM Sans', sans-serif", size: 12 },
								},
							},
							tooltip: {
								backgroundColor: '#0f172a',
								titleFont: { family: MONO_FONT, size: 11 },
								bodyFont: { family: MONO_FONT, size: 12 },
								callbacks: {
									label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y}%`,
								},
							},
						},
					},
				};
				distChart = new Chart(el, config);
				distHost = el;
			} else {
				distChart.data.labels = dist.labels;
				distChart.data.datasets[0].data = dist.zeroSeries;
				distChart.data.datasets[1].data = dist.oneSeries;
				distChart.update('none');
			}
		},
	);

	onCleanup(() => {
		balanceChart?.destroy();
		distChart?.destroy();
		balanceChart = null;
		distChart = null;
		balanceHost = null;
		distHost = null;
	});

	return (
		<div
			class="dataset-analytics"
			aria-label="Dataset balance and pixel distribution charts"
		>
			{/* Left: Class Balance Doughnut */}
			<div class="analytics-card">
				<div class="mini-label-row">
					<span class="section-kicker">Class Balance (Chart.js)</span>
					<span class="mono-meta">{stats().total} total</span>
				</div>

				<div class="balance-chart-row">
					<div class="doughnut-wrap">
						<canvas
							ref={setBalanceCanvas}
							aria-label={`Class balance chart: ${stats().zeros.length} digit 0 samples and ${stats().ones.length} digit 1 samples`}
						/>
						<div class="doughnut-center" aria-hidden="true">
							<span class="mono-val">
								{stats().zeros.length}:{stats().ones.length}
							</span>
							<span class="doughnut-sub">0 vs 1</span>
						</div>
					</div>

					<div class="balance-details">
						<div class="formula-row">
							<span class="legend-item">
								<span class="swatch swatch-zero" aria-hidden="true" />
								Digit 0
							</span>
							<span class="mono-val">
								{stats().zeros.length} (
								{formatPercent(stats().zeros.length, stats().total)})
							</span>
						</div>
						<div class="formula-row">
							<span class="legend-item">
								<span class="swatch swatch-acc" aria-hidden="true" />
								Digit 1
							</span>
							<span class="mono-val">
								{stats().ones.length} (
								{formatPercent(stats().ones.length, stats().total)})
							</span>
						</div>
						<div class="divider" />
						<div class="formula-row">
							<span>Avg ink coverage</span>
							<span class="mono-meta">
								0: {stats().avgInkZero}% · 1: {stats().avgInkOne}%
							</span>
						</div>
						<div class="formula-row">
							<span>Added by student</span>
							<span class="mono-meta">
								{stats().studentZeros} zeros · {stats().studentOnes} ones
							</span>
						</div>
					</div>
				</div>

				<p
					class={[
						'balance-status-text',
						stats().balanceStatus.ok ? 'status-ok' : 'status-warn',
					]}
				>
					{stats().balanceStatus.text}
				</p>
			</div>

			{/* Right: Spatial Pixel Distribution Bar Chart */}
			<div class="analytics-card">
				<div class="panel-header">
					<div>
						<span class="section-kicker">
							Pixel Distribution: Digit 0 vs Digit 1 (Chart.js)
						</span>
					</div>
					<div
						class="tool-group"
						role="group"
						aria-label="Pixel distribution view"
					>
						<button
							type="button"
							class={['seg-btn', { active: distMode() === 'columns' }]}
							aria-pressed={distMode() === 'columns' ? 'true' : 'false'}
							onClick={() => setDistMode('columns')}
						>
							Columns (X)
						</button>
						<button
							type="button"
							class={['seg-btn', { active: distMode() === 'rows' }]}
							aria-pressed={distMode() === 'rows' ? 'true' : 'false'}
							onClick={() => setDistMode('rows')}
						>
							Rows (Y)
						</button>
						<button
							type="button"
							class={['seg-btn', { active: distMode() === 'intensity' }]}
							aria-pressed={distMode() === 'intensity' ? 'true' : 'false'}
							onClick={() => setDistMode('intensity')}
						>
							Intensity
						</button>
					</div>
				</div>

				<div class="bar-chart-wrap">
					<canvas
						ref={setDistCanvas}
						aria-label="Chart.js bar chart comparing pixel distribution between digit 0 and digit 1 training samples"
					/>
				</div>

				<p class="helper-caption">{distributionData().caption}</p>
			</div>
		</div>
	);
}

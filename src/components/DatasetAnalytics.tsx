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
import { useI18n, type TranslationDictionary } from '../i18n';
import { GRID_SIZE, type TrainingSample } from '../ml/dataset';
import { formatPercent } from '../ml/visuals';
import { BarChartColsIcon, BarChartRowsIcon, SlidersIcon } from './Icons';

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
				const idx = axis === 'columns' ? c : r;
				totals[idx] = (totals[idx] ?? 0) + v;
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
	const counts: [number, number, number, number] = [0, 0, 0, 0];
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
	const { t } = useI18n();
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
		const copy = t().datasetAnalytics;

		const balanceStatus =
			total === 0
				? { ok: false, text: copy.statusEmpty }
				: zeros.length === 0 || ones.length === 0
					? {
							ok: false,
							text: copy.statusMissing(zeros.length === 0 ? 0 : 1),
						}
					: skew <= 0.12
						? {
								ok: true,
								text: copy.statusBalanced(
									formatPercent(zeros.length, total),
									formatPercent(ones.length, total),
								),
							}
						: {
								ok: false,
								text: copy.statusSkewed(zeros.length > ones.length ? 0 : 1),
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
		const copy = t().datasetAnalytics;
		if (mode === 'columns') {
			return {
				labels: Array.from({ length: GRID_SIZE }, (_, i) =>
					copy.colLabel(i + 1),
				),
				zeroSeries: computeProfile(zeros, 'columns'),
				oneSeries: computeProfile(ones, 'columns'),
				caption: copy.captionColumns,
			};
		}
		if (mode === 'rows') {
			return {
				labels: Array.from({ length: GRID_SIZE }, (_, i) =>
					copy.rowLabel(i + 1),
				),
				zeroSeries: computeProfile(zeros, 'rows'),
				oneSeries: computeProfile(ones, 'rows'),
				caption: copy.captionRows,
			};
		}
		return {
			labels: [...copy.intensityLabels],
			zeroSeries: computeIntensityHistogram(zeros),
			oneSeries: computeIntensityHistogram(ones),
			caption: copy.captionIntensity,
		};
	});

	// Chart.js Instance 1: Class Balance Doughnut
	// Keep live refs so Chart.js tooltip callbacks never read stale counts or stale locale copy
	let balanceChart: Chart<'doughnut'> | null = null;
	let balanceHost: HTMLCanvasElement | null = null;
	let liveBalanceTotal = 0;
	let liveDict: TranslationDictionary | null = null;

	createEffect(
		() => ({
			el: balanceCanvas(),
			zeroCount: stats().zeros.length,
			oneCount: stats().ones.length,
			dict: t(),
		}),
		({ el, zeroCount, oneCount, dict }) => {
			if (!el) return;
			liveBalanceTotal = zeroCount + oneCount;
			liveDict = dict;

			const labels = [
				dict.drawingPad.digitLabel(0),
				dict.drawingPad.digitLabel(1),
			];
			const counts = liveBalanceTotal > 0 ? [zeroCount, oneCount] : [1, 1];
			const bg =
				liveBalanceTotal > 0 ? [ZERO_FILL, ONE_FILL] : ['#e2e8f0', '#e2e8f0'];
			const border =
				liveBalanceTotal > 0
					? [ZERO_STROKE, ONE_STROKE]
					: ['#cbd5e1', '#cbd5e1'];

			if (balanceHost !== el || !balanceChart) {
				balanceChart?.destroy();
				const config: ChartConfiguration<'doughnut'> = {
					type: 'doughnut',
					data: {
						labels,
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
										if (!liveDict) return '';
										if (liveBalanceTotal === 0) {
											return liveDict.datasetAnalytics.tooltipZeroSamples;
										}
										const val = ctx.parsed;
										return liveDict.datasetAnalytics.tooltipSamples(
											val,
											Math.round((val / liveBalanceTotal) * 100),
										);
									},
								},
							},
						},
					},
				};
				balanceChart = new Chart(el, config);
				balanceHost = el;
			} else {
				balanceChart.data.labels = labels;
				const balanceDs = balanceChart.data.datasets[0];
				if (balanceDs) {
					balanceDs.data = counts;
					balanceDs.backgroundColor = bg;
					balanceDs.borderColor = border;
				}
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
			digit0Label: t().drawingPad.digitLabel(0),
			digit1Label: t().drawingPad.digitLabel(1),
		}),
		({ el, dist, digit0Label, digit1Label }) => {
			if (!el) return;
			if (distHost !== el || !distChart) {
				distChart?.destroy();
				const config: ChartConfiguration<'bar'> = {
					type: 'bar',
					data: {
						labels: dist.labels,
						datasets: [
							{
								label: digit0Label,
								data: dist.zeroSeries,
								backgroundColor: ZERO_FILL,
								borderColor: ZERO_STROKE,
								borderWidth: 1,
								borderRadius: 4,
							},
							{
								label: digit1Label,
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
				const zeroDs = distChart.data.datasets[0];
				const oneDs = distChart.data.datasets[1];
				if (zeroDs) {
					zeroDs.label = digit0Label;
					zeroDs.data = dist.zeroSeries;
				}
				if (oneDs) {
					oneDs.label = digit1Label;
					oneDs.data = dist.oneSeries;
				}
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
		<div class="dataset-analytics" aria-label={t().datasetAnalytics.regionAria}>
			{/* Left: Class Balance Doughnut */}
			<div class="analytics-card">
				<div class="mini-label-row">
					<span class="section-kicker">
						{t().datasetAnalytics.classBalanceTitle}
					</span>
					<span class="mono-meta">
						{t().datasetAnalytics.totalSamples(stats().total)}
					</span>
				</div>

				<div class="balance-chart-row">
					<div class="doughnut-wrap">
						<canvas
							ref={setBalanceCanvas}
							aria-label={t().datasetAnalytics.balanceChartAria(
								stats().zeros.length,
								stats().ones.length,
							)}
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
								{t().drawingPad.digitLabel(0)}
							</span>
							<span class="mono-val">
								{stats().zeros.length} (
								{formatPercent(stats().zeros.length, stats().total)})
							</span>
						</div>
						<div class="formula-row">
							<span class="legend-item">
								<span class="swatch swatch-acc" aria-hidden="true" />
								{t().drawingPad.digitLabel(1)}
							</span>
							<span class="mono-val">
								{stats().ones.length} (
								{formatPercent(stats().ones.length, stats().total)})
							</span>
						</div>
						<div class="divider" />
						<div class="formula-row">
							<span>{t().datasetAnalytics.avgInkCoverage}</span>
							<span class="mono-meta">
								0: {stats().avgInkZero}% · 1: {stats().avgInkOne}%
							</span>
						</div>
						<div class="formula-row">
							<span>{t().datasetAnalytics.addedByStudent}</span>
							<span class="mono-meta">
								{t().datasetAnalytics.studentCounts(
									stats().studentZeros,
									stats().studentOnes,
								)}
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
							{t().datasetAnalytics.pixelDistTitle}
						</span>
					</div>
					<div
						class="tool-group"
						role="group"
						aria-label={t().datasetAnalytics.distGroupAria}
					>
						<button
							type="button"
							class={['seg-btn', { active: distMode() === 'columns' }]}
							aria-pressed={distMode() === 'columns' ? 'true' : 'false'}
							onClick={() => setDistMode('columns')}
						>
							<BarChartColsIcon size={13} />
							<span>{t().datasetAnalytics.modeColumns}</span>
						</button>
						<button
							type="button"
							class={['seg-btn', { active: distMode() === 'rows' }]}
							aria-pressed={distMode() === 'rows' ? 'true' : 'false'}
							onClick={() => setDistMode('rows')}
						>
							<BarChartRowsIcon size={13} />
							<span>{t().datasetAnalytics.modeRows}</span>
						</button>
						<button
							type="button"
							class={['seg-btn', { active: distMode() === 'intensity' }]}
							aria-pressed={distMode() === 'intensity' ? 'true' : 'false'}
							onClick={() => setDistMode('intensity')}
						>
							<SlidersIcon size={13} />
							<span>{t().datasetAnalytics.modeIntensity}</span>
						</button>
					</div>
				</div>

				<div class="bar-chart-wrap">
					<canvas
						ref={setDistCanvas}
						aria-label={t().datasetAnalytics.barChartAria}
					/>
				</div>

				<p class="helper-caption">{distributionData().caption}</p>
			</div>
		</div>
	);
}

import { createElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import {
	Show,
	createEffect,
	createMemo,
	createSignal,
	onCleanup,
} from 'solid-js';
import { useI18n } from '../i18n';
import type { EpochMetric } from '../ml/network';
import { LossAccuracyRechart, type LossChartMode } from './LossAccuracyRechart';

interface LossAccuracyChartProps {
	history: readonly EpochMetric[];
	isTraining: boolean;
}

const CHART_MODES: readonly LossChartMode[] = ['both', 'loss', 'accuracy'];

function prefersReducedMotion(): boolean {
	if (typeof window === 'undefined' || !window.matchMedia) return false;
	return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/**
 * Dedicated dual-axis line chart panel for Cross-Entropy Loss & Accuracy over epochs.
 * Bridges an isolated Recharts ComposedChart inside SolidJS 2 with smooth transitions.
 */
export function LossAccuracyChart(props: LossAccuracyChartProps) {
	const { t } = useI18n();
	const [mode, setMode] = createSignal<LossChartMode>('both');
	const [hostEl, setHostEl] = createSignal<HTMLDivElement | undefined>(
		undefined,
	);
	const [reducedMotion, setReducedMotion] = createSignal(
		prefersReducedMotion(),
	);

	let reactRoot: Root | null = null;
	let mountedEl: HTMLDivElement | null = null;

	if (typeof window !== 'undefined' && window.matchMedia) {
		const media = window.matchMedia('(prefers-reduced-motion: reduce)');
		const onChange = (event: MediaQueryListEvent) =>
			setReducedMotion(event.matches);
		media.addEventListener('change', onChange);
		onCleanup(() => media.removeEventListener('change', onChange));
	}

	const summaryStats = createMemo(() => {
		const list = props.history;
		const first = list[0];
		const last = list[list.length - 1];
		let bestLoss = last ? last.loss : 0;
		for (const pt of list) {
			if (pt.loss < bestLoss) bestLoss = pt.loss;
		}
		const lossDelta = first && last ? last.loss - first.loss : 0;
		const accDeltaPct =
			first && last ? Math.round((last.accuracy - first.accuracy) * 100) : 0;
		return {
			currentLoss: last ? last.loss : 0,
			lossDelta,
			currentAccPct: last ? Math.round(last.accuracy * 100) : 0,
			accDeltaPct,
			bestLoss,
			startEpoch: first ? first.epoch : 0,
			endEpoch: last ? last.epoch : 0,
			count: list.length,
		};
	});

	const modeLabel = (m: LossChartMode) => {
		const copy = t().trainingLab;
		if (m === 'loss') return copy.chartModeLoss;
		if (m === 'accuracy') return copy.chartModeAccuracy;
		return copy.chartModeBoth;
	};

	const modeIndex = () => CHART_MODES.indexOf(mode());

	createEffect(
		() => ({
			el: hostEl(),
			history: props.history,
			chartMode: mode(),
			training: props.isTraining,
			reduce: reducedMotion(),
			chartCopy: t().trainingLab,
		}),
		({ el, history, chartMode, training, reduce, chartCopy }) => {
			if (!el) return;
			if (mountedEl !== el) {
				reactRoot?.unmount();
				reactRoot = createRoot(el);
				mountedEl = el;
			}
			reactRoot?.render(
				createElement(LossAccuracyRechart, {
					history,
					mode: chartMode,
					isTraining: training,
					reducedMotion: reduce,
					labels: {
						formatEpochTooltip: chartCopy.chartTooltipEpoch,
						lossName: chartCopy.chartTooltipLoss,
						accuracyName: chartCopy.chartTooltipAccuracy,
						deltaLossName: chartCopy.chartTooltipDelta,
						axisEpoch: chartCopy.chartAxisEpoch,
						axisLoss: chartCopy.chartAxisLoss,
						axisAccuracy: chartCopy.chartAxisAccuracy,
						baselineLoss: chartCopy.chartBaselineLoss,
						baselineAcc: chartCopy.chartBaselineAcc,
					},
				}),
			);
		},
	);

	onCleanup(() => {
		reactRoot?.unmount();
		reactRoot = null;
		mountedEl = null;
	});

	return (
		<div class="loss-chart-card">
			<div class="chart-toolbar">
				<div class="chart-metrics-strip" aria-live="polite">
					<div class="chart-stat">
						<span class="chart-stat-label">
							{t().trainingLab.chartMetricLoss}
						</span>
						<span class="chart-stat-value neg-text">
							{summaryStats().currentLoss.toFixed(3)}
							<Show when={summaryStats().count > 1}>
								<span class="chart-stat-delta">
									{summaryStats().lossDelta <= 0 ? '' : '+'}
									{summaryStats().lossDelta.toFixed(3)}
								</span>
							</Show>
						</span>
					</div>
					<div class="chart-stat">
						<span class="chart-stat-label">
							{t().trainingLab.chartMetricAcc}
						</span>
						<span class="chart-stat-value ok-text">
							{summaryStats().currentAccPct}%
							<Show when={summaryStats().count > 1}>
								<span class="chart-stat-delta">
									{summaryStats().accDeltaPct >= 0 ? '+' : ''}
									{summaryStats().accDeltaPct}%
								</span>
							</Show>
						</span>
					</div>
					<div class="chart-stat">
						<span class="chart-stat-label">
							{t().trainingLab.chartMetricBestLoss}
						</span>
						<span class="chart-stat-value">
							{summaryStats().bestLoss.toFixed(3)}
						</span>
					</div>
					<div class="chart-stat">
						<span class="chart-stat-label">
							{t().trainingLab.chartMetricSpan}
						</span>
						<span class="chart-stat-value">
							E{summaryStats().startEpoch}→E{summaryStats().endEpoch}
						</span>
					</div>
				</div>

				<div
					class="chart-mode-switch"
					role="group"
					aria-label={t().trainingLab.chartModeGroupAria}
				>
					<span
						class="chart-mode-thumb"
						aria-hidden="true"
						style={{
							transform: `translateX(${modeIndex() * 100}%)`,
						}}
					/>
					<button
						type="button"
						class={['chart-mode-btn', { active: mode() === 'both' }]}
						aria-pressed={mode() === 'both' ? 'true' : 'false'}
						onClick={() => setMode('both')}
					>
						{modeLabel('both')}
					</button>
					<button
						type="button"
						class={['chart-mode-btn', { active: mode() === 'loss' }]}
						aria-pressed={mode() === 'loss' ? 'true' : 'false'}
						onClick={() => setMode('loss')}
					>
						{modeLabel('loss')}
					</button>
					<button
						type="button"
						class={['chart-mode-btn', { active: mode() === 'accuracy' }]}
						aria-pressed={mode() === 'accuracy' ? 'true' : 'false'}
						onClick={() => setMode('accuracy')}
					>
						{modeLabel('accuracy')}
					</button>
				</div>
			</div>

			<div
				ref={setHostEl}
				class={['recharts-host', `mode-${mode()}`]}
				role="region"
				aria-label={t().trainingLab.chartAria}
			/>

			<Show when={summaryStats().count <= 1}>
				<p class="chart-empty-hint">{t().trainingLab.chartEmptyHint}</p>
			</Show>
		</div>
	);
}

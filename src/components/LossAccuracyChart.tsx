import { createElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { createEffect, createSignal, onCleanup } from 'solid-js';
import type { EpochMetric } from '../ml/network';
import { LossAccuracyRechart } from './LossAccuracyRechart';

interface LossAccuracyChartProps {
	history: readonly EpochMetric[];
}

/**
 * SolidJS 2 bridge component that mounts an isolated Recharts LineChart
 * and updates it cleanly across training epochs without remounting.
 */
export function LossAccuracyChart(props: LossAccuracyChartProps) {
	const [hostEl, setHostEl] = createSignal<HTMLDivElement | undefined>(
		undefined,
	);

	let reactRoot: Root | null = null;
	let mountedEl: HTMLDivElement | null = null;

	createEffect(
		() => ({ el: hostEl(), history: props.history }),
		({ el, history }) => {
			if (!el) return;
			if (mountedEl !== el) {
				reactRoot?.unmount();
				reactRoot = createRoot(el);
				mountedEl = el;
			}
			reactRoot?.render(createElement(LossAccuracyRechart, { history }));
		},
	);

	onCleanup(() => {
		reactRoot?.unmount();
		reactRoot = null;
		mountedEl = null;
	});

	return (
		<div
			ref={setHostEl}
			class="recharts-host"
			role="region"
			aria-label="Recharts line chart of cross-entropy loss and accuracy over training epochs"
		/>
	);
}

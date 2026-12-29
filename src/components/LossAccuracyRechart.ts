import { createElement } from 'react';
import {
	CartesianGrid,
	Line,
	LineChart,
	ResponsiveContainer,
	Tooltip,
	XAxis,
	YAxis,
} from 'recharts';
import type { EpochMetric } from '../ml/network';

export interface LossAccuracyRechartProps {
	history: readonly EpochMetric[];
}

interface ChartDatum {
	epoch: number;
	loss: number;
	accuracyPct: number;
}

const AXIS_TICK_STYLE = {
	fontFamily: "'IBM Plex Mono', ui-monospace, monospace",
	fontSize: 11,
	fill: '#64748b',
};

const TOOLTIP_CONTENT_STYLE = {
	backgroundColor: '#ffffff',
	border: '1px solid #cbd5e1',
	borderRadius: '8px',
	fontFamily: "'IBM Plex Mono', ui-monospace, monospace",
	fontSize: '12px',
	padding: '8px 10px',
	boxShadow: '0 4px 12px rgba(15, 23, 42, 0.08)',
};

export function LossAccuracyRechart(props: LossAccuracyRechartProps) {
	const data: ChartDatum[] = props.history.map((point) => ({
		epoch: point.epoch,
		loss: Number(point.loss.toFixed(4)),
		accuracyPct: Math.round(point.accuracy * 100),
	}));

	const maxLoss = Math.max(
		0.85,
		...data.map((d) => Math.min(2.5, Number((d.loss * 1.15).toFixed(2)))),
	);

	const lineChart = createElement(
		LineChart,
		{
			data,
			margin: { top: 12, right: 12, left: 2, bottom: 4 },
		},
		createElement(CartesianGrid, {
			stroke: '#e2e8f0',
			strokeDasharray: '3 3',
			vertical: false,
		}),
		createElement(XAxis, {
			dataKey: 'epoch',
			tick: AXIS_TICK_STYLE,
			tickLine: false,
			axisLine: { stroke: '#cbd5e1' },
			minTickGap: 20,
			tickFormatter: (val: number) => `E${val}`,
		}),
		createElement(YAxis, {
			yAxisId: 'loss',
			domain: [0, maxLoss],
			width: 42,
			tick: AXIS_TICK_STYLE,
			tickLine: false,
			axisLine: false,
			tickFormatter: (val: number) => val.toFixed(2),
		}),
		createElement(YAxis, {
			yAxisId: 'accuracy',
			orientation: 'right',
			domain: [0, 100],
			width: 40,
			tick: AXIS_TICK_STYLE,
			tickLine: false,
			axisLine: false,
			tickFormatter: (val: number) => `${val}%`,
		}),
		createElement(Tooltip, {
			contentStyle: TOOLTIP_CONTENT_STYLE,
			labelStyle: {
				color: '#0f172a',
				fontWeight: 600,
				marginBottom: '4px',
			},
			labelFormatter: (label) => `Epoch ${String(label)}`,
			formatter: (value, name) => {
				const num = typeof value === 'number' ? value : Number(value ?? 0);
				if (name === 'loss') return [num.toFixed(3), 'Cross-Entropy Loss'];
				return [`${Math.round(num)}%`, 'Accuracy'];
			},
		}),
		createElement(Line, {
			yAxisId: 'loss',
			type: 'monotone',
			dataKey: 'loss',
			name: 'loss',
			stroke: '#dc2626',
			strokeWidth: 2.4,
			dot: data.length <= 2 ? { r: 4, fill: '#dc2626' } : false,
			activeDot: {
				r: 5,
				fill: '#dc2626',
				stroke: '#ffffff',
				strokeWidth: 1.5,
			},
			isAnimationActive: false,
		}),
		createElement(Line, {
			yAxisId: 'accuracy',
			type: 'monotone',
			dataKey: 'accuracyPct',
			name: 'accuracyPct',
			stroke: '#059669',
			strokeWidth: 2,
			strokeDasharray: '5 3',
			dot: data.length <= 2 ? { r: 3.5, fill: '#059669' } : false,
			activeDot: {
				r: 4.5,
				fill: '#059669',
				stroke: '#ffffff',
				strokeWidth: 1.5,
			},
			isAnimationActive: false,
		}),
	);

	return createElement(ResponsiveContainer, {
		width: '100%',
		height: 220,
		children: lineChart,
	});
}

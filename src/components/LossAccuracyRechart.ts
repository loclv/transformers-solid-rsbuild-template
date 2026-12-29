import { createElement, type ReactNode } from 'react';
import {
	Area,
	CartesianGrid,
	ComposedChart,
	Line,
	ReferenceLine,
	ResponsiveContainer,
	Tooltip,
	XAxis,
	YAxis,
} from 'recharts';
import type { EpochMetric } from '../ml/network';

export type LossChartMode = 'both' | 'loss' | 'accuracy';

export interface LossAccuracyChartLabels {
	formatEpochTooltip: (epoch: string) => string;
	lossName: string;
	accuracyName: string;
	deltaLossName: string;
	axisEpoch: string;
	axisLoss: string;
	axisAccuracy: string;
	baselineLoss: string;
	baselineAcc: string;
}

export interface LossAccuracyRechartProps {
	history: readonly EpochMetric[];
	mode: LossChartMode;
	isTraining: boolean;
	reducedMotion: boolean;
	labels: LossAccuracyChartLabels;
}

interface ChartDatum {
	epoch: number;
	loss: number;
	deltaLoss: number;
	accuracyPct: number;
}

interface DotRenderProps {
	cx?: number;
	cy?: number;
	index?: number;
}

const AXIS_TICK_STYLE = {
	fontFamily: "'IBM Plex Mono', ui-monospace, monospace",
	fontSize: 11,
	fill: '#64748b',
};

const AXIS_LABEL_STYLE = {
	fontFamily: "'DM Sans', system-ui, sans-serif",
	fontSize: 11,
	fill: '#64748b',
};

const TOOLTIP_CONTENT_STYLE = {
	backgroundColor: 'rgba(255, 255, 255, 0.96)',
	border: '1px solid #cbd5e1',
	borderRadius: '8px',
	fontFamily: "'IBM Plex Mono', ui-monospace, monospace",
	fontSize: '12px',
	padding: '8px 10px',
	boxShadow: '0 6px 18px rgba(15, 23, 42, 0.08)',
};

const RANDOM_LOSS_BASELINE = Number(Math.LN2.toFixed(3));

function makeEndpointDotRenderer(
	total: number,
	color: string,
	radius: number,
	animatePulse: boolean,
) {
	return (dotProps: DotRenderProps) => {
		const { cx, cy, index } = dotProps;
		if (typeof cx !== 'number' || typeof cy !== 'number') {
			return createElement('g', { key: `empty-${index ?? 0}` });
		}
		const isLast = index === total - 1;
		const isFirst = index === 0 && total <= 2;
		if (!isLast && !isFirst) {
			return createElement('g', { key: `skip-${index ?? 0}` });
		}
		if (isLast) {
			return createElement(
				'g',
				{ key: `last-${index}`, className: 'chart-endpoint-group' },
				animatePulse
					? createElement('circle', {
							cx,
							cy,
							r: radius + 4,
							fill: color,
							fillOpacity: 0.2,
							className: 'chart-endpoint-halo',
						})
					: null,
				createElement('circle', {
					cx,
					cy,
					r: radius,
					fill: color,
					stroke: '#ffffff',
					strokeWidth: 1.8,
				}),
			);
		}
		return createElement('circle', {
			key: `first-${index}`,
			cx,
			cy,
			r: Math.max(3, radius - 0.8),
			fill: color,
			stroke: '#ffffff',
			strokeWidth: 1.2,
		});
	};
}

export function LossAccuracyRechart(props: LossAccuracyRechartProps) {
	const data: ChartDatum[] = props.history.map((point, idx) => {
		const prev =
			idx > 0 ? (props.history[idx - 1]?.loss ?? point.loss) : point.loss;
		return {
			epoch: point.epoch,
			loss: Number(point.loss.toFixed(4)),
			deltaLoss: Number((point.loss - prev).toFixed(4)),
			accuracyPct: Math.round(point.accuracy * 100),
		};
	});

	let maxLoss = 0.85;
	for (const d of data) {
		const candidate = Math.min(2.5, Number((d.loss * 1.15).toFixed(2)));
		if (candidate > maxLoss) maxLoss = candidate;
	}

	const showLoss = props.mode === 'both' || props.mode === 'loss';
	const showAcc = props.mode === 'both' || props.mode === 'accuracy';
	const accAxisId = props.mode === 'accuracy' ? 'accuracy-left' : 'accuracy';
	const animateCurves = !props.reducedMotion && !props.isTraining;
	const animatePulse = !props.reducedMotion && data.length > 0;

	const defs = createElement(
		'defs',
		null,
		createElement(
			'linearGradient',
			{ id: 'nl-loss-grad', x1: '0', y1: '0', x2: '0', y2: '1' },
			createElement('stop', {
				offset: '5%',
				stopColor: '#dc2626',
				stopOpacity: props.mode === 'loss' ? 0.2 : 0.11,
			}),
			createElement('stop', {
				offset: '95%',
				stopColor: '#dc2626',
				stopOpacity: 0,
			}),
		),
		createElement(
			'linearGradient',
			{ id: 'nl-acc-grad', x1: '0', y1: '0', x2: '0', y2: '1' },
			createElement('stop', {
				offset: '5%',
				stopColor: '#059669',
				stopOpacity: 0.2,
			}),
			createElement('stop', {
				offset: '95%',
				stopColor: '#059669',
				stopOpacity: 0,
			}),
		),
	);

	const children: ReactNode[] = [
		defs,
		createElement(CartesianGrid, {
			key: 'grid',
			stroke: '#e2e8f0',
			strokeDasharray: '3 3',
			vertical: false,
		}),
		createElement(XAxis, {
			key: 'x-axis',
			dataKey: 'epoch',
			tick: AXIS_TICK_STYLE,
			tickLine: false,
			axisLine: { stroke: '#cbd5e1' },
			minTickGap: 24,
			tickFormatter: (val: number) => `E${val}`,
			label: {
				value: props.labels.axisEpoch,
				position: 'insideBottomRight',
				offset: -4,
				style: AXIS_LABEL_STYLE,
			},
		}),
	];

	if (showLoss) {
		children.push(
			createElement(YAxis, {
				key: 'y-loss',
				yAxisId: 'loss',
				domain: [0, maxLoss],
				width: 46,
				tick: AXIS_TICK_STYLE,
				tickLine: false,
				axisLine: false,
				tickFormatter: (val: number) => val.toFixed(2),
				label: {
					value: props.labels.axisLoss,
					angle: -90,
					position: 'insideLeft',
					offset: 10,
					style: { ...AXIS_LABEL_STYLE, fill: '#b91c1c' },
				},
			}),
		);
	}

	if (showAcc) {
		children.push(
			createElement(YAxis, {
				key: 'y-acc',
				yAxisId: accAxisId,
				orientation: props.mode === 'accuracy' ? 'left' : 'right',
				domain: [0, 100],
				width: props.mode === 'accuracy' ? 48 : 44,
				tick: AXIS_TICK_STYLE,
				tickLine: false,
				axisLine: false,
				tickFormatter: (val: number) => `${val}%`,
				label: {
					value: props.labels.axisAccuracy,
					angle: props.mode === 'accuracy' ? -90 : 90,
					position: props.mode === 'accuracy' ? 'insideLeft' : 'insideRight',
					offset: props.mode === 'accuracy' ? 8 : 6,
					style: { ...AXIS_LABEL_STYLE, fill: '#047857' },
				},
			}),
		);
	}

	if (showLoss) {
		children.push(
			createElement(ReferenceLine, {
				key: 'ref-loss',
				yAxisId: 'loss',
				y: RANDOM_LOSS_BASELINE,
				stroke: '#94a3b8',
				strokeDasharray: '4 4',
				strokeWidth: 1,
				...(props.mode === 'loss'
					? {
							label: {
								value: props.labels.baselineLoss,
								position: 'insideTopRight' as const,
								style: {
									fontFamily: "'IBM Plex Mono', ui-monospace, monospace",
									fontSize: 10,
									fill: '#64748b',
								},
							},
						}
					: {}),
			}),
		);
	}

	if (props.mode === 'accuracy') {
		children.push(
			createElement(ReferenceLine, {
				key: 'ref-acc',
				yAxisId: accAxisId,
				y: 50,
				stroke: '#94a3b8',
				strokeDasharray: '4 4',
				strokeWidth: 1,
				label: {
					value: props.labels.baselineAcc,
					position: 'insideTopRight',
					style: {
						fontFamily: "'IBM Plex Mono', ui-monospace, monospace",
						fontSize: 10,
						fill: '#64748b',
					},
				},
			}),
		);
	}

	children.push(
		createElement(Tooltip, {
			key: 'tooltip',
			contentStyle: TOOLTIP_CONTENT_STYLE,
			labelStyle: {
				color: '#0f172a',
				fontWeight: 600,
				marginBottom: '4px',
			},
			cursor: { stroke: '#94a3b8', strokeWidth: 1, strokeDasharray: '3 3' },
			isAnimationActive: !props.reducedMotion,
			animationDuration: 150,
			animationEasing: 'ease-out',
			labelFormatter: (label) => props.labels.formatEpochTooltip(String(label)),
			formatter: (value, name, item) => {
				const num = typeof value === 'number' ? value : Number(value ?? 0);
				if (name === 'loss') {
					const payload = item?.payload as ChartDatum | undefined;
					const delta =
						payload && payload.epoch > 0
							? ` (${payload.deltaLoss > 0 ? '+' : ''}${payload.deltaLoss.toFixed(3)})`
							: '';
					return [`${num.toFixed(3)}${delta}`, props.labels.lossName];
				}
				return [`${Math.round(num)}%`, props.labels.accuracyName];
			},
		}),
	);

	if (showLoss) {
		children.push(
			createElement(Area, {
				key: 'area-loss',
				yAxisId: 'loss',
				type: 'monotone',
				dataKey: 'loss',
				stroke: 'none',
				fill: 'url(#nl-loss-grad)',
				tooltipType: 'none',
				isAnimationActive: animateCurves,
				animationDuration: 360,
				animationEasing: 'ease-out',
			}),
			createElement(Line, {
				key: 'line-loss',
				yAxisId: 'loss',
				type: 'monotone',
				dataKey: 'loss',
				name: 'loss',
				stroke: '#dc2626',
				strokeWidth: 2.4,
				strokeLinecap: 'round',
				strokeLinejoin: 'round',
				dot: makeEndpointDotRenderer(data.length, '#dc2626', 4.2, animatePulse),
				activeDot: {
					r: 5.5,
					fill: '#dc2626',
					stroke: '#ffffff',
					strokeWidth: 2,
				},
				isAnimationActive: animateCurves,
				animationDuration: 360,
				animationEasing: 'ease-out',
			}),
		);
	}

	if (showAcc) {
		if (props.mode === 'accuracy') {
			children.push(
				createElement(Area, {
					key: 'area-acc',
					yAxisId: accAxisId,
					type: 'monotone',
					dataKey: 'accuracyPct',
					stroke: 'none',
					fill: 'url(#nl-acc-grad)',
					tooltipType: 'none',
					isAnimationActive: animateCurves,
					animationDuration: 360,
					animationEasing: 'ease-out',
				}),
			);
		}
		children.push(
			createElement(Line, {
				key: 'line-acc',
				yAxisId: accAxisId,
				type: 'monotone',
				dataKey: 'accuracyPct',
				name: 'accuracyPct',
				stroke: '#059669',
				strokeWidth: props.mode === 'accuracy' ? 2.4 : 2.1,
				...(props.mode === 'accuracy' ? {} : { strokeDasharray: '5 3' }),
				strokeLinecap: 'round',
				strokeLinejoin: 'round',
				dot: makeEndpointDotRenderer(data.length, '#059669', 4, animatePulse),
				activeDot: {
					r: 5,
					fill: '#059669',
					stroke: '#ffffff',
					strokeWidth: 2,
				},
				isAnimationActive: animateCurves,
				animationDuration: 360,
				animationEasing: 'ease-out',
			}),
		);
	}

	const chart = createElement(
		ComposedChart,
		{
			data,
			margin: { top: 14, right: 14, left: 6, bottom: 16 },
		},
		...children,
	);

	return createElement(ResponsiveContainer, {
		width: '100%',
		height: '100%',
		minHeight: 224,
		children: chart,
	});
}

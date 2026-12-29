import { For, Show, createMemo, createSignal, onCleanup } from 'solid-js';
import { useI18n } from '../i18n';
import type { TrainingSample } from '../ml/dataset';
import {
	PRETRAINED_MODEL_ID,
	runPretrainedVisionComparison,
	type BackpropSummary,
	type EpochMetric,
	type PretrainedComparisonResult,
} from '../ml/network';
import { ConfusionMatrix } from './ConfusionMatrix';
import {
	ArrowRightIcon,
	CpuIcon,
	FastForwardIcon,
	LoaderIcon,
	PauseIcon,
	PlayIcon,
	RotateCcwIcon,
	StepForwardIcon,
} from './Icons';
import { LossAccuracyChart } from './LossAccuracyChart';

interface TrainingLabProps {
	epoch: number;
	isTraining: boolean;
	learningRate: number;
	history: EpochMetric[];
	evaluation: BackpropSummary;
	samples: TrainingSample[];
	currentPixels: number[];
	activePipelineStep: number; // 0..3 visual indicator during step
	onLearningRateChange: (lr: number) => void;
	onStepOne: () => void;
	onTrainBurst: (epochs: number) => void;
	onToggleAutoTrain: () => void;
	onResetWeights: () => void;
	onInspectSample: (sample: TrainingSample) => void;
}

type PretrainedError =
	| { kind: 'drawFirst' }
	| { kind: 'needBothClasses' }
	| { kind: 'hubUnreachable' }
	| { kind: 'custom'; message: string }
	| null;

const PIPELINE_INDICES = [0, 1, 2, 3] as const;

export function TrainingLab(props: TrainingLabProps) {
	const { t, localizeSampleName } = useI18n();
	const [pretrainedState, setPretrainedState] = createSignal<
		'idle' | 'loading' | 'ready' | 'error'
	>('idle');
	const [pretrainedProgress, setPretrainedProgress] = createSignal<string>('');
	const [pretrainedResult, setPretrainedResult] =
		createSignal<PretrainedComparisonResult | null>(null);
	const [pretrainedError, setPretrainedError] =
		createSignal<PretrainedError>(null);

	let disposed = false;
	onCleanup(() => {
		disposed = true;
	});

	const hasSamples = () => props.samples.length > 0;

	const hardestSample = createMemo(() => {
		const id = props.evaluation.hardestSampleId;
		if (!id) return null;
		const sample = props.samples.find((s) => s.id === id);
		if (!sample) return null;
		const stats = props.evaluation.sampleLosses[id];
		return { sample, stats };
	});

	const lrHint = () => {
		if (props.learningRate < 0.2) return t().trainingLab.lrGentle;
		if (props.learningRate <= 0.85) return t().trainingLab.lrBalanced;
		return t().trainingLab.lrLarge;
	};

	const errorText = () => {
		const err = pretrainedError();
		if (!err) return null;
		if (err.kind === 'drawFirst') return t().trainingLab.drawFirstError;
		if (err.kind === 'needBothClasses') {
			return t().trainingLab.needBothClassesError;
		}
		if (err.kind === 'hubUnreachable') {
			return t().trainingLab.hubUnreachableError;
		}
		return err.message;
	};

	async function handleComparePretrained(): Promise<void> {
		const hasInk = props.currentPixels.some((p) => p > 0.06);
		if (!hasInk) {
			setPretrainedError({ kind: 'drawFirst' });
			setPretrainedState('error');
			return;
		}
		const hasZero = props.samples.some((s) => s.label === 0);
		const hasOne = props.samples.some((s) => s.label === 1);
		if (!hasZero || !hasOne) {
			setPretrainedError({ kind: 'needBothClasses' });
			setPretrainedState('error');
			return;
		}

		setPretrainedState('loading');
		setPretrainedError(null);
		setPretrainedProgress(t().trainingLab.initializingOnnx);

		try {
			const res = await runPretrainedVisionComparison(
				props.currentPixels,
				props.samples,
				(info) => {
					if (disposed) return;
					const pct =
						typeof info.progress === 'number'
							? ` (${Math.round(info.progress)}%)`
							: '';
					setPretrainedProgress(`${info.status}${pct}`);
				},
			);
			if (disposed) return;
			setPretrainedResult(res);
			setPretrainedState('ready');
		} catch (err) {
			if (disposed) return;
			setPretrainedError(
				err instanceof Error
					? { kind: 'custom', message: err.message }
					: { kind: 'hubUnreachable' },
			);
			setPretrainedState('error');
		}
	}

	return (
		<section class="panel training-panel" id="loss-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">{t().trainingLab.title}</h2>
					<p class="panel-subtitle">{t().trainingLab.subtitle}</p>
				</div>
				<div class="training-btn-row">
					<button
						type="button"
						class="btn-primary"
						disabled={!hasSamples() && !props.isTraining}
						onClick={() => props.onToggleAutoTrain()}
					>
						<Show when={props.isTraining} fallback={<PlayIcon size={14} />}>
							<PauseIcon size={14} />
						</Show>
						<span>
							{props.isTraining
								? t().trainingLab.pauseTraining
								: t().trainingLab.autoTrain}
						</span>
					</button>
					<button
						type="button"
						class="btn-secondary"
						disabled={!hasSamples()}
						onClick={() => props.onStepOne()}
					>
						<StepForwardIcon size={14} />
						<span>{t().trainingLab.stepOne}</span>
					</button>
					<button
						type="button"
						class="btn-secondary"
						disabled={!hasSamples()}
						onClick={() => props.onTrainBurst(20)}
					>
						<FastForwardIcon size={14} />
						<span>{t().trainingLab.burstEpochs(20)}</span>
					</button>
					<button
						type="button"
						class="btn-ghost"
						onClick={() => props.onResetWeights()}
					>
						<RotateCcwIcon size={14} />
						<span>{t().trainingLab.resetWeights}</span>
					</button>
				</div>
			</div>

			{/* 4-Stage Training Loop Strip */}
			<div
				class="pipeline-strip"
				role="list"
				aria-label={t().trainingLab.pipelineAria}
			>
				<For each={PIPELINE_INDICES}>
					{(idx) => {
						const stage = () => t().trainingLab.pipelineStages[idx];
						return (
							<div
								role="listitem"
								class={[
									'pipeline-step',
									{ active: props.activePipelineStep === idx },
								]}
							>
								<div class="pipeline-step-head">
									<span class="step-num">{idx + 1}.</span>
									<span class="step-title">{stage().title}</span>
								</div>
								<p class="step-detail">{stage().detail}</p>
							</div>
						);
					}}
				</For>
			</div>

			<div class="training-grid">
				{/* Left: Loss & Accuracy Curve */}
				<div class="chart-column">
					<div class="mini-label-row">
						<span class="section-kicker">{t().trainingLab.chartTitle}</span>
						<span class="mono-meta">
							{t().trainingLab.chartSummary(
								props.epoch,
								props.evaluation.loss.toFixed(3),
								Math.round(props.evaluation.accuracy * 100),
							)}
						</span>
					</div>

					<LossAccuracyChart
						history={props.history}
						isTraining={props.isTraining}
					/>

					<div class="chart-legend">
						<span class="legend-item">
							<span class="swatch swatch-neg" aria-hidden="true" />
							{t().trainingLab.legendLoss}
						</span>
						<span class="legend-sep" aria-hidden="true">
							·
						</span>
						<span class="legend-item">
							<span class="swatch swatch-acc" aria-hidden="true" />
							{t().trainingLab.legendAccuracy}
						</span>
					</div>

					<div class="divider" />

					<ConfusionMatrix
						samples={props.samples}
						evaluation={props.evaluation}
						onInspectSample={props.onInspectSample}
					/>
				</div>

				{/* Right: Hyperparameters + Hardest Example + Transformers.js Engine */}
				<div class="controls-column">
					<div class="slider-control">
						<div class="slider-header">
							<label for="lr-slider" class="section-kicker">
								{t().trainingLab.learningRateLabel}
							</label>
							<span class="mono-val">{props.learningRate.toFixed(2)}</span>
						</div>
						<input
							id="lr-slider"
							type="range"
							min="0.05"
							max="1.5"
							step="0.05"
							value={props.learningRate}
							onInput={(e) =>
								props.onLearningRateChange(Number(e.currentTarget.value))
							}
						/>
						<p class="helper-caption">{lrHint()}</p>
					</div>

					<div class="divider" />

					<Show when={hardestSample()} keyed>
						{(hard) => (
							<div class="hardest-box">
								<div class="mini-label-row">
									<span class="section-kicker">
										{t().trainingLab.hardestTitle}
									</span>
									<span class="mono-val neg-text">
										{t().trainingLab.hardestLoss(
											(hard.stats?.loss ?? 0).toFixed(3),
										)}
									</span>
								</div>
								<p class="helper-caption">
									<strong>{localizeSampleName(hard.sample)}</strong>
									{t().trainingLab.hardestDetail(
										hard.sample.label,
										hard.stats?.predicted ?? 0,
										Math.round((hard.stats?.probTrue ?? 0) * 100),
									)}
								</p>
								<button
									type="button"
									class="btn-link"
									onClick={() => props.onInspectSample(hard.sample)}
								>
									<span>{t().trainingLab.loadOntoPad}</span>
									<ArrowRightIcon size={13} />
								</button>
							</div>
						)}
					</Show>

					<div class="divider" />

					{/* Transformers.js Tensor & Optional Pretrained ViT Comparison */}
					<div class="hf-box">
						<div class="mini-label-row">
							<span class="section-kicker">{t().trainingLab.hfTitle}</span>
							<span class="mono-meta">{t().trainingLab.hfParams}</span>
						</div>
						<p class="helper-caption">
							{t().trainingLab.hfDescPrefix}
							<code class="mono-inline">@huggingface/transformers</code>{' '}
							<code class="mono-inline">Tensor</code>
							{t().trainingLab.hfDescMid1}
							<code class="mono-inline">dot()</code>
							{t().trainingLab.hfDescMid2}
							<code class="mono-inline">softmax()</code>
							{t().trainingLab.hfDescMid3}
							<code class="mono-inline">RawImage</code>
							{t().trainingLab.hfDescSuffix}
						</p>
						<div class="hf-action-row">
							<button
								type="button"
								class="btn-secondary"
								disabled={pretrainedState() === 'loading'}
								onClick={() => void handleComparePretrained()}
							>
								<Show
									when={pretrainedState() === 'loading'}
									fallback={<CpuIcon size={15} />}
								>
									<LoaderIcon size={15} />
								</Show>
								<span>
									{pretrainedState() === 'loading'
										? t().trainingLab.loadingOnnx
										: t().trainingLab.compareVit}
								</span>
							</button>
							<span class="mono-meta">{PRETRAINED_MODEL_ID}</span>
						</div>

						<Show when={pretrainedState() === 'loading'}>
							<p class="mono-meta" style={{ 'margin-top': '8px' }}>
								{pretrainedProgress()}
							</p>
						</Show>

						<Show when={errorText()}>
							{(err) => <p class="error-note">{err()}</p>}
						</Show>

						<Show when={pretrainedResult()} keyed>
							{(res) => (
								<div class="hf-result">
									<div class="formula-row">
										<span>
											{t().trainingLab.vitPrediction(res.embeddingDim)}
										</span>
										<strong class="mono-val">
											{t().drawingPad.digitLabel(res.predicted)}
										</strong>
									</div>
									<div class="formula-row">
										<span>{t().trainingLab.cosineSimilarity}</span>
										<span class="mono-val">
											0: {(res.simZero * 100).toFixed(1)}% · 1:{' '}
											{(res.simOne * 100).toFixed(1)}%
										</span>
									</div>
								</div>
							)}
						</Show>
					</div>
				</div>
			</div>
		</section>
	);
}

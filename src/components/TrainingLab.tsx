import { For, Show, createMemo, createSignal } from 'solid-js';
import type { TrainingSample } from '../ml/dataset';
import {
	PRETRAINED_MODEL_ID,
	runPretrainedVisionComparison,
	type BackpropSummary,
	type EpochMetric,
	type PretrainedComparisonResult,
} from '../ml/network';
import { ConfusionMatrix } from './ConfusionMatrix';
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

export function TrainingLab(props: TrainingLabProps) {
	const [pretrainedState, setPretrainedState] = createSignal<
		'idle' | 'loading' | 'ready' | 'error'
	>('idle');
	const [pretrainedProgress, setPretrainedProgress] = createSignal<string>('');
	const [pretrainedResult, setPretrainedResult] =
		createSignal<PretrainedComparisonResult | null>(null);
	const [pretrainedError, setPretrainedError] = createSignal<string | null>(
		null,
	);

	const hardestSample = createMemo(() => {
		const id = props.evaluation.hardestSampleId;
		if (!id) return null;
		const sample = props.samples.find((s) => s.id === id);
		if (!sample) return null;
		const stats = props.evaluation.sampleLosses[id];
		return { sample, stats };
	});

	const lrHint = () => {
		if (props.learningRate < 0.2)
			return 'Gentle steps — very stable, takes more epochs to converge.';
		if (props.learningRate <= 0.85)
			return 'Balanced step size — smooth loss drop and crisp weight filters.';
		return 'Large steps — fast initial drop, but loss can overshoot or wobble.';
	};

	const pipelineStages = [
		{
			num: '1',
			title: 'Forward Pass',
			detail: 'Multiply pixels × weights, apply Sigmoid & Softmax',
		},
		{
			num: '2',
			title: 'Measure Loss',
			detail: 'Cross-Entropy penalizes wrong or hesitant guesses',
		},
		{
			num: '3',
			title: 'Backpropagate',
			detail: 'Compute gradient ∂L/∂w for every single weight',
		},
		{
			num: '4',
			title: 'Update Weights',
			detail: 'Shift w ← w − η · ∂L/∂w to reduce future error',
		},
	];

	async function handleComparePretrained(): Promise<void> {
		const hasInk = props.currentPixels.some((p) => p > 0.06);
		if (!hasInk) {
			setPretrainedError('Draw a 0 or 1 on the pad first, then compare.');
			setPretrainedState('error');
			return;
		}
		setPretrainedState('loading');
		setPretrainedError(null);
		setPretrainedProgress('Initializing ONNX Runtime & downloading weights…');

		try {
			const res = await runPretrainedVisionComparison(
				props.currentPixels,
				props.samples,
				(info) => {
					const pct =
						typeof info.progress === 'number'
							? ` (${Math.round(info.progress)}%)`
							: '';
					setPretrainedProgress(`${info.status}${pct}`);
				},
			);
			setPretrainedResult(res);
			setPretrainedState('ready');
		} catch (err) {
			setPretrainedError(
				err instanceof Error
					? err.message
					: 'Could not reach Hugging Face Hub in this environment.',
			);
			setPretrainedState('error');
		}
	}

	return (
		<section class="panel training-panel" id="loss-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">Training Process, Loss & Weights</h2>
					<p class="panel-subtitle">
						Step through gradient descent one epoch at a time or run continuous
						training to watch loss fall toward zero
					</p>
				</div>
				<div class="training-btn-row">
					<button
						type="button"
						class="btn-primary"
						onClick={() => props.onToggleAutoTrain()}
					>
						{props.isTraining ? 'Pause Training' : 'Auto Train'}
					</button>
					<button
						type="button"
						class="btn-secondary"
						onClick={() => props.onStepOne()}
					>
						Step +1 Epoch
					</button>
					<button
						type="button"
						class="btn-secondary"
						onClick={() => props.onTrainBurst(20)}
					>
						+20 Epochs
					</button>
					<button
						type="button"
						class="btn-ghost"
						onClick={() => props.onResetWeights()}
					>
						Reset Weights
					</button>
				</div>
			</div>

			{/* 4-Stage Training Loop Strip */}
			<div class="pipeline-strip" role="list" aria-label="Training loop stages">
				<For each={pipelineStages}>
					{(stage, i) => (
						<div
							role="listitem"
							class={[
								'pipeline-step',
								{ active: props.activePipelineStep === i() },
							]}
						>
							<div class="pipeline-step-head">
								<span class="step-num">{stage.num}.</span>
								<span class="step-title">{stage.title}</span>
							</div>
							<p class="step-detail">{stage.detail}</p>
						</div>
					)}
				</For>
			</div>

			<div class="training-grid">
				{/* Left: Loss & Accuracy Curve */}
				<div class="chart-column">
					<div class="mini-label-row">
						<span class="section-kicker">
							Cross-Entropy Loss & Accuracy Over Epochs
						</span>
						<span class="mono-meta">
							Epoch {props.epoch} · Loss {props.evaluation.loss.toFixed(3)} ·
							Acc {Math.round(props.evaluation.accuracy * 100)}%
						</span>
					</div>

					<LossAccuracyChart history={props.history} />

					<div class="chart-legend">
						<span class="legend-item">
							<span class="swatch swatch-neg" aria-hidden="true" />
							Loss L = −(1/N) Σ log P(true) — lower is better
						</span>
						<span class="legend-sep" aria-hidden="true">
							·
						</span>
						<span class="legend-item">
							<span class="swatch swatch-acc" aria-hidden="true" />
							Accuracy % (dashed) — higher is better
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
								Learning Rate (η)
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
									<span class="section-kicker">Hardest Example Right Now</span>
									<span class="mono-val neg-text">
										Loss {(hard.stats?.loss ?? 0).toFixed(3)}
									</span>
								</div>
								<p class="helper-caption">
									<strong>{hard.sample.name}</strong> (True: {hard.sample.label}
									, Guessed: {hard.stats?.predicted ?? 0}, Confidence on true:{' '}
									{Math.round((hard.stats?.probTrue ?? 0) * 100)}%). Samples
									with higher loss create larger gradients during
									backpropagation.
								</p>
								<button
									type="button"
									class="btn-link"
									onClick={() => props.onInspectSample(hard.sample)}
								>
									Load this example onto drawing pad →
								</button>
							</div>
						)}
					</Show>

					<div class="divider" />

					{/* Transformers.js Tensor & Optional Pretrained ViT Comparison */}
					<div class="hf-box">
						<div class="mini-label-row">
							<span class="section-kicker">Transformers.js Engine</span>
							<span class="mono-meta">404 live Tensor params</span>
						</div>
						<p class="helper-caption">
							Your network runs on real{' '}
							<code class="mono-inline">@huggingface/transformers</code>{' '}
							<code class="mono-inline">Tensor</code> objects (W1 [6, 64], b1
							[6], W2 [2, 6], b2 [2]), <code class="mono-inline">dot()</code>,{' '}
							<code class="mono-inline">softmax()</code>, and{' '}
							<code class="mono-inline">RawImage</code>. Want to compare with a
							real pretrained Vision Transformer in ONNX?
						</p>
						<div class="hf-action-row">
							<button
								type="button"
								class="btn-secondary"
								disabled={pretrainedState() === 'loading'}
								onClick={() => void handleComparePretrained()}
							>
								{pretrainedState() === 'loading'
									? 'Loading ONNX Model…'
									: 'Compare with Pretrained ViT (ONNX)'}
							</button>
							<span class="mono-meta">{PRETRAINED_MODEL_ID}</span>
						</div>

						<Show when={pretrainedState() === 'loading'}>
							<p class="mono-meta" style={{ 'margin-top': '8px' }}>
								{pretrainedProgress()}
							</p>
						</Show>

						<Show when={pretrainedError()}>
							{(err) => <p class="error-note">{err()}</p>}
						</Show>

						<Show when={pretrainedResult()} keyed>
							{(res) => (
								<div class="hf-result">
									<div class="formula-row">
										<span>
											Pretrained ViT Prediction ({res.embeddingDim}-dim)
										</span>
										<strong class="mono-val">Digit {res.predicted}</strong>
									</div>
									<div class="formula-row">
										<span>Cosine similarity to 0 vs 1</span>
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

import { createMemo } from 'solid-js';
import { useI18n } from '../i18n';
import type { TrainingSample } from '../ml/dataset';
import type { BackpropSummary } from '../ml/network';
import { formatPercent } from '../ml/visuals';

interface ConfusionMatrixProps {
	samples: TrainingSample[];
	evaluation: BackpropSummary;
	onInspectSample: (sample: TrainingSample) => void;
}

interface MatrixBuckets {
	tp: TrainingSample[];
	fn: TrainingSample[];
	fp: TrainingSample[];
	tn: TrainingSample[];
}

function MatrixCell(props: {
	code: string;
	caption: string;
	samples: TrainingSample[];
	kind: 'good' | 'error';
	noExamplesTitle: string;
	inspectTitle: string;
	onInspectSample: (sample: TrainingSample) => void;
}) {
	const count = () => props.samples.length;
	const isEmpty = () => count() === 0;

	return (
		<button
			type="button"
			class={[
				'cm-cell',
				props.kind === 'good' ? 'cm-good' : 'cm-error',
				{ empty: isEmpty(), activeError: props.kind === 'error' && !isEmpty() },
			]}
			disabled={isEmpty()}
			onClick={() => {
				const first = props.samples[0];
				if (first) props.onInspectSample(first);
			}}
			title={isEmpty() ? props.noExamplesTitle : props.inspectTitle}
		>
			<div class="cm-cell-top">
				<span class="cm-code">{props.code}</span>
				<span class="cm-mark" aria-hidden="true">
					{props.kind === 'good' ? '✓' : '✕'}
				</span>
			</div>
			<span class="cm-count mono-big">{count()}</span>
			<span class="cm-caption">{props.caption}</span>
		</button>
	);
}

export function ConfusionMatrix(props: ConfusionMatrixProps) {
	const { t } = useI18n();

	const buckets = createMemo<MatrixBuckets>(() => {
		const tp: TrainingSample[] = [];
		const fn: TrainingSample[] = [];
		const fp: TrainingSample[] = [];
		const tn: TrainingSample[] = [];

		for (const sample of props.samples) {
			const predicted = props.evaluation.sampleLosses[sample.id]?.predicted;
			if (predicted === undefined) continue;

			if (sample.label === 1 && predicted === 1) tp.push(sample);
			else if (sample.label === 1 && predicted === 0) fn.push(sample);
			else if (sample.label === 0 && predicted === 1) fp.push(sample);
			else tn.push(sample);
		}

		return { tp, fn, fp, tn };
	});

	const metrics = createMemo(() => {
		const { tp, fn, fp, tn } = buckets();
		const tpN = tp.length;
		const fnN = fn.length;
		const fpN = fp.length;
		const tnN = tn.length;
		const precision = tpN + fpN > 0 ? tpN / (tpN + fpN) : null;
		const recall = tpN + fnN > 0 ? tpN / (tpN + fnN) : null;
		const f1 =
			precision !== null && recall !== null && precision + recall > 0
				? (2 * precision * recall) / (precision + recall)
				: null;

		return {
			precisionText: formatPercent(tpN, tpN + fpN),
			recallText: formatPercent(tpN, tpN + fnN),
			specificityText: formatPercent(tnN, tnN + fpN),
			f1Text: f1 !== null ? `${Math.round(f1 * 100)}%` : '—',
		};
	});

	return (
		<div class="cm-section" aria-label={t().confusionMatrix.sectionAria}>
			<div class="mini-label-row">
				<span class="section-kicker">{t().confusionMatrix.title}</span>
				<span class="mono-meta">{t().confusionMatrix.hint}</span>
			</div>

			<div
				class="cm-grid"
				role="table"
				aria-label={t().confusionMatrix.tableAria}
			>
				<div class="cm-corner" role="columnheader">
					{t().confusionMatrix.corner}
				</div>
				<div class="cm-col-head" role="columnheader">
					{t().confusionMatrix.predictedCol(1)}
				</div>
				<div class="cm-col-head" role="columnheader">
					{t().confusionMatrix.predictedCol(0)}
				</div>

				<div class="cm-row-head" role="rowheader">
					{t().confusionMatrix.actualRow(1)}
				</div>
				<MatrixCell
					code={t().confusionMatrix.tpCode}
					caption={t().confusionMatrix.tpCaption}
					samples={buckets().tp}
					kind="good"
					noExamplesTitle={t().confusionMatrix.noExamplesTitle(
						t().confusionMatrix.tpCode,
					)}
					inspectTitle={t().confusionMatrix.inspectExampleTitle(
						t().confusionMatrix.tpCode,
						t().confusionMatrix.tpCaption,
					)}
					onInspectSample={props.onInspectSample}
				/>
				<MatrixCell
					code={t().confusionMatrix.fnCode}
					caption={t().confusionMatrix.fnCaption}
					samples={buckets().fn}
					kind="error"
					noExamplesTitle={t().confusionMatrix.noExamplesTitle(
						t().confusionMatrix.fnCode,
					)}
					inspectTitle={t().confusionMatrix.inspectExampleTitle(
						t().confusionMatrix.fnCode,
						t().confusionMatrix.fnCaption,
					)}
					onInspectSample={props.onInspectSample}
				/>

				<div class="cm-row-head" role="rowheader">
					{t().confusionMatrix.actualRow(0)}
				</div>
				<MatrixCell
					code={t().confusionMatrix.fpCode}
					caption={t().confusionMatrix.fpCaption}
					samples={buckets().fp}
					kind="error"
					noExamplesTitle={t().confusionMatrix.noExamplesTitle(
						t().confusionMatrix.fpCode,
					)}
					inspectTitle={t().confusionMatrix.inspectExampleTitle(
						t().confusionMatrix.fpCode,
						t().confusionMatrix.fpCaption,
					)}
					onInspectSample={props.onInspectSample}
				/>
				<MatrixCell
					code={t().confusionMatrix.tnCode}
					caption={t().confusionMatrix.tnCaption}
					samples={buckets().tn}
					kind="good"
					noExamplesTitle={t().confusionMatrix.noExamplesTitle(
						t().confusionMatrix.tnCode,
					)}
					inspectTitle={t().confusionMatrix.inspectExampleTitle(
						t().confusionMatrix.tnCode,
						t().confusionMatrix.tnCaption,
					)}
					onInspectSample={props.onInspectSample}
				/>
			</div>

			<div class="cm-metrics-line">
				<span>
					{t().confusionMatrix.precision}{' '}
					<strong class="mono-val">{metrics().precisionText}</strong>
				</span>
				<span aria-hidden="true">·</span>
				<span>
					{t().confusionMatrix.recall}{' '}
					<strong class="mono-val">{metrics().recallText}</strong>
				</span>
				<span aria-hidden="true">·</span>
				<span>
					{t().confusionMatrix.specificity}{' '}
					<strong class="mono-val">{metrics().specificityText}</strong>
				</span>
				<span aria-hidden="true">·</span>
				<span>
					{t().confusionMatrix.f1Score}{' '}
					<strong class="mono-val">{metrics().f1Text}</strong>
				</span>
			</div>
		</div>
	);
}

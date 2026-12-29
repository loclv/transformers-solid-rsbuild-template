import { For, Show, createMemo, createSignal } from 'solid-js';
import { useI18n } from '../i18n';
import { GRID_SIZE, type TrainingSample } from '../ml/dataset';
import type { BackpropSummary } from '../ml/network';
import { inkShade } from '../ml/visuals';
import { DatasetAnalytics } from './DatasetAnalytics';
import { LayersIcon, PlusCircleIcon, RotateCcwIcon, XIcon } from './Icons';
import { TrainingDataInput } from './TrainingDataInput';

interface DatasetGalleryProps {
	samples: TrainingSample[];
	evaluation: BackpropSummary;
	onLoadSample: (sample: TrainingSample) => void;
	onImportSamples: (
		incoming: TrainingSample[],
		mode: 'append' | 'replace',
	) => void;
	onDeleteSample: (id: string) => void;
	onResetDataset: () => void;
}

export function DatasetGallery(props: DatasetGalleryProps) {
	const { t, localizeSampleName } = useI18n();
	const [filter, setFilter] = createSignal<'all' | '0' | '1'>('all');
	const [showInput, setShowInput] = createSignal(false);

	const filteredSamples = createMemo(() => {
		const f = filter();
		if (f === 'all') return props.samples;
		const target = f === '0' ? 0 : 1;
		return props.samples.filter((s) => s.label === target);
	});

	const counts = createMemo(() => {
		let zeros = 0;
		let ones = 0;
		let student = 0;
		for (const sample of props.samples) {
			if (sample.label === 0) zeros++;
			else ones++;
			if (sample.source === 'student') student++;
		}
		return { zeros, ones, student };
	});

	return (
		<section class="panel dataset-panel" id="dataset-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">
						{t().datasetGallery.title(props.samples.length)}
					</h2>
					<p class="panel-subtitle">
						{t().datasetGallery.subtitle(
							counts().zeros,
							counts().ones,
							counts().student,
						)}
					</p>
				</div>

				<div class="dataset-toolbar">
					<div
						class="tool-group"
						role="group"
						aria-label={t().datasetGallery.filterGroupAria}
					>
						<button
							type="button"
							class={['seg-btn', { active: filter() === 'all' }]}
							aria-pressed={filter() === 'all' ? 'true' : 'false'}
							onClick={() => setFilter('all')}
						>
							<LayersIcon size={13} />
							<span>{t().datasetGallery.filterAll(props.samples.length)}</span>
						</button>
						<button
							type="button"
							class={['seg-btn', { active: filter() === '0' }]}
							aria-pressed={filter() === '0' ? 'true' : 'false'}
							onClick={() => setFilter('0')}
						>
							<span>{t().datasetGallery.filterZeros(counts().zeros)}</span>
						</button>
						<button
							type="button"
							class={['seg-btn', { active: filter() === '1' }]}
							aria-pressed={filter() === '1' ? 'true' : 'false'}
							onClick={() => setFilter('1')}
						>
							<span>{t().datasetGallery.filterOnes(counts().ones)}</span>
						</button>
					</div>

					<button
						type="button"
						class="btn-secondary"
						aria-expanded={showInput() ? 'true' : 'false'}
						onClick={() => setShowInput((v) => !v)}
					>
						<PlusCircleIcon size={14} />
						<span>
							{showInput()
								? t().dataInput.toggleClose
								: t().dataInput.toggleOpen}
						</span>
					</button>

					<button
						type="button"
						class="btn-ghost"
						onClick={() => props.onResetDataset()}
					>
						<RotateCcwIcon size={14} />
						<span>{t().datasetGallery.restoreStarter}</span>
					</button>
				</div>
			</div>

			<Show when={showInput()}>
				<TrainingDataInput
					samples={props.samples}
					onImportSamples={props.onImportSamples}
				/>
			</Show>

			<DatasetAnalytics samples={props.samples} />

			<div class="divider" />

			<Show
				when={filteredSamples().length > 0}
				fallback={
					<p class="empty-prediction">{t().datasetGallery.emptyFilter}</p>
				}
			>
				<div class="sample-grid">
					<For each={filteredSamples()}>
						{(sample) => {
							const stats = () => props.evaluation.sampleLosses[sample.id];
							const isCorrect = () => stats()?.predicted === sample.label;
							const lossVal = () => stats()?.loss ?? 0;
							const displayName = () => localizeSampleName(sample);
							return (
								<div class="sample-card">
									<button
										type="button"
										class="sample-card-main"
										onClick={() => props.onLoadSample(sample)}
										title={t().datasetGallery.loadCardTitle(displayName())}
									>
										<div class="sample-thumb" aria-hidden="true">
											<For each={sample.pixels} keyed={false}>
												{(px) => (
													<span
														class="thumb-cell"
														style={{
															background: inkShade(px()),
														}}
													/>
												)}
											</For>
										</div>

										<div class="sample-meta">
											<div class="sample-title-row">
												<span class="sample-name">{displayName()}</span>
												<span class="mono-meta">
													{t().datasetGallery.trueLabel(sample.label)}
												</span>
											</div>
											<div class="sample-status-row">
												<span
													class={[
														'status-text',
														isCorrect() ? 'status-ok' : 'status-err',
													]}
												>
													{isCorrect()
														? t().datasetGallery.correctBadge(sample.label)
														: t().datasetGallery.guessedBadge(
																String(stats()?.predicted ?? '?'),
															)}
												</span>
												<span class="mono-meta">L={lossVal().toFixed(2)}</span>
											</div>
											<div class="sample-origin">
												{sample.source === 'student'
													? t().datasetGallery.originStudent
													: t().datasetGallery.originStarter(GRID_SIZE)}
											</div>
										</div>
									</button>

									<button
										type="button"
										class="sample-delete-btn"
										aria-label={t().datasetGallery.removeAria(displayName())}
										title={t().datasetGallery.removeTitle}
										onClick={() => props.onDeleteSample(sample.id)}
									>
										<XIcon size={14} />
									</button>
								</div>
							);
						}}
					</For>
				</div>
			</Show>
		</section>
	);
}

import { For, Show, createMemo, createSignal } from 'solid-js';
import { GRID_SIZE, type TrainingSample } from '../ml/dataset';
import type { BackpropSummary } from '../ml/network';
import { inkShade } from '../ml/visuals';
import { DatasetAnalytics } from './DatasetAnalytics';

interface DatasetGalleryProps {
	samples: TrainingSample[];
	evaluation: BackpropSummary;
	onLoadSample: (sample: TrainingSample) => void;
	onDeleteSample: (id: string) => void;
	onResetDataset: () => void;
}

export function DatasetGallery(props: DatasetGalleryProps) {
	const [filter, setFilter] = createSignal<'all' | '0' | '1'>('all');

	const filteredSamples = createMemo(() => {
		const f = filter();
		if (f === 'all') return props.samples;
		const target = f === '0' ? 0 : 1;
		return props.samples.filter((s) => s.label === target);
	});

	const zeroCount = () => props.samples.filter((s) => s.label === 0).length;
	const oneCount = () => props.samples.filter((s) => s.label === 1).length;
	const studentCount = () =>
		props.samples.filter((s) => s.source === 'student').length;

	return (
		<section class="panel dataset-panel" id="dataset-section">
			<div class="panel-header">
				<div>
					<h2 class="panel-title">
						Training Dataset ({props.samples.length} Examples)
					</h2>
					<p class="panel-subtitle">
						{zeroCount()} zeros · {oneCount()} ones · {studentCount()} drawn by
						you — click any card to load it on the pad and inspect how neurons
						react
					</p>
				</div>

				<div class="dataset-toolbar">
					<div
						class="tool-group"
						role="group"
						aria-label="Filter training samples"
					>
						<button
							type="button"
							class={['seg-btn', { active: filter() === 'all' }]}
							aria-pressed={filter() === 'all' ? 'true' : 'false'}
							onClick={() => setFilter('all')}
						>
							All ({props.samples.length})
						</button>
						<button
							type="button"
							class={['seg-btn', { active: filter() === '0' }]}
							aria-pressed={filter() === '0' ? 'true' : 'false'}
							onClick={() => setFilter('0')}
						>
							Zeros ({zeroCount()})
						</button>
						<button
							type="button"
							class={['seg-btn', { active: filter() === '1' }]}
							aria-pressed={filter() === '1' ? 'true' : 'false'}
							onClick={() => setFilter('1')}
						>
							Ones ({oneCount()})
						</button>
					</div>

					<button
						type="button"
						class="btn-ghost"
						onClick={() => props.onResetDataset()}
					>
						Restore Starter Data
					</button>
				</div>
			</div>

			<DatasetAnalytics samples={props.samples} />

			<div class="divider" />

			<Show
				when={filteredSamples().length > 0}
				fallback={
					<p class="empty-prediction">
						No examples match this filter. Draw a digit on the pad above and
						click Add Drawing as "0" or "1".
					</p>
				}
			>
				<div class="sample-grid">
					<For each={filteredSamples()}>
						{(sample) => {
							const stats = () => props.evaluation.sampleLosses[sample.id];
							const isCorrect = () => stats()?.predicted === sample.label;
							const lossVal = () => stats()?.loss ?? 0;
							return (
								<div class="sample-card">
									<button
										type="button"
										class="sample-card-main"
										onClick={() => props.onLoadSample(sample)}
										title={`Load ${sample.name} onto drawing pad`}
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
												<span class="sample-name">{sample.name}</span>
												<span class="mono-meta">True: {sample.label}</span>
											</div>
											<div class="sample-status-row">
												<span
													class={[
														'status-text',
														isCorrect() ? 'status-ok' : 'status-err',
													]}
												>
													{isCorrect()
														? `✓ Correct (${sample.label})`
														: `✕ Guessed ${stats()?.predicted ?? '?'}`}
												</span>
												<span class="mono-meta">L={lossVal().toFixed(2)}</span>
											</div>
											<div class="sample-origin">
												{sample.source === 'student'
													? 'Added by student'
													: `Starter ${GRID_SIZE}×${GRID_SIZE} tensor`}
											</div>
										</div>
									</button>

									<button
										type="button"
										class="sample-delete-btn"
										aria-label={`Remove ${sample.name} from training data`}
										title="Remove from training dataset"
										onClick={() => props.onDeleteSample(sample.id)}
									>
										×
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

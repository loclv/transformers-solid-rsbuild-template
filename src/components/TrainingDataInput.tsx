import { For, Show, createMemo, createSignal, onCleanup } from 'solid-js';
import { useI18n } from '../i18n';
import {
	exportDatasetJson,
	parseTrainingInput,
	type DigitLabel,
	type TrainingInputFormat,
	type TrainingInputResult,
	type TrainingSample,
} from '../ml/dataset';
import { inkShade } from '../ml/visuals';
import { DownloadIcon, PlusCircleIcon, UploadIcon } from './Icons';

interface TrainingDataInputProps {
	samples: TrainingSample[];
	onImportSamples: (
		incoming: TrainingSample[],
		mode: 'append' | 'replace',
	) => void;
}

const EXAMPLE_ZERO_GRID = [
	'..+##+..',
	'.+#++#+.',
	'.#+..+#.',
	'.#+..+#.',
	'.#+..+#.',
	'.#+..+#.',
	'.+#++#+.',
	'..+##+..',
].join('\n');

const EXAMPLE_ONE_GRID = [
	'...+#...',
	'..+##...',
	'...##...',
	'...##...',
	'...##...',
	'...##...',
	'..+##+..',
	'..####..',
].join('\n');

const EXAMPLE_JSON = JSON.stringify(
	[
		{
			label: 0,
			name: 'Boxy 0',
			pixels: [
				[0, 1, 1, 1, 1, 1, 1, 0],
				[0, 1, 0, 0, 0, 0, 1, 0],
				[0, 1, 0, 0, 0, 0, 1, 0],
				[0, 1, 0, 0, 0, 0, 1, 0],
				[0, 1, 0, 0, 0, 0, 1, 0],
				[0, 1, 0, 0, 0, 0, 1, 0],
				[0, 1, 0, 0, 0, 0, 1, 0],
				[0, 1, 1, 1, 1, 1, 1, 0],
			],
		},
		{
			label: 1,
			name: 'Tall 1',
			pixels: [
				[0, 0, 0, 1, 1, 0, 0, 0],
				[0, 0, 1, 1, 1, 0, 0, 0],
				[0, 0, 0, 1, 1, 0, 0, 0],
				[0, 0, 0, 1, 1, 0, 0, 0],
				[0, 0, 0, 1, 1, 0, 0, 0],
				[0, 0, 0, 1, 1, 0, 0, 0],
				[0, 0, 0, 1, 1, 0, 0, 0],
				[0, 0, 1, 1, 1, 1, 0, 0],
			],
		},
	],
	null,
	2,
);

type FeedbackState = { kind: 'ok' | 'err'; text: string } | null;

export function TrainingDataInput(props: TrainingDataInputProps) {
	const { t } = useI18n();
	const [rawText, setRawText] = createSignal('');
	const [sampleName, setSampleName] = createSignal('');
	const [targetLabel, setTargetLabel] = createSignal<DigitLabel>(0);
	const [importMode, setImportMode] = createSignal<'append' | 'replace'>(
		'append',
	);
	const [feedback, setFeedback] = createSignal<FeedbackState>(null);

	let fileInputEl: HTMLInputElement | undefined;
	let feedbackTimer: number | undefined;

	onCleanup(() => {
		window.clearTimeout(feedbackTimer);
	});

	function showFeedback(kind: 'ok' | 'err', text: string): void {
		setFeedback({ kind, text });
		window.clearTimeout(feedbackTimer);
		feedbackTimer = window.setTimeout(() => setFeedback(null), 3500);
	}

	const parsed = createMemo<TrainingInputResult>(() =>
		parseTrainingInput(rawText(), targetLabel(), sampleName()),
	);

	function formatLabel(format: TrainingInputFormat): string {
		const dict = t().dataInput;
		if (format === 'json') return dict.formatJson;
		if (format === 'ascii') return dict.formatAscii;
		return dict.formatVector;
	}

	function errorMessage(
		result: Extract<TrainingInputResult, { ok: false }>,
	): string {
		const dict = t().dataInput;
		switch (result.code) {
			case 'empty':
				return dict.errorEmpty;
			case 'invalidJson':
				return dict.errorInvalidJson(result.detail);
			case 'invalidSample':
				return dict.errorInvalidSample(result.detail);
			case 'invalidPixels':
				return dict.errorInvalidPixels(result.detail);
			case 'invalidVector':
				return dict.errorInvalidVector(result.detail);
		}
	}

	function handleSubmit(event: Event): void {
		event.preventDefault();
		const res = parsed();
		if (!res.ok) {
			showFeedback('err', errorMessage(res));
			return;
		}
		const mode = importMode();
		props.onImportSamples(res.samples, mode);
		const msg =
			mode === 'replace'
				? t().dataInput.replacedSuccess(res.samples.length)
				: t().dataInput.addedSuccess(res.samples.length);
		setRawText('');
		setSampleName('');
		showFeedback('ok', msg);
	}

	function handleFileChange(event: Event): void {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];
		if (!file) return;
		const reader = new FileReader();
		reader.onload = () => {
			if (typeof reader.result === 'string') {
				setRawText(reader.result);
				showFeedback('ok', t().dataInput.fileLoaded(file.name));
			}
		};
		reader.onerror = () => {
			showFeedback('err', t().dataInput.fileReadError);
		};
		reader.readAsText(file);
		input.value = '';
	}

	function handleExport(): void {
		const content = exportDatasetJson(props.samples);
		const blob = new Blob([content], { type: 'application/json' });
		const url = URL.createObjectURL(blob);
		const link = document.createElement('a');
		link.href = url;
		link.download = 'neuronlab-training-data.json';
		document.body.appendChild(link);
		link.click();
		link.remove();
		URL.revokeObjectURL(url);
		showFeedback('ok', t().dataInput.exportedSuccess(props.samples.length));
	}

	const previewPixels = createMemo(() => {
		const res = parsed();
		return res.ok ? (res.samples[0]?.pixels ?? null) : null;
	});

	return (
		<form class="data-input-panel" onSubmit={handleSubmit} novalidate>
			<div class="data-input-header">
				<div>
					<h3 class="data-input-title">{t().dataInput.title}</h3>
					<p class="data-input-subtitle">{t().dataInput.subtitle}</p>
				</div>
				<div class="data-input-file-actions">
					<input
						ref={(el) => {
							fileInputEl = el;
						}}
						type="file"
						accept=".json,.txt,.csv,application/json,text/plain"
						class="sr-only-input"
						tabindex={-1}
						onChange={handleFileChange}
					/>
					<button
						type="button"
						class="btn-secondary"
						onClick={() => fileInputEl?.click()}
					>
						<UploadIcon size={13} />
						<span>{t().dataInput.uploadFile}</span>
					</button>
					<button
						type="button"
						class="btn-ghost"
						disabled={props.samples.length === 0}
						onClick={handleExport}
					>
						<DownloadIcon size={13} />
						<span>{t().dataInput.exportJson}</span>
					</button>
				</div>
			</div>

			<div class="data-input-meta-row">
				<div class="data-field data-field-grow">
					<label for="training-sample-name" class="field-label">
						{t().dataInput.nameLabel}
					</label>
					<input
						id="training-sample-name"
						type="text"
						class="text-input"
						value={sampleName()}
						placeholder={t().dataInput.namePlaceholder}
						onInput={(e) => setSampleName(e.currentTarget.value)}
					/>
				</div>

				<div class="data-field">
					<span class="field-label">{t().dataInput.labelField}</span>
					<div
						class="tool-group"
						role="group"
						aria-label={t().dataInput.labelField}
					>
						<button
							type="button"
							class={['seg-btn', { active: targetLabel() === 0 }]}
							aria-pressed={targetLabel() === 0 ? 'true' : 'false'}
							onClick={() => setTargetLabel(0)}
						>
							{t().dataInput.digitOption(0)}
						</button>
						<button
							type="button"
							class={['seg-btn', { active: targetLabel() === 1 }]}
							aria-pressed={targetLabel() === 1 ? 'true' : 'false'}
							onClick={() => setTargetLabel(1)}
						>
							{t().dataInput.digitOption(1)}
						</button>
					</div>
				</div>

				<div class="data-field">
					<span class="field-label">{t().dataInput.modeField}</span>
					<div
						class="tool-group"
						role="group"
						aria-label={t().dataInput.modeField}
					>
						<button
							type="button"
							class={['seg-btn', { active: importMode() === 'append' }]}
							aria-pressed={importMode() === 'append' ? 'true' : 'false'}
							onClick={() => setImportMode('append')}
						>
							{t().dataInput.modeAppend}
						</button>
						<button
							type="button"
							class={['seg-btn', { active: importMode() === 'replace' }]}
							aria-pressed={importMode() === 'replace' ? 'true' : 'false'}
							onClick={() => setImportMode('replace')}
						>
							{t().dataInput.modeReplace}
						</button>
					</div>
				</div>
			</div>

			<div class="data-input-body">
				<div class="data-textarea-col">
					<div class="data-textarea-head">
						<label for="training-data-raw" class="field-label">
							{t().dataInput.textareaLabel}
						</label>
						<div class="data-preset-row">
							<button
								type="button"
								class="preset-link-btn"
								onClick={() => {
									setTargetLabel(0);
									setSampleName('');
									setRawText(EXAMPLE_ZERO_GRID);
								}}
							>
								{t().dataInput.presetZero}
							</button>
							<button
								type="button"
								class="preset-link-btn"
								onClick={() => {
									setTargetLabel(1);
									setSampleName('');
									setRawText(EXAMPLE_ONE_GRID);
								}}
							>
								{t().dataInput.presetOne}
							</button>
							<button
								type="button"
								class="preset-link-btn"
								onClick={() => {
									setSampleName('');
									setRawText(EXAMPLE_JSON);
								}}
							>
								{t().dataInput.presetJson}
							</button>
						</div>
					</div>
					<textarea
						id="training-data-raw"
						class="data-textarea"
						rows={8}
						spellcheck={false}
						value={rawText()}
						placeholder={t().dataInput.textareaPlaceholder}
						onInput={(e) => setRawText(e.currentTarget.value)}
					/>
				</div>

				<div class="data-preview-col">
					<span class="field-label">{t().dataInput.previewTitle}</span>
					<Show
						when={previewPixels()}
						fallback={
							<div class="preview-placeholder">
								<p class="helper-caption">{t().dataInput.previewEmpty}</p>
							</div>
						}
					>
						{(pixels) => (
							<div class="preview-grid-8" aria-hidden="true">
								<For each={pixels()} keyed={false}>
									{(px) => (
										<span
											class="thumb-cell"
											style={{ background: inkShade(px()) }}
										/>
									)}
								</For>
							</div>
						)}
					</Show>
					<Show when={rawText().trim().length > 0}>
						<p
							class={['parse-status', parsed().ok ? 'status-ok' : 'status-err']}
						>
							{(() => {
								const res = parsed();
								return res.ok
									? t().dataInput.readySummary(
											res.samples.length,
											formatLabel(res.format),
										)
									: errorMessage(res);
							})()}
						</p>
					</Show>
				</div>
			</div>

			<div class="data-input-footer">
				<button type="submit" class="btn-primary">
					<PlusCircleIcon size={14} />
					<span>
						{importMode() === 'replace'
							? t().dataInput.submitReplace
							: t().dataInput.submitAdd}
					</span>
				</button>

				<Show when={feedback()}>
					{(item) => (
						<p
							class={[
								'data-feedback',
								item().kind === 'ok' ? 'status-ok' : 'status-err',
							]}
							aria-live="polite"
						>
							{item().text}
						</p>
					)}
				</Show>
			</div>
		</form>
	);
}

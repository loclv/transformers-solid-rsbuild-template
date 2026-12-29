import { For, Show } from 'solid-js';
import './App.css';
import { DatasetGallery } from './components/DatasetGallery';
import { DecisionBoundary } from './components/DecisionBoundary';
import { DrawingPad } from './components/DrawingPad';
import { PauseIcon, PlayIcon } from './components/Icons';
import { LanguageSwitcher } from './components/LanguageSwitcher';
import { NetworkGraph } from './components/NetworkGraph';
import { NeuronInspector } from './components/NeuronInspector';
import { TrainingLab } from './components/TrainingLab';
import { useI18n } from './i18n';
import { GUIDED_STAGE_IDS, createNeuronLab } from './ml/createNeuronLab';

const App = () => {
	const lab = createNeuronLab();
	const { t } = useI18n();

	const hasSamples = () => lab.samples().length > 0;

	return (
		<div class="app-shell">
			{/* Strict 3-Zone Top Bar Contract */}
			<header class="topbar">
				<a href="#top" class="brand-wordmark">
					{t().meta.brand}
				</a>

				<nav class="top-nav" aria-label={t().nav.ariaLabel}>
					<a href="#draw-section" class="nav-link">
						{t().nav.draw}
					</a>
					<a href="#network-section" class="nav-link">
						{t().nav.network}
					</a>
					<a href="#loss-section" class="nav-link">
						{t().nav.loss}
					</a>
					<a href="#boundary-section" class="nav-link">
						{t().nav.boundary}
					</a>
					<a href="#dataset-section" class="nav-link">
						{t().nav.dataset}
					</a>
				</nav>

				<div class="top-action">
					<LanguageSwitcher />
					<button
						type="button"
						class="btn-primary"
						disabled={!hasSamples() && !lab.isTraining()}
						onClick={() =>
							lab.isTraining() ? lab.stopAutoTrain() : lab.trainBurst(20)
						}
					>
						<Show when={lab.isTraining()} fallback={<PlayIcon size={14} />}>
							<PauseIcon size={14} />
						</Show>
						<span>
							{lab.isTraining()
								? t().nav.pauseTraining
								: t().nav.trainBurst(20)}
						</span>
					</button>
				</div>
			</header>

			<main class="workspace" id="top">
				{/* Compact Hero + Live Run Summary + Guided 4-Step Bar */}
				<section class="intro-band">
					<div class="intro-copy">
						<h1 class="hero-title">{t().hero.title}</h1>
						<p class="hero-lead">{t().hero.lead}</p>
					</div>

					<div class="live-summary-line" aria-live="polite">
						<span class="mono-val">{t().hero.epochLabel(lab.epoch())}</span>
						<span aria-hidden="true">·</span>
						<span class="mono-val">
							{t().hero.lossLabel(lab.evaluation().loss.toFixed(3))}
						</span>
						<span aria-hidden="true">·</span>
						<span class="mono-val">
							{t().hero.accuracyLabel(
								Math.round(lab.evaluation().accuracy * 100),
							)}
						</span>
						<span aria-hidden="true">·</span>
						<span>{t().hero.samplesCount(lab.samples().length)}</span>
					</div>

					<div class="guided-bar">
						<div
							class="guided-tabs"
							role="tablist"
							aria-label={t().hero.guidedAriaLabel}
						>
							<For each={GUIDED_STAGE_IDS}>
								{(stageId) => (
									<button
										type="button"
										role="tab"
										aria-selected={
											lab.activeStage() === stageId ? 'true' : 'false'
										}
										class={[
											'stage-tab',
											{ active: lab.activeStage() === stageId },
										]}
										onClick={() => lab.selectStage(stageId)}
									>
										{t().hero.stages[stageId].label}
									</button>
								)}
							</For>
						</div>
						<p class="stage-goal">{t().hero.stages[lab.activeStage()].goal}</p>
					</div>
				</section>

				{/* Primary Two-Zone Interactive Sandbox: Drawing Pad + Interactive Network Graph */}
				<div class="sandbox-row">
					<DrawingPad
						pixels={lab.pixels()}
						canvasVersion={lab.canvasVersion()}
						trace={lab.trace()}
						closestExamples={lab.closestExamples()}
						selectedNeuron={lab.selectedNeuron()}
						epoch={lab.epoch()}
						sampleCounts={lab.sampleCounts()}
						onPixelsChange={lab.setPixels}
						onAddSample={lab.addSample}
						onLoadPreset={lab.loadPreset}
						onClear={lab.clearCanvas}
						onSelectNeuron={lab.setSelectedNeuron}
						onLoadSamplePixels={(px) => lab.loadSamplePixels(px)}
					/>

					<NetworkGraph
						trace={lab.trace()}
						weights={lab.weights()}
						selectedNeuron={lab.selectedNeuron()}
						showEdgeLabels={lab.showEdgeLabels()}
						pulseTick={lab.pulseTick()}
						onToggleEdgeLabels={lab.toggleEdgeLabels}
						onSelectNeuron={lab.setSelectedNeuron}
					/>
				</div>

				{/* Deep Neuron Inspector + Training & Loss Lab */}
				<div class="analysis-row">
					<NeuronInspector
						selected={lab.selectedNeuron()}
						trace={lab.trace()}
						weights={lab.weights()}
						lastBackprop={lab.lastBackprop()}
						epoch={lab.epoch()}
						onSelectNeuron={lab.setSelectedNeuron}
						onBiasChange={lab.setBias}
					/>

					<TrainingLab
						epoch={lab.epoch()}
						isTraining={lab.isTraining()}
						learningRate={lab.learningRate()}
						history={lab.history()}
						evaluation={lab.evaluation()}
						samples={lab.samples()}
						currentPixels={lab.pixels()}
						activePipelineStep={lab.activePipelineStep()}
						onLearningRateChange={lab.setLearningRate}
						onStepOne={() => lab.stepOneEpoch(true)}
						onTrainBurst={lab.trainBurst}
						onToggleAutoTrain={lab.toggleAutoTrain}
						onResetWeights={lab.resetWeights}
						onInspectSample={(sample) =>
							lab.loadSamplePixels(sample.pixels, true)
						}
					/>
				</div>

				{/* Interactive 2D Decision Boundary Heatmap */}
				<DecisionBoundary
					weights={lab.weights()}
					samples={lab.samples()}
					evaluation={lab.evaluation()}
					currentPixels={lab.pixels()}
					selectedNeuron={lab.selectedNeuron()}
					epoch={lab.epoch()}
					onProbePixels={(px) => lab.loadSamplePixels(px)}
				/>

				{/* Interactive Training Dataset Gallery */}
				<DatasetGallery
					samples={lab.samples()}
					evaluation={lab.evaluation()}
					onLoadSample={(sample) => lab.loadSamplePixels(sample.pixels, true)}
					onImportSamples={lab.importSamples}
					onDeleteSample={lab.deleteSample}
					onResetDataset={lab.resetDataset}
				/>
			</main>

			<footer class="app-footer">
				<span>{t().meta.footerSubtitle}</span>
				<span aria-hidden="true">·</span>
				<span>{t().meta.footerBuiltWith}</span>
			</footer>
		</div>
	);
};

export default App;

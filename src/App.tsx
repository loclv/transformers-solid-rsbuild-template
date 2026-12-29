import { For } from 'solid-js';
import './App.css';
import { DatasetGallery } from './components/DatasetGallery';
import { DecisionBoundary } from './components/DecisionBoundary';
import { DrawingPad } from './components/DrawingPad';
import { NetworkGraph } from './components/NetworkGraph';
import { NeuronInspector } from './components/NeuronInspector';
import { TrainingLab } from './components/TrainingLab';
import { GUIDED_STAGES, createNeuronLab } from './ml/createNeuronLab';

const App = () => {
	const lab = createNeuronLab();

	return (
		<div class="app-shell">
			{/* Strict 3-Zone Top Bar Contract */}
			<header class="topbar">
				<a href="#top" class="brand-wordmark">
					NeuronLab
				</a>

				<nav class="top-nav" aria-label="Primary sections">
					<a href="#draw-section" class="nav-link">
						Draw
					</a>
					<a href="#network-section" class="nav-link">
						Network
					</a>
					<a href="#loss-section" class="nav-link">
						Loss & Weights
					</a>
					<a href="#boundary-section" class="nav-link">
						Boundary
					</a>
					<a href="#dataset-section" class="nav-link">
						Training Data
					</a>
				</nav>

				<div class="top-action">
					<button
						type="button"
						class="btn-primary"
						onClick={() =>
							lab.isTraining() ? lab.stopAutoTrain() : lab.trainBurst(20)
						}
					>
						{lab.isTraining() ? 'Pause Training' : 'Train 20 Epochs'}
					</button>
				</div>
			</header>

			<main class="workspace" id="top">
				{/* Compact Hero + Live Run Summary + Guided 4-Step Bar */}
				<section class="intro-band">
					<div class="intro-copy">
						<h1 class="hero-title">How a Neural Network Learns 0 vs 1</h1>
						<p class="hero-lead">
							Draw handwritten digits, inspect every neuron's 8×8 weights and
							math, add your own training examples, and watch cross-entropy loss
							drop using Transformers.js tensors.
						</p>
					</div>

					<div class="live-summary-line" aria-live="polite">
						<span class="mono-val">Epoch {lab.epoch()}</span>
						<span aria-hidden="true">·</span>
						<span class="mono-val">
							Loss {lab.evaluation().loss.toFixed(3)}
						</span>
						<span aria-hidden="true">·</span>
						<span class="mono-val">
							Accuracy {Math.round(lab.evaluation().accuracy * 100)}%
						</span>
						<span aria-hidden="true">·</span>
						<span>{lab.samples().length} training samples</span>
					</div>

					<div class="guided-bar">
						<div
							class="guided-tabs"
							role="tablist"
							aria-label="Guided learning stages"
						>
							<For each={GUIDED_STAGES}>
								{(stage) => (
									<button
										type="button"
										role="tab"
										aria-selected={
											lab.activeStage() === stage.id ? 'true' : 'false'
										}
										class={[
											'stage-tab',
											{ active: lab.activeStage() === stage.id },
										]}
										onClick={() => lab.selectStage(stage.id)}
									>
										{stage.label}
									</button>
								)}
							</For>
						</div>
						<p class="stage-goal">{lab.currentStageInfo().goal}</p>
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
					onDeleteSample={lab.deleteSample}
					onResetDataset={lab.resetDataset}
				/>
			</main>

			<footer class="app-footer">
				<span>NeuronLab · Interactive 0 vs 1 Neural Network Education Lab</span>
				<span aria-hidden="true">·</span>
				<span>Built with @huggingface/transformers Tensors & SolidJS</span>
			</footer>
		</div>
	);
};

export default App;

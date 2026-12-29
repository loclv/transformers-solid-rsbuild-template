import { For, createMemo, createSignal, onCleanup } from 'solid-js';
import './App.css';
import { DatasetGallery } from './components/DatasetGallery';
import { DrawingPad } from './components/DrawingPad';
import { NetworkGraph } from './components/NetworkGraph';
import { NeuronInspector } from './components/NeuronInspector';
import { TrainingLab } from './components/TrainingLab';
import {
	INPUT_SIZE,
	createStarterDataset,
	loadSavedDataset,
	saveDataset,
	type DigitLabel,
	type TrainingSample,
} from './ml/dataset';
import {
	DigitNeuralNetwork,
	findClosestExamples,
	type BackpropSummary,
	type EpochMetric,
	type SelectedNeuron,
} from './ml/network';

interface GuidedStage {
	id: number;
	label: string;
	goal: string;
}

const GUIDED_STAGES: GuidedStage[] = [
	{
		id: 0,
		label: '1. Untrained Guess',
		goal: 'Start with random weights and draw a 0 or 1. Notice the network guesses near 50/50 and Loss stays high (~0.69).',
	},
	{
		id: 1,
		label: '2. Inspect Neurons',
		goal: 'Click any pixel, Hidden Neuron H1–H6, or Output 0/1 to inspect its 8×8 weight filter, dot product z, and Sigmoid curve.',
	},
	{
		id: 2,
		label: '3. Train & Watch Loss Drop',
		goal: 'Run training epochs to watch Cross-Entropy Loss fall while Hidden Neurons carve out oval "0" rings and vertical "1" spines.',
	},
	{
		id: 3,
		label: '4. Add Your Own Data',
		goal: 'Draw your own style of 0 or 1, click Add Drawing as "0" or "1", then retrain to see how new data reshapes weights.',
	},
];

const App = () => {
	// Core neural network instance powered by @huggingface/transformers Tensors
	const net = new DigitNeuralNetwork();
	const initialSamples = loadSavedDataset();
	const initialSample0 =
		initialSamples.find((s) => s.label === 0) ?? initialSamples[0];
	const initialEval = net.evaluate(initialSamples);

	const [samples, setSamples] = createSignal<TrainingSample[]>(initialSamples);
	const [pixels, setPixels] = createSignal<number[]>(
		initialSample0
			? [...initialSample0.pixels]
			: new Array<number>(INPUT_SIZE).fill(0),
	);
	const [canvasVersion, setCanvasVersion] = createSignal(1);
	const [weights, setWeights] = createSignal(net.getSnapshot());
	const [epoch, setEpoch] = createSignal(0);
	const [learningRate, setLearningRate] = createSignal(0.55);
	const [isTraining, setIsTraining] = createSignal(false);
	const [evaluation, setEvaluation] =
		createSignal<BackpropSummary>(initialEval);
	const [lastBackprop, setLastBackprop] = createSignal<BackpropSummary | null>(
		null,
	);
	const [history, setHistory] = createSignal<EpochMetric[]>([
		{ epoch: 0, loss: initialEval.loss, accuracy: initialEval.accuracy },
	]);
	const [selectedNeuron, setSelectedNeuron] = createSignal<SelectedNeuron>({
		layer: 'hidden',
		index: 0,
	});
	const [showEdgeLabels, setShowEdgeLabels] = createSignal(false);
	const [activeStage, setActiveStage] = createSignal(0);
	const [activePipelineStep, setActivePipelineStep] = createSignal(0);
	const [pulseTick, setPulseTick] = createSignal(0);

	let trainInterval: number | undefined;
	let stepAnimTimers: number[] = [];

	function clearStepTimers(): void {
		for (const id of stepAnimTimers) window.clearTimeout(id);
		stepAnimTimers = [];
	}

	function stopAutoTrain(): void {
		if (trainInterval !== undefined) {
			window.clearInterval(trainInterval);
			trainInterval = undefined;
		}
		setIsTraining(false);
	}

	onCleanup(() => {
		stopAutoTrain();
		clearStepTimers();
	});

	// Reactive forward pass & similarity calculations
	const trace = createMemo(() => {
		// Read weights() to establish reactive dependency on weight/bias updates
		weights();
		return net.forward(pixels());
	});

	const closestExamples = createMemo(() =>
		findClosestExamples(pixels(), samples(), 3),
	);

	const sampleCounts = createMemo(() => {
		const list = samples();
		let zeros = 0;
		let ones = 0;
		for (const item of list) {
			if (item.label === 0) zeros++;
			else ones++;
		}
		return { zeros, ones };
	});

	function runSingleEpoch(animatePipeline = false): void {
		const list = samples();
		if (list.length === 0) return;

		const summary = net.trainOneEpoch(list, learningRate());
		setWeights(net.getSnapshot());
		setEpoch(summary.epoch);
		setEvaluation(summary);
		setLastBackprop(summary);
		setHistory((prev) => [
			...prev.slice(-119),
			{
				epoch: summary.epoch,
				loss: summary.loss,
				accuracy: summary.accuracy,
			},
		]);
		setPulseTick((t) => t + 1);

		if (animatePipeline) {
			clearStepTimers();
			setActivePipelineStep(0);
			stepAnimTimers = [
				window.setTimeout(() => setActivePipelineStep(1), 130),
				window.setTimeout(() => setActivePipelineStep(2), 260),
				window.setTimeout(() => setActivePipelineStep(3), 390),
			];
		} else {
			setActivePipelineStep((s) => (s + 1) % 4);
		}
	}

	function handleTrainBurst(count: number): void {
		stopAutoTrain();
		const list = samples();
		if (list.length === 0) return;

		let remaining = count;
		setIsTraining(true);
		trainInterval = window.setInterval(() => {
			if (remaining <= 0) {
				stopAutoTrain();
				return;
			}
			runSingleEpoch(false);
			remaining--;
		}, 55);
	}

	function handleToggleAutoTrain(): void {
		if (isTraining()) {
			stopAutoTrain();
			return;
		}
		setActiveStage(2);
		setIsTraining(true);
		trainInterval = window.setInterval(() => {
			runSingleEpoch(false);
			if (net.epoch >= 200 || (net.lastBackprop?.loss ?? 1) < 0.015) {
				stopAutoTrain();
			}
		}, 75);
	}

	function handleResetWeights(): void {
		stopAutoTrain();
		net.resetRandom();
		const evalNow = net.evaluate(samples());
		setWeights(net.getSnapshot());
		setEpoch(0);
		setEvaluation(evalNow);
		setLastBackprop(null);
		setHistory([{ epoch: 0, loss: evalNow.loss, accuracy: evalNow.accuracy }]);
		setActivePipelineStep(0);
	}

	function handleAddSample(label: DigitLabel): void {
		const current = [...pixels()];
		const countForLabel = samples().filter((s) => s.label === label).length + 1;
		const newSample: TrainingSample = {
			id: `student-${label}-${Date.now()}`,
			label,
			pixels: current,
			name: `Your ${label} #${countForLabel}`,
			source: 'student',
		};
		const next = [newSample, ...samples()];
		setSamples(next);
		saveDataset(next);
		setEvaluation(net.evaluate(next));
	}

	function handleDeleteSample(id: string): void {
		const next = samples().filter((s) => s.id !== id);
		setSamples(next);
		saveDataset(next);
		setEvaluation(net.evaluate(next));
	}

	function handleResetDataset(): void {
		const fresh = createStarterDataset();
		setSamples(fresh);
		saveDataset(fresh);
		setEvaluation(net.evaluate(fresh));
	}

	function handleLoadPreset(label: DigitLabel): void {
		const matches = samples().filter((s) => s.label === label);
		if (matches.length === 0) return;
		const pick = matches[Math.floor(Math.random() * matches.length)];
		setPixels([...pick.pixels]);
		setCanvasVersion((v) => v + 1);
	}

	function handleLoadSamplePixels(nextPixels: number[]): void {
		setPixels([...nextPixels]);
		setCanvasVersion((v) => v + 1);
	}

	function handleClearCanvas(): void {
		setPixels(new Array<number>(INPUT_SIZE).fill(0));
		setCanvasVersion((v) => v + 1);
	}

	function handleBiasChange(
		layer: 'hidden' | 'output',
		index: number,
		value: number,
	): void {
		net.setBias(layer, index, value);
		setWeights(net.getSnapshot());
		setEvaluation(net.evaluate(samples()));
	}

	function handleSelectStage(stageId: number): void {
		setActiveStage(stageId);
		if (stageId === 0) {
			handleResetWeights();
			handleLoadPreset(0);
		} else if (stageId === 1) {
			setSelectedNeuron({ layer: 'hidden', index: 0 });
			document
				.getElementById('network-section')
				?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
		} else if (stageId === 2) {
			handleTrainBurst(25);
		} else if (stageId === 3) {
			handleClearCanvas();
			document
				.getElementById('draw-section')
				?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
		}
	}

	const currentStageInfo = () =>
		GUIDED_STAGES[activeStage()] ?? GUIDED_STAGES[0];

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
					<a href="#dataset-section" class="nav-link">
						Training Data
					</a>
				</nav>

				<div class="top-action">
					<button
						type="button"
						class="btn-primary"
						onClick={() =>
							isTraining() ? stopAutoTrain() : handleTrainBurst(20)
						}
					>
						{isTraining() ? 'Pause Training' : 'Train 20 Epochs'}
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
						<span class="mono-val">Epoch {epoch()}</span>
						<span aria-hidden="true">·</span>
						<span class="mono-val">Loss {evaluation().loss.toFixed(3)}</span>
						<span aria-hidden="true">·</span>
						<span class="mono-val">
							Accuracy {Math.round(evaluation().accuracy * 100)}%
						</span>
						<span aria-hidden="true">·</span>
						<span>{samples().length} training samples</span>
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
											activeStage() === stage.id ? 'true' : 'false'
										}
										class={[
											'stage-tab',
											{ active: activeStage() === stage.id },
										]}
										onClick={() => handleSelectStage(stage.id)}
									>
										{stage.label}
									</button>
								)}
							</For>
						</div>
						<p class="stage-goal">{currentStageInfo().goal}</p>
					</div>
				</section>

				{/* Primary Two-Zone Interactive Sandbox: Drawing Pad + Interactive Network Graph */}
				<div class="sandbox-row">
					<DrawingPad
						pixels={pixels()}
						canvasVersion={canvasVersion()}
						trace={trace()}
						closestExamples={closestExamples()}
						selectedNeuron={selectedNeuron()}
						epoch={epoch()}
						sampleCounts={sampleCounts()}
						onPixelsChange={(next) => setPixels(next)}
						onAddSample={handleAddSample}
						onLoadPreset={handleLoadPreset}
						onClear={handleClearCanvas}
						onSelectNeuron={(n) => setSelectedNeuron(n)}
						onLoadSamplePixels={handleLoadSamplePixels}
					/>

					<NetworkGraph
						trace={trace()}
						weights={weights()}
						selectedNeuron={selectedNeuron()}
						showEdgeLabels={showEdgeLabels()}
						pulseTick={pulseTick()}
						onToggleEdgeLabels={() => setShowEdgeLabels((v) => !v)}
						onSelectNeuron={(n) => setSelectedNeuron(n)}
					/>
				</div>

				{/* Deep Neuron Inspector + Training & Loss Lab */}
				<div class="analysis-row">
					<NeuronInspector
						selected={selectedNeuron()}
						trace={trace()}
						weights={weights()}
						lastBackprop={lastBackprop()}
						epoch={epoch()}
						onSelectNeuron={(n) => setSelectedNeuron(n)}
						onBiasChange={handleBiasChange}
					/>

					<TrainingLab
						epoch={epoch()}
						isTraining={isTraining()}
						learningRate={learningRate()}
						history={history()}
						evaluation={evaluation()}
						samples={samples()}
						currentPixels={pixels()}
						activePipelineStep={activePipelineStep()}
						onLearningRateChange={(lr) => setLearningRate(lr)}
						onStepOne={() => runSingleEpoch(true)}
						onTrainBurst={handleTrainBurst}
						onToggleAutoTrain={handleToggleAutoTrain}
						onResetWeights={handleResetWeights}
						onInspectSample={(sample) => {
							handleLoadSamplePixels(sample.pixels);
							document
								.getElementById('draw-section')
								?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
						}}
					/>
				</div>

				{/* Interactive Training Dataset Gallery */}
				<DatasetGallery
					samples={samples()}
					evaluation={evaluation()}
					onLoadSample={(sample) => {
						handleLoadSamplePixels(sample.pixels);
						document
							.getElementById('draw-section')
							?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
					}}
					onDeleteSample={handleDeleteSample}
					onResetDataset={handleResetDataset}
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

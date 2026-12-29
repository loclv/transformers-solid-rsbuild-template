import { createMemo, createSignal, onCleanup } from 'solid-js';
import {
	INPUT_SIZE,
	createStarterDataset,
	loadSavedDataset,
	saveDataset,
	type DigitLabel,
	type TrainingSample,
} from './dataset';
import {
	DigitNeuralNetwork,
	findClosestExamples,
	type BackpropSummary,
	type EpochMetric,
	type SelectedNeuron,
} from './network';

export interface GuidedStage {
	id: number;
	label: string;
	goal: string;
}

export const GUIDED_STAGES: readonly GuidedStage[] = [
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

function scrollToSection(id: string): void {
	document
		.getElementById(id)
		?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/**
 * Reactive controller for NeuronLab: owns the Transformers.js DigitNeuralNetwork,
 * dataset persistence, training timers, and derived forward/similarity computations.
 */
export function createNeuronLab() {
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

	// Reactive forward pass tracks both weights() and pixels()
	const trace = createMemo(() => {
		weights();
		return net.forward(pixels());
	});

	const closestExamples = createMemo(() =>
		findClosestExamples(pixels(), samples(), 3),
	);

	const sampleCounts = createMemo(() => {
		let zeros = 0;
		let ones = 0;
		for (const item of samples()) {
			if (item.label === 0) zeros++;
			else ones++;
		}
		return { zeros, ones };
	});

	const currentStageInfo = createMemo(
		() => GUIDED_STAGES[activeStage()] ?? GUIDED_STAGES[0],
	);

	function stepOneEpoch(animatePipeline = false): void {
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

	function trainBurst(count: number): void {
		stopAutoTrain();
		if (samples().length === 0) return;

		let remaining = count;
		setIsTraining(true);
		trainInterval = window.setInterval(() => {
			if (remaining <= 0) {
				stopAutoTrain();
				return;
			}
			stepOneEpoch(false);
			remaining--;
		}, 55);
	}

	function toggleAutoTrain(): void {
		if (isTraining()) {
			stopAutoTrain();
			return;
		}
		setActiveStage(2);
		setIsTraining(true);
		trainInterval = window.setInterval(() => {
			stepOneEpoch(false);
			if (net.epoch >= 200 || (net.lastBackprop?.loss ?? 1) < 0.015) {
				stopAutoTrain();
			}
		}, 75);
	}

	function resetWeights(): void {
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

	function addSample(label: DigitLabel): void {
		const countForLabel = samples().filter((s) => s.label === label).length + 1;
		const newSample: TrainingSample = {
			id: `student-${label}-${Date.now()}`,
			label,
			pixels: [...pixels()],
			name: `Your ${label} #${countForLabel}`,
			source: 'student',
		};
		const next = [newSample, ...samples()];
		setSamples(next);
		saveDataset(next);
		setEvaluation(net.evaluate(next));
	}

	function deleteSample(id: string): void {
		const next = samples().filter((s) => s.id !== id);
		setSamples(next);
		saveDataset(next);
		setEvaluation(net.evaluate(next));
	}

	function resetDataset(): void {
		const fresh = createStarterDataset();
		setSamples(fresh);
		saveDataset(fresh);
		setEvaluation(net.evaluate(fresh));
	}

	function loadSamplePixels(nextPixels: number[], scrollToPad = false): void {
		setPixels([...nextPixels]);
		setCanvasVersion((v) => v + 1);
		if (scrollToPad) scrollToSection('draw-section');
	}

	function loadPreset(label: DigitLabel): void {
		const matches = samples().filter((s) => s.label === label);
		if (matches.length === 0) return;
		const pick = matches[Math.floor(Math.random() * matches.length)];
		loadSamplePixels(pick.pixels);
	}

	function clearCanvas(): void {
		loadSamplePixels(new Array<number>(INPUT_SIZE).fill(0));
	}

	function setBias(
		layer: 'hidden' | 'output',
		index: number,
		value: number,
	): void {
		net.setBias(layer, index, value);
		setWeights(net.getSnapshot());
		setEvaluation(net.evaluate(samples()));
	}

	function selectStage(stageId: number): void {
		setActiveStage(stageId);
		if (stageId === 0) {
			resetWeights();
			loadPreset(0);
		} else if (stageId === 1) {
			setSelectedNeuron({ layer: 'hidden', index: 0 });
			scrollToSection('network-section');
		} else if (stageId === 2) {
			trainBurst(25);
		} else if (stageId === 3) {
			clearCanvas();
			scrollToSection('draw-section');
		}
	}

	return {
		// Reactive state accessors
		samples,
		pixels,
		canvasVersion,
		weights,
		epoch,
		learningRate,
		isTraining,
		evaluation,
		lastBackprop,
		history,
		selectedNeuron,
		showEdgeLabels,
		activeStage,
		activePipelineStep,
		pulseTick,
		// Derived computations
		trace,
		closestExamples,
		sampleCounts,
		currentStageInfo,
		// Imperative actions
		setPixels,
		setLearningRate,
		setSelectedNeuron,
		toggleEdgeLabels: () => setShowEdgeLabels((v) => !v),
		stepOneEpoch,
		trainBurst,
		toggleAutoTrain,
		stopAutoTrain,
		resetWeights,
		addSample,
		deleteSample,
		resetDataset,
		loadPreset,
		loadSamplePixels,
		clearCanvas,
		setBias,
		selectStage,
	};
}

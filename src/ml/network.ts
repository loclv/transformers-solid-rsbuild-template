import {
	Tensor,
	cos_sim,
	dot,
	env,
	pipeline,
	randn,
	RawImage,
	softmax,
} from '@huggingface/transformers';
import {
	GRID_SIZE,
	INPUT_SIZE,
	type DigitLabel,
	type TrainingSample,
} from './dataset';

export const HIDDEN_SIZE = 6;
export const OUTPUT_SIZE = 2;

export type SelectedNeuron =
	| { layer: 'input'; index: number }
	| { layer: 'hidden'; index: number }
	| { layer: 'output'; index: number };

export interface ForwardTrace {
	inputPixels: number[]; // [64]
	hiddenZ: number[]; // [6] pre-activations
	hiddenA: number[]; // [6] sigmoid activations
	outputZ: number[]; // [2] logits
	probs: [number, number]; // [P(0), P(1)] via Transformers.js softmax
	predicted: DigitLabel;
	confidence: number;
}

export interface BackpropSummary {
	epoch: number;
	loss: number;
	accuracy: number;
	hiddenGradZ: number[]; // average |dL/dz| or signed dL/dz on last sample
	outputGradZ: [number, number];
	avgWeightDeltaW1: number[]; // per hidden neuron avg |Δw|
	avgWeightDeltaW2: [number, number];
	sampleLosses: Record<
		string,
		{ loss: number; predicted: DigitLabel; probTrue: number }
	>;
	hardestSampleId: string | null;
}

export interface EpochMetric {
	epoch: number;
	loss: number;
	accuracy: number;
}

export interface SimilarExample {
	sample: TrainingSample;
	similarity: number;
}

export interface NetworkWeightsSnapshot {
	w1: number[][]; // [6][64]
	b1: number[]; // [6]
	w2: number[][]; // [2][6]
	b2: number[]; // [2]
}

function sigmoidScalar(z: number): number {
	return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

function float32Zeros(length: number): Tensor {
	return new Tensor('float32', new Float32Array(length), [length]);
}

/**
 * Interactive Neural Network built directly on @huggingface/transformers Tensors,
 * dot product, and softmax for step-by-step student inspection.
 *
 * Architecture: 64 inputs (8x8 pixels) -> 6 hidden neurons (sigmoid) -> 2 outputs (softmax: 0 vs 1)
 */
export class DigitNeuralNetwork {
	// Weight & bias tensors stored as genuine @huggingface/transformers Tensor instances
	w1: Tensor; // shape [HIDDEN_SIZE, INPUT_SIZE] = [6, 64]
	b1: Tensor; // shape [HIDDEN_SIZE] = [6]
	w2: Tensor; // shape [OUTPUT_SIZE, HIDDEN_SIZE] = [2, 6]
	b2: Tensor; // shape [OUTPUT_SIZE] = [2]

	epoch = 0;
	lastBackprop: BackpropSummary | null = null;

	// Reusable row scratch buffers prevent heap churn during training bursts
	private readonly rowScratchInput = new Array<number>(INPUT_SIZE);
	private readonly rowScratchHidden = new Array<number>(HIDDEN_SIZE);

	constructor() {
		this.w1 = randn([HIDDEN_SIZE, INPUT_SIZE]).mul_(0.35);
		this.b1 = float32Zeros(HIDDEN_SIZE);
		this.w2 = randn([OUTPUT_SIZE, HIDDEN_SIZE]).mul_(0.45);
		this.b2 = float32Zeros(OUTPUT_SIZE);
	}

	resetRandom(): void {
		this.w1 = randn([HIDDEN_SIZE, INPUT_SIZE]).mul_(0.35);
		this.b1 = float32Zeros(HIDDEN_SIZE);
		this.w2 = randn([OUTPUT_SIZE, HIDDEN_SIZE]).mul_(0.45);
		this.b2 = float32Zeros(OUTPUT_SIZE);
		this.epoch = 0;
		this.lastBackprop = null;
	}

	private copyRowInto(
		tensor: Tensor,
		row: number,
		cols: number,
		target: number[],
	): number[] {
		const data = tensor.data as Float32Array;
		const start = row * cols;
		for (let i = 0; i < cols; i++) {
			target[i] = data[start + i] ?? 0;
		}
		return target;
	}

	getRow(tensor: Tensor, row: number, cols: number): number[] {
		return this.copyRowInto(tensor, row, cols, new Array<number>(cols));
	}

	getSnapshot(): NetworkWeightsSnapshot {
		const w1: number[][] = [];
		for (let h = 0; h < HIDDEN_SIZE; h++) {
			w1.push(this.getRow(this.w1, h, INPUT_SIZE));
		}
		const w2: number[][] = [];
		for (let o = 0; o < OUTPUT_SIZE; o++) {
			w2.push(this.getRow(this.w2, o, HIDDEN_SIZE));
		}
		return {
			w1,
			b1: Array.from(this.b1.data as Float32Array),
			w2,
			b2: Array.from(this.b2.data as Float32Array),
		};
	}

	setBias(layer: 'hidden' | 'output', index: number, value: number): void {
		if (!Number.isFinite(value)) return;
		const target = layer === 'hidden' ? this.b1 : this.b2;
		const buf = target.data as Float32Array;
		if (index < 0 || index >= buf.length) return;
		buf[index] = Math.max(-10, Math.min(10, value));
	}

	/**
	 * Forward pass using Transformers.js Tensor ops, dot(), and softmax().
	 */
	forward(pixels: number[]): ForwardTrace {
		const b1Data = this.b1.data as Float32Array;
		const b2Data = this.b2.data as Float32Array;

		const hiddenZ = new Array<number>(HIDDEN_SIZE);
		const hiddenA = new Array<number>(HIDDEN_SIZE);

		for (let h = 0; h < HIDDEN_SIZE; h++) {
			const weights = this.copyRowInto(
				this.w1,
				h,
				INPUT_SIZE,
				this.rowScratchInput,
			);
			const z = dot(weights, pixels) + (b1Data[h] ?? 0);
			hiddenZ[h] = z;
			hiddenA[h] = sigmoidScalar(z);
		}

		const outputZ = new Array<number>(OUTPUT_SIZE);
		for (let o = 0; o < OUTPUT_SIZE; o++) {
			const weights = this.copyRowInto(
				this.w2,
				o,
				HIDDEN_SIZE,
				this.rowScratchHidden,
			);
			outputZ[o] = dot(weights, hiddenA) + (b2Data[o] ?? 0);
		}

		// Use Transformers.js softmax for probability distribution over [0, 1]
		const probsArr = softmax(outputZ);
		const probs: [number, number] = [probsArr[0] ?? 0.5, probsArr[1] ?? 0.5];
		const predicted: DigitLabel = probs[1] > probs[0] ? 1 : 0;
		const confidence = predicted === 1 ? probs[1] : probs[0];

		return {
			inputPixels: pixels,
			hiddenZ,
			hiddenA,
			outputZ,
			probs,
			predicted,
			confidence,
		};
	}

	/**
	 * Evaluate cross-entropy loss and accuracy over a dataset without modifying weights.
	 */
	evaluate(samples: TrainingSample[]): BackpropSummary {
		let totalLoss = 0;
		let correct = 0;
		let hardestId: string | null = null;
		let hardestLoss = -1;
		const sampleLosses: BackpropSummary['sampleLosses'] = {};

		for (const sample of samples) {
			const trace = this.forward(sample.pixels);
			const probTrue = Math.max(1e-7, trace.probs[sample.label]);
			const loss = -Math.log(probTrue);
			totalLoss += loss;
			if (trace.predicted === sample.label) correct++;
			if (loss > hardestLoss) {
				hardestLoss = loss;
				hardestId = sample.id;
			}
			sampleLosses[sample.id] = {
				loss,
				predicted: trace.predicted,
				probTrue,
			};
		}

		const n = Math.max(1, samples.length);
		return {
			epoch: this.epoch,
			loss: totalLoss / n,
			accuracy: correct / n,
			hiddenGradZ: new Array<number>(HIDDEN_SIZE).fill(0),
			outputGradZ: [0, 0],
			avgWeightDeltaW1: new Array<number>(HIDDEN_SIZE).fill(0),
			avgWeightDeltaW2: [0, 0],
			sampleLosses,
			hardestSampleId: hardestId,
		};
	}

	/**
	 * Run 1 full-batch gradient descent epoch:
	 * Forward -> Cross-Entropy Loss -> Backpropagation -> Weight & Bias Tensor Update.
	 */
	trainOneEpoch(
		samples: TrainingSample[],
		learningRate: number,
	): BackpropSummary {
		if (
			samples.length === 0 ||
			!Number.isFinite(learningRate) ||
			learningRate <= 0
		) {
			return this.evaluate(samples);
		}

		const dW1 = new Float32Array(HIDDEN_SIZE * INPUT_SIZE);
		const dB1 = new Float32Array(HIDDEN_SIZE);
		const dW2 = new Float32Array(OUTPUT_SIZE * HIDDEN_SIZE);
		const dB2 = new Float32Array(OUTPUT_SIZE);

		const w2Data = this.w2.data as Float32Array;
		let totalLoss = 0;
		let correct = 0;
		let hardestId: string | null = null;
		let hardestLoss = -1;
		const sampleLosses: BackpropSummary['sampleLosses'] = {};
		const hiddenGradAccum = new Array<number>(HIDDEN_SIZE).fill(0);
		const outputGradAccum: [number, number] = [0, 0];

		for (const sample of samples) {
			const trace = this.forward(sample.pixels);
			const probTrue = Math.max(1e-7, trace.probs[sample.label]);
			const sampleLoss = -Math.log(probTrue);
			totalLoss += sampleLoss;
			if (trace.predicted === sample.label) correct++;
			if (sampleLoss > hardestLoss) {
				hardestLoss = sampleLoss;
				hardestId = sample.id;
			}
			sampleLosses[sample.id] = {
				loss: sampleLoss,
				predicted: trace.predicted,
				probTrue,
			};

			// Output gradient for Softmax + Cross-Entropy: dL/dz_o = p_o - y_o
			const dz2: [number, number] = [
				trace.probs[0] - (sample.label === 0 ? 1 : 0),
				trace.probs[1] - (sample.label === 1 ? 1 : 0),
			];
			outputGradAccum[0] += dz2[0];
			outputGradAccum[1] += dz2[1];

			for (let o = 0; o < OUTPUT_SIZE; o++) {
				const dz2o = dz2[o] ?? 0;
				dB2[o] = (dB2[o] ?? 0) + dz2o;
				const rowOffset = o * HIDDEN_SIZE;
				for (let h = 0; h < HIDDEN_SIZE; h++) {
					const idx = rowOffset + h;
					dW2[idx] = (dW2[idx] ?? 0) + dz2o * (trace.hiddenA[h] ?? 0);
				}
			}

			// Hidden gradient: dL/dz_h = (sum_o dz2_o * W2[o, h]) * a_h * (1 - a_h)
			for (let h = 0; h < HIDDEN_SIZE; h++) {
				let upstream = 0;
				for (let o = 0; o < OUTPUT_SIZE; o++) {
					upstream += (dz2[o] ?? 0) * (w2Data[o * HIDDEN_SIZE + h] ?? 0);
				}
				const aH = trace.hiddenA[h] ?? 0;
				const sigmoidDeriv = aH * (1 - aH);
				const dz1 = upstream * sigmoidDeriv;
				hiddenGradAccum[h] = (hiddenGradAccum[h] ?? 0) + dz1;
				dB1[h] = (dB1[h] ?? 0) + dz1;
				const rowOffset = h * INPUT_SIZE;
				for (let i = 0; i < INPUT_SIZE; i++) {
					const idx = rowOffset + i;
					dW1[idx] = (dW1[idx] ?? 0) + dz1 * (sample.pixels[i] ?? 0);
				}
			}
		}

		const invN = 1 / samples.length;
		const weightDecay = 0.002; // keeps learned weight heatmaps crisp & interpretable

		// Build gradient Tensors via @huggingface/transformers and compute parameter steps
		const gradW1Tensor = new Tensor('float32', dW1, [HIDDEN_SIZE, INPUT_SIZE]);
		const gradB1Tensor = new Tensor('float32', dB1, [HIDDEN_SIZE]);
		const gradW2Tensor = new Tensor('float32', dW2, [OUTPUT_SIZE, HIDDEN_SIZE]);
		const gradB2Tensor = new Tensor('float32', dB2, [OUTPUT_SIZE]);

		// Apply L2 regularization + scaled gradient descent directly on Tensor buffers
		const applyStep = (
			param: Tensor,
			grad: Tensor,
			decay: number,
		): Float32Array => {
			const pData = param.data as Float32Array;
			const gData = grad.data as Float32Array;
			const step = new Float32Array(pData.length);
			for (let i = 0; i < pData.length; i++) {
				const pVal = pData[i] ?? 0;
				const gVal = gData[i] ?? 0;
				const delta = (gVal * invN + pVal * decay) * learningRate;
				step[i] = delta;
				pData[i] = pVal - delta;
			}
			return step;
		};

		const stepW1Data = applyStep(this.w1, gradW1Tensor, weightDecay);
		applyStep(this.b1, gradB1Tensor, 0);
		const stepW2Data = applyStep(this.w2, gradW2Tensor, weightDecay);
		applyStep(this.b2, gradB2Tensor, 0);

		// Compute average magnitude of weight changes per neuron for educational readout
		const avgWeightDeltaW1 = new Array<number>(HIDDEN_SIZE).fill(0);
		for (let h = 0; h < HIDDEN_SIZE; h++) {
			let sumAbs = 0;
			const offset = h * INPUT_SIZE;
			for (let i = 0; i < INPUT_SIZE; i++) {
				sumAbs += Math.abs(stepW1Data[offset + i] ?? 0);
			}
			avgWeightDeltaW1[h] = sumAbs / INPUT_SIZE;
		}

		const avgWeightDeltaW2: [number, number] = [0, 0];
		for (let o = 0; o < OUTPUT_SIZE; o++) {
			let sumAbs = 0;
			for (let h = 0; h < HIDDEN_SIZE; h++) {
				sumAbs += Math.abs(stepW2Data[o * HIDDEN_SIZE + h] ?? 0);
			}
			avgWeightDeltaW2[o] = sumAbs / HIDDEN_SIZE;
		}

		this.epoch += 1;

		const summary: BackpropSummary = {
			epoch: this.epoch,
			loss: totalLoss * invN,
			accuracy: correct * invN,
			hiddenGradZ: hiddenGradAccum.map((g) => g * invN),
			outputGradZ: [outputGradAccum[0] * invN, outputGradAccum[1] * invN],
			avgWeightDeltaW1,
			avgWeightDeltaW2,
			sampleLosses,
			hardestSampleId: hardestId,
		};
		this.lastBackprop = summary;
		return summary;
	}
}

/**
 * Find the closest training examples to the current drawing using
 * @huggingface/transformers cos_sim().
 */
export function findClosestExamples(
	pixels: number[],
	samples: TrainingSample[],
	limit = 3,
): SimilarExample[] {
	const hasInk = pixels.some((p) => p > 0.05);
	if (!hasInk || samples.length === 0) return [];

	return samples
		.map((sample) => ({
			sample,
			similarity: cos_sim(pixels, sample.pixels),
		}))
		.sort((a, b) => b.similarity - a.similarity)
		.slice(0, limit);
}

export interface HiddenNeuronAnalysis {
	kind: 'untrained' | 'digit1' | 'digit0' | 'supporting';
	pattern: 'center' | 'slim' | 'ring' | 'curve' | null;
	leansToward: '0' | '1' | 'neutral';
	weightToZero: number;
	weightToOne: number;
}

/**
 * Analyze what a hidden neuron has learned from its 8x8 weight tensor
 * and outgoing weights to Output 0 & Output 1. Returns locale-neutral
 * metadata so UI components can render localized explanations.
 */
export function analyzeHiddenNeuron(
	weights64: number[],
	weightToZero: number,
	weightToOne: number,
	epoch: number,
): HiddenNeuronAnalysis {
	if (epoch === 0) {
		return {
			kind: 'untrained',
			pattern: null,
			leansToward: 'neutral',
			weightToZero,
			weightToOne,
		};
	}

	// Measure center-column affinity (typical of '1') vs outer-ring affinity (typical of '0')
	let centerSum = 0;
	let ringSum = 0;
	for (let r = 0; r < GRID_SIZE; r++) {
		for (let c = 0; c < GRID_SIZE; c++) {
			const w = weights64[r * GRID_SIZE + c] ?? 0;
			const isCenterCol = c === 3 || c === 4;
			const isInteriorHole = r >= 2 && r <= 5 && c >= 2 && c <= 5;
			const isOuterRing =
				(r === 1 || r === 6) && c >= 2 && c <= 5
					? true
					: (c === 1 || c === 6) && r >= 2 && r <= 5;
			if (isCenterCol && isInteriorHole) centerSum += w;
			if (isOuterRing) ringSum += w;
		}
	}

	const voteDiff = weightToOne - weightToZero;
	const leansToward: '0' | '1' | 'neutral' =
		Math.abs(voteDiff) < 0.25 ? 'neutral' : voteDiff > 0 ? '1' : '0';

	if (leansToward === '1') {
		return {
			kind: 'digit1',
			pattern: centerSum > ringSum ? 'center' : 'slim',
			leansToward,
			weightToZero,
			weightToOne,
		};
	}

	if (leansToward === '0') {
		return {
			kind: 'digit0',
			pattern: ringSum > centerSum ? 'ring' : 'curve',
			leansToward,
			weightToZero,
			weightToOne,
		};
	}

	return {
		kind: 'supporting',
		pattern: null,
		leansToward: 'neutral',
		weightToZero,
		weightToOne,
	};
}

/**
 * Optional real pretrained Hugging Face Vision Encoder via @huggingface/transformers pipeline.
 * Lets students compare a pretrained ONNX neural backbone against their own scratch-trained 0/1 net.
 */
type FeatureExtractorFn = (
	image: RawImage,
	options?: { pooling?: string; normalize?: boolean },
) => Promise<Tensor>;

let cachedExtractor: FeatureExtractorFn | null = null;

export interface PretrainedComparisonResult {
	predicted: DigitLabel;
	simZero: number;
	simOne: number;
	embeddingDim: number;
	modelId: string;
}

export const PRETRAINED_MODEL_ID = 'Xenova/vit-base-patch16-224';

function pixelsToRawImage224(pixels: number[]): RawImage {
	const size = 224;
	const data = new Uint8ClampedArray(size * size * 3);
	for (let y = 0; y < size; y++) {
		const gy = Math.min(GRID_SIZE - 1, Math.floor((y / size) * GRID_SIZE));
		for (let x = 0; x < size; x++) {
			const gx = Math.min(GRID_SIZE - 1, Math.floor((x / size) * GRID_SIZE));
			const ink = pixels[gy * GRID_SIZE + gx] ?? 0;
			const val = Math.round(255 * (1 - ink));
			const idx = (y * size + x) * 3;
			data[idx] = val;
			data[idx + 1] = val;
			data[idx + 2] = val;
		}
	}
	return new RawImage(data, size, size, 3);
}

export async function runPretrainedVisionComparison(
	queryPixels: number[],
	samples: TrainingSample[],
	onProgress?: (progress: { status: string; progress?: number }) => void,
): Promise<PretrainedComparisonResult> {
	env.allowLocalModels = false;

	if (!cachedExtractor) {
		const loaded = await pipeline(
			'image-feature-extraction',
			PRETRAINED_MODEL_ID,
			{
				dtype: 'q8',
				progress_callback: (info: { status?: string; progress?: number }) => {
					if (onProgress) {
						onProgress(
							info.progress !== undefined
								? { status: info.status ?? 'loading', progress: info.progress }
								: { status: info.status ?? 'loading' },
						);
					}
				},
			},
		);
		cachedExtractor = loaded as unknown as FeatureExtractorFn;
	}

	const zeroSample = samples.find((s) => s.label === 0);
	const oneSample = samples.find((s) => s.label === 1);
	if (!zeroSample || !oneSample) {
		throw new Error(
			'Add at least one 0 and one 1 sample to compare prototypes.',
		);
	}

	const [qTensor, zTensor, oTensor] = await Promise.all([
		cachedExtractor(pixelsToRawImage224(queryPixels), {
			pooling: 'mean',
			normalize: true,
		}),
		cachedExtractor(pixelsToRawImage224(zeroSample.pixels), {
			pooling: 'mean',
			normalize: true,
		}),
		cachedExtractor(pixelsToRawImage224(oneSample.pixels), {
			pooling: 'mean',
			normalize: true,
		}),
	]);

	const qVec = Array.from(qTensor.data as Float32Array);
	const zVec = Array.from(zTensor.data as Float32Array);
	const oVec = Array.from(oTensor.data as Float32Array);

	const simZero = cos_sim(qVec, zVec);
	const simOne = cos_sim(qVec, oVec);

	return {
		predicted: simOne > simZero ? 1 : 0,
		simZero,
		simOne,
		embeddingDim: qVec.length,
		modelId: PRETRAINED_MODEL_ID,
	};
}

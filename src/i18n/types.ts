export type Locale = 'en' | 'ja' | 'vi' | 'zh';

export type LocaleSource = 'manual' | 'storage' | 'url' | 'browser' | 'default';

export interface LocaleOption {
	code: Locale;
	shortLabel: string;
	nativeName: string;
}

export interface GuidedStageText {
	label: string;
	goal: string;
}

export interface PipelineStageText {
	title: string;
	detail: string;
}

export interface TranslationDictionary {
	meta: {
		pageTitle: string;
		metaDescription: string;
		brand: string;
		footerSubtitle: string;
		footerBuiltWith: string;
	};
	language: {
		switcherAriaLabel: string;
		selectLanguage: (nativeName: string) => string;
	};
	nav: {
		ariaLabel: string;
		draw: string;
		network: string;
		loss: string;
		boundary: string;
		dataset: string;
		pauseTraining: string;
		trainBurst: (epochs: number) => string;
	};
	hero: {
		title: string;
		lead: string;
		epochLabel: (epoch: number) => string;
		lossLabel: (loss: string) => string;
		accuracyLabel: (pct: number) => string;
		samplesCount: (count: number) => string;
		guidedAriaLabel: string;
		stages: readonly [
			GuidedStageText,
			GuidedStageText,
			GuidedStageText,
			GuidedStageText,
		];
	};
	drawingPad: {
		title: string;
		subtitlePrefix: string;
		toolGroupAria: string;
		pen: string;
		eraser: string;
		canvasAria: string;
		canvasHint: string;
		sampleDigit: (digit: 0 | 1) => string;
		clear: string;
		inputTensorLabel: string;
		neuronsCount: (count: number) => string;
		pixelGridAria: string;
		pixelTitle: (row: number, col: number, value: string) => string;
		pixelAria: (row: number, col: number, value: string) => string;
		pixelHelper: string;
		livePrediction: string;
		untrainedWeights: string;
		epochCount: (epoch: number) => string;
		emptyPrediction: string;
		digitLabel: (digit: 0 | 1) => string;
		predictedTag: string;
		teachTitle: string;
		countsSummary: (zeros: number, ones: number) => string;
		addDrawingAs: (digit: 0 | 1) => string;
		drawFirstNotice: string;
		addedNotice: (digit: 0 | 1) => string;
		closestTitle: string;
		loadExampleTitle: string;
		labelAndName: (label: 0 | 1, name: string) => string;
		matchPct: (pct: number) => string;
	};
	networkGraph: {
		title: string;
		subtitle: string;
		showEdgeWeights: string;
		hideEdgeWeights: string;
		legendAria: string;
		legendPositive: string;
		legendNegative: string;
		legendThickness: string;
		svgAria: string;
		colInput: string;
		colHidden: string;
		colOutput: string;
		inputHelper: string;
		inputNodeAria: (row: number, col: number, val: string) => string;
		hiddenNodeAria: (num: number, act: string) => string;
		outputNodeAria: (digit: number, pct: number) => string;
		leanNeutral: string;
		predictedClass: (digit: number) => string;
		otherClass: (digit: number) => string;
	};
	inspector: {
		asideAria: string;
		sigmoidAria: (z: string, a: string) => string;
		inputKicker: (row: number, col: number) => string;
		inputTitle: (row: number, col: number) => string;
		brightness: string;
		inputProse: (row: number, col: number) => string;
		outgoingWeightsTitle: string;
		signalFormula: string;
		toHiddenNode: (num: number) => string;
		inputHelper: string;
		hiddenLayerPrefix: string;
		hiddenTitle: (num: number) => string;
		activationCaption: string;
		weightFilterTitle: string;
		weightCellAria: (row: number, col: number, w: string) => string;
		hoverMathFallback: string;
		hoverMathDetail: (row: number, col: number, x: string, w: string) => string;
		sigmoidTitle: string;
		dotProductLabel: string;
		biasLabel: string;
		preActivationLabel: string;
		adjustHiddenBias: (num: number) => string;
		biasHelper: string;
		outgoingVote: string;
		toOutput: (digit: 0 | 1) => string;
		lastBackpropStep: string;
		errorGradLabel: string;
		notTrainedYet: string;
		avgWeightShiftLabel: string;
		strongestPixelsTitle: string;
		pixelCoordLabel: (row: number, col: number) => string;
		outputKicker: string;
		outputTitle: (digit: number) => string;
		probability: string;
		outputProseBeforeDigit: string;
		outputProseMid: string;
		outputProseAfterSoftmax: string;
		weightedVotesTitle: string;
		biasSubLabel: (digit: number) => string;
		rawLogitLabel: (
			digit: number,
			otherDigit: number,
			otherZ: string,
		) => string;
		softmaxProbLabel: (digit: number) => string;
		adjustOutputBias: (digit: number) => string;
		lastOutputGradLabel: string;
		avgOutputShiftLabel: string;
		neuronDesc: {
			untrainedTitle: string;
			untrainedSummary: string;
			digit1Title: string;
			digit1PatternCenter: string;
			digit1PatternSlim: string;
			digit1Summary: (weight: string, pattern: string) => string;
			digit0Title: string;
			digit0PatternRing: string;
			digit0PatternCurve: string;
			digit0Summary: (weight: string, pattern: string) => string;
			supportingTitle: string;
			supportingSummary: string;
		};
	};
	trainingLab: {
		title: string;
		subtitle: string;
		autoTrain: string;
		pauseTraining: string;
		stepOne: string;
		burstEpochs: (count: number) => string;
		resetWeights: string;
		pipelineAria: string;
		pipelineStages: readonly [
			PipelineStageText,
			PipelineStageText,
			PipelineStageText,
			PipelineStageText,
		];
		chartTitle: string;
		chartSummary: (epoch: number, loss: string, accPct: number) => string;
		chartAria: string;
		chartTooltipEpoch: (epoch: string) => string;
		chartTooltipLoss: string;
		chartTooltipAccuracy: string;
		chartTooltipDelta: string;
		chartModeGroupAria: string;
		chartModeBoth: string;
		chartModeLoss: string;
		chartModeAccuracy: string;
		chartAxisEpoch: string;
		chartAxisLoss: string;
		chartAxisAccuracy: string;
		chartBaselineLoss: string;
		chartBaselineAcc: string;
		chartMetricLoss: string;
		chartMetricAcc: string;
		chartMetricBestLoss: string;
		chartMetricSpan: string;
		chartEmptyHint: string;
		legendLoss: string;
		legendAccuracy: string;
		learningRateLabel: string;
		lrGentle: string;
		lrBalanced: string;
		lrLarge: string;
		hardestTitle: string;
		hardestLoss: (loss: string) => string;
		hardestDetail: (
			trueLabel: number,
			predicted: number,
			confPct: number,
		) => string;
		loadOntoPad: string;
		hfTitle: string;
		hfParams: string;
		hfDescPrefix: string;
		hfDescMid1: string;
		hfDescMid2: string;
		hfDescMid3: string;
		hfDescSuffix: string;
		compareVit: string;
		loadingOnnx: string;
		initializingOnnx: string;
		drawFirstError: string;
		needBothClassesError: string;
		hubUnreachableError: string;
		vitPrediction: (dim: number) => string;
		cosineSimilarity: string;
	};
	confusionMatrix: {
		sectionAria: string;
		title: string;
		hint: string;
		tableAria: string;
		corner: string;
		predictedCol: (digit: 0 | 1) => string;
		actualRow: (digit: 0 | 1) => string;
		tpCode: string;
		tpCaption: string;
		fnCode: string;
		fnCaption: string;
		fpCode: string;
		fpCaption: string;
		tnCode: string;
		tnCaption: string;
		noExamplesTitle: (code: string) => string;
		inspectExampleTitle: (code: string, caption: string) => string;
		precision: string;
		recall: string;
		specificity: string;
		f1Score: string;
	};
	decisionBoundary: {
		title: string;
		subtitle: string;
		modeGroupAria: string;
		featureSpace: string;
		pixelPair: string;
		canvasAria: string;
		xAxisFeature: string;
		yAxisFeature: string;
		xAxisPixel: (coord: string) => string;
		yAxisPixel: (coord: string) => string;
		legendZero: string;
		legendOne: string;
		legendBoundary: string;
		hoveredProbeTitle: string;
		currentLocationTitle: string;
		untrained: string;
		epochTag: (epoch: number) => string;
		probeGridAria: string;
		centerSpineAxis: string;
		outerRingAxis: string;
		pixelALabel: (coord: string) => string;
		pixelBLabel: (coord: string) => string;
		classification: string;
		digitWithConf: (digit: 0 | 1, pct: number) => string;
		sweepTitle: string;
		xAxisSelectLabel: string;
		yAxisSelectLabel: string;
		customPixel: (coord: string) => string;
		setXToInspected: (coord: string) => string;
		howToReadTitle: string;
		featureExplainer: string;
		pixelExplainer: string;
		pixelPresets: Record<number, string>;
	};
	datasetGallery: {
		title: (count: number) => string;
		subtitle: (zeros: number, ones: number, student: number) => string;
		filterGroupAria: string;
		filterAll: (count: number) => string;
		filterZeros: (count: number) => string;
		filterOnes: (count: number) => string;
		restoreStarter: string;
		emptyFilter: string;
		loadCardTitle: (name: string) => string;
		trueLabel: (label: 0 | 1) => string;
		correctBadge: (label: 0 | 1) => string;
		guessedBadge: (pred: string) => string;
		originStudent: string;
		originStarter: (size: number) => string;
		removeAria: (name: string) => string;
		removeTitle: string;
		studentSampleName: (label: 0 | 1, num: number) => string;
		starterNames: Record<string, string>;
	};
	datasetAnalytics: {
		regionAria: string;
		classBalanceTitle: string;
		totalSamples: (count: number) => string;
		balanceChartAria: (zeros: number, ones: number) => string;
		tooltipSamples: (count: number, pct: number) => string;
		tooltipZeroSamples: string;
		avgInkCoverage: string;
		addedByStudent: string;
		studentCounts: (zeros: number, ones: number) => string;
		statusEmpty: string;
		statusMissing: (digit: 0 | 1) => string;
		statusBalanced: (zeroPct: string, onePct: string) => string;
		statusSkewed: (digit: 0 | 1) => string;
		pixelDistTitle: string;
		distGroupAria: string;
		modeColumns: string;
		modeRows: string;
		modeIntensity: string;
		barChartAria: string;
		colLabel: (num: number) => string;
		rowLabel: (num: number) => string;
		intensityLabels: readonly [string, string, string, string];
		captionColumns: string;
		captionRows: string;
		captionIntensity: string;
	};
	dataInput: {
		toggleOpen: string;
		toggleClose: string;
		title: string;
		subtitle: string;
		nameLabel: string;
		namePlaceholder: string;
		labelField: string;
		digitOption: (digit: 0 | 1) => string;
		modeField: string;
		modeAppend: string;
		modeReplace: string;
		textareaLabel: string;
		textareaPlaceholder: string;
		presetZero: string;
		presetOne: string;
		presetJson: string;
		uploadFile: string;
		exportJson: string;
		submitAdd: string;
		submitReplace: string;
		previewTitle: string;
		previewEmpty: string;
		readySummary: (count: number, format: string) => string;
		formatJson: string;
		formatAscii: string;
		formatVector: string;
		addedSuccess: (count: number) => string;
		replacedSuccess: (count: number) => string;
		exportedSuccess: (count: number) => string;
		fileLoaded: (fileName: string) => string;
		fileReadError: string;
		errorEmpty: string;
		errorInvalidJson: (detail?: string) => string;
		errorInvalidSample: (index?: string) => string;
		errorInvalidPixels: (detail?: string) => string;
		errorInvalidVector: (count?: string) => string;
	};
}

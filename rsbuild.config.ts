import { defineConfig } from '@rsbuild/core';
import { pluginSolid } from '@rsbuild/plugin-solid';

const APP_TITLE = 'NeuronLab — Interactive 0 vs 1 Neural Network Lab';
const APP_DESCRIPTION =
	'Draw handwritten 0s and 1s, inspect neuron weights and math, import training data, and watch cross-entropy loss drop live with Transformers.js.';
const APP_IMAGE_PATH = '/og-image.jpg';
const APP_IMAGE_ALT =
	'NeuronLab schematic showing an 8x8 handwritten zero heatmap flowing into 6 hidden neurons and 2 output nodes labeled 0 and 1.';

const siteUrl = (process.env.SITE_URL ?? process.env.APP_URL ?? '').replace(
	/\/+$/,
	'',
);
const imageUrl = siteUrl ? `${siteUrl}${APP_IMAGE_PATH}` : APP_IMAGE_PATH;

const structuredData = {
	'@context': 'https://schema.org',
	'@type': 'WebApplication',
	name: 'NeuronLab',
	alternateName: 'NeuronLab — Interactive 0 vs 1 Neural Network Lab',
	description: APP_DESCRIPTION,
	applicationCategory: 'EducationalApplication',
	operatingSystem: 'All',
	browserRequirements: 'Requires JavaScript and HTML5 Canvas support',
	inLanguage: ['en', 'ja', 'vi', 'zh'],
	isAccessibleForFree: true,
	image: imageUrl,
	...(siteUrl ? { url: `${siteUrl}/` } : {}),
	featureList: [
		'Interactive 8x8 handwritten digit drawing pad for 0 and 1',
		'Live 64-6-2 multilayer perceptron powered by @huggingface/transformers tensors',
		'Per-neuron 8x8 weight filter, dot product, bias slider, and sigmoid curve inspector',
		'Real-time backpropagation with cross-entropy loss and accuracy charts',
		'Interactive 2D decision boundary heatmap and confusion matrix',
		'Training data input, JSON/ASCII/vector import, file upload, and JSON export',
		'Optional comparison with pretrained ViT ONNX embeddings',
		'4-language localization (English, Japanese, Vietnamese, Chinese) and offline PWA support',
	],
	offers: {
		'@type': 'Offer',
		price: '0',
		priceCurrency: 'USD',
	},
};

const htmlLangPlugin = {
	name: 'neuronlab:html-lang',
	setup(api: { modifyHTML: (fn: (html: string) => string) => void }) {
		api.modifyHTML((html) => html.replace('<html>', '<html lang="en">'));
	},
};

// Docs: https://rsbuild.rs/config/
export default defineConfig({
	plugins: [pluginSolid(), htmlLangPlugin],
	html: {
		title: APP_TITLE,
		favicon: './public/favicon.png',
		meta: {
			viewport: 'width=device-width, initial-scale=1, viewport-fit=cover',
			description: APP_DESCRIPTION,
			keywords:
				'neural network, interactive machine learning, backpropagation, cross-entropy loss, handwritten digits, Transformers.js, SolidJS, ML education, decision boundary',
			author: 'NeuronLab',
			'application-name': 'NeuronLab',
			robots: 'index, follow, max-image-preview:large',
			'theme-color': '#f8fafc',
			'apple-mobile-web-app-capable': 'yes',
			'apple-mobile-web-app-status-bar-style': 'default',
			'apple-mobile-web-app-title': 'NeuronLab',
			'twitter:card': 'summary_large_image',
			'twitter:title': APP_TITLE,
			'twitter:description': APP_DESCRIPTION,
			'twitter:image': imageUrl,
			'twitter:image:alt': APP_IMAGE_ALT,
		},
		tags: [
			// OpenGraph requires `property`, not `name`, so emit via html.tags
			{ tag: 'meta', attrs: { property: 'og:type', content: 'website' } },
			{
				tag: 'meta',
				attrs: { property: 'og:site_name', content: 'NeuronLab' },
			},
			{ tag: 'meta', attrs: { property: 'og:title', content: APP_TITLE } },
			{
				tag: 'meta',
				attrs: { property: 'og:description', content: APP_DESCRIPTION },
			},
			{ tag: 'meta', attrs: { property: 'og:locale', content: 'en_US' } },
			{
				tag: 'meta',
				attrs: { property: 'og:locale:alternate', content: 'ja_JP' },
			},
			{
				tag: 'meta',
				attrs: { property: 'og:locale:alternate', content: 'vi_VN' },
			},
			{
				tag: 'meta',
				attrs: { property: 'og:locale:alternate', content: 'zh_CN' },
			},
			{ tag: 'meta', attrs: { property: 'og:image', content: imageUrl } },
			{
				tag: 'meta',
				attrs: { property: 'og:image:type', content: 'image/jpeg' },
			},
			{
				tag: 'meta',
				attrs: { property: 'og:image:width', content: '1376' },
			},
			{
				tag: 'meta',
				attrs: { property: 'og:image:height', content: '768' },
			},
			{
				tag: 'meta',
				attrs: { property: 'og:image:alt', content: APP_IMAGE_ALT },
			},
			...(siteUrl
				? [
						{
							tag: 'meta',
							attrs: { property: 'og:url', content: `${siteUrl}/` },
						},
						{
							tag: 'link',
							attrs: { rel: 'canonical', href: `${siteUrl}/` },
						},
						{
							tag: 'link',
							attrs: {
								rel: 'alternate',
								hreflang: 'x-default',
								href: `${siteUrl}/`,
							},
						},
						...(['en', 'ja', 'vi', 'zh'] as const).map((code) => ({
							tag: 'link',
							attrs: {
								rel: 'alternate',
								hreflang: code,
								href: `${siteUrl}/?lang=${code}`,
							},
						})),
					]
				: []),
			{
				tag: 'link',
				attrs: {
					rel: 'alternate',
					type: 'text/plain',
					href: '/llms.txt',
					title: 'NeuronLab LLM-friendly documentation',
				},
			},
			{
				tag: 'link',
				attrs: { rel: 'preconnect', href: 'https://fonts.googleapis.com' },
			},
			{
				tag: 'link',
				attrs: {
					rel: 'preconnect',
					href: 'https://fonts.gstatic.com',
					crossorigin: 'anonymous',
				},
			},
			{
				tag: 'link',
				attrs: {
					rel: 'stylesheet',
					href: 'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700&display=swap',
				},
			},
			{
				tag: 'link',
				attrs: { rel: 'manifest', href: '/manifest.webmanifest' },
			},
			{
				tag: 'link',
				attrs: { rel: 'apple-touch-icon', href: '/icons/apple-touch-icon.png' },
			},
			{
				tag: 'script',
				attrs: { type: 'application/ld+json' },
				children: JSON.stringify(structuredData),
			},
		],
	},
});

import { defineConfig } from '@rsbuild/core';
import { pluginSolid } from '@rsbuild/plugin-solid';

// Docs: https://rsbuild.rs/config/
export default defineConfig({
	plugins: [pluginSolid()],
	html: {
		title: 'NeuronLab — Interactive 0 vs 1 Neural Network Lab',
		meta: {
			viewport: 'width=device-width, initial-scale=1, viewport-fit=cover',
			description:
				'Interactive neural network education lab powered by Transformers.js. Draw handwritten 0s and 1s, add training data, inspect every neuron, and watch loss and weights evolve.',
			'og:title': 'NeuronLab — Interactive 0 vs 1 Neural Network Lab',
			'og:description':
				'Draw handwritten 0s and 1s, click any neuron to see its weights and math, add your own training data, and watch cross-entropy loss drop in real time.',
			'theme-color': '#f8fafc',
			'apple-mobile-web-app-capable': 'yes',
			'apple-mobile-web-app-status-bar-style': 'default',
			'apple-mobile-web-app-title': 'NeuronLab',
		},
		tags: [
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
		],
	},
});

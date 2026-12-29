import { describe, expect, test } from 'bun:test';
import {
	normalizeLocale,
	parseLocaleFromUrl,
	resolveBrowserLocale,
	resolveLocale,
} from '../src/i18n/resolveLocale';

describe('i18n locale normalization', () => {
	test('normalizes supported language tags, regional subtags, and aliases', () => {
		expect(normalizeLocale('en')).toBe('en');
		expect(normalizeLocale('en-US')).toBe('en');
		expect(normalizeLocale('ja')).toBe('ja');
		expect(normalizeLocale('ja-JP')).toBe('ja');
		expect(normalizeLocale('JP')).toBe('ja');
		expect(normalizeLocale('vi')).toBe('vi');
		expect(normalizeLocale('vi_VN')).toBe('vi');
		expect(normalizeLocale('zh')).toBe('zh');
		expect(normalizeLocale('zh-Hans-CN')).toBe('zh');
		expect(normalizeLocale('zh-TW')).toBe('zh');
		expect(normalizeLocale('  ja-JP  ')).toBe('ja');
	});

	test('returns null for unsupported or empty values', () => {
		expect(normalizeLocale('')).toBeNull();
		expect(normalizeLocale('   ')).toBeNull();
		expect(normalizeLocale(null)).toBeNull();
		expect(normalizeLocale(undefined)).toBeNull();
		expect(normalizeLocale('fr-FR')).toBeNull();
		expect(normalizeLocale('ko')).toBeNull();
	});
});

describe('URL and browser parsing', () => {
	test('parses ?lang=, ?l=, and leading path segment with proper precedence', () => {
		expect(parseLocaleFromUrl('?lang=ja', '/')).toBe('ja');
		expect(parseLocaleFromUrl('?l=vi', '/')).toBe('vi');
		expect(parseLocaleFromUrl('?lang=zh&l=vi', '/en')).toBe('zh');
		expect(parseLocaleFromUrl('?lang=fr&l=ja', '/')).toBe('ja');
		expect(parseLocaleFromUrl('', '/ja')).toBe('ja');
		expect(parseLocaleFromUrl('', '/zh/lab')).toBe('zh');
		expect(parseLocaleFromUrl('', '/unknown')).toBeNull();
	});

	test('resolves first supported browser language from navigator.languages or navigator.language', () => {
		expect(resolveBrowserLocale(['fr-FR', 'ja-JP', 'en-US'], 'fr-FR')).toBe(
			'ja',
		);
		expect(resolveBrowserLocale([], 'vi-VN')).toBe('vi');
		expect(resolveBrowserLocale(null, 'zh-CN')).toBe('zh');
		expect(resolveBrowserLocale(['de-DE'], 'de-DE')).toBeNull();
	});
});

describe('5-level i18n priority order', () => {
	test('Priority 1: manual selection overrides everything', () => {
		const res = resolveLocale({
			manualSelection: 'ja',
			savedPreference: 'vi',
			urlSearch: '?lang=zh',
			urlPathname: '/en',
			browserLanguage: 'en-US',
		});
		expect(res).toEqual({ locale: 'ja', source: 'manual' });
	});

	test('Priority 2: saved localStorage preference overrides URL and browser', () => {
		const res = resolveLocale({
			savedPreference: 'ja',
			urlSearch: '?lang=vi',
			urlPathname: '/zh',
			browserLanguage: 'en-US',
		});
		expect(res).toEqual({ locale: 'ja', source: 'storage' });
	});

	test('Priority 3: URL ?lang= or ?l= or path overrides browser language', () => {
		expect(
			resolveLocale({
				savedPreference: 'unsupported',
				urlSearch: '?lang=vi',
				browserLanguage: 'ja-JP',
			}),
		).toEqual({ locale: 'vi', source: 'url' });

		expect(
			resolveLocale({
				urlSearch: '?l=zh',
				browserLanguage: 'ja-JP',
			}),
		).toEqual({ locale: 'zh', source: 'url' });

		expect(
			resolveLocale({
				urlPathname: '/ja/demo',
				browserLanguage: 'vi-VN',
			}),
		).toEqual({ locale: 'ja', source: 'url' });
	});

	test('Priority 4: browser language used when storage and URL are absent or invalid', () => {
		const res = resolveLocale({
			savedPreference: null,
			urlSearch: '?lang=de',
			browserLanguages: ['es-ES', 'ja-JP'],
			browserLanguage: 'es-ES',
		});
		expect(res).toEqual({ locale: 'ja', source: 'browser' });
	});

	test('Priority 5: defaults to en when all sources are missing or unsupported', () => {
		const res = resolveLocale({
			savedPreference: null,
			urlSearch: '?lang=ko',
			urlPathname: '/fr',
			browserLanguages: ['de-DE', 'fr-FR'],
			browserLanguage: 'de-DE',
		});
		expect(res).toEqual({ locale: 'en', source: 'default' });
	});
});

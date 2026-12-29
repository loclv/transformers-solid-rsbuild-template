import type { Locale, LocaleOption, LocaleSource } from './types';

export const DEFAULT_LOCALE: Locale = 'en';
export const LOCAL_STORAGE_LANG_KEY = 'lang';

export const SUPPORTED_LOCALES: readonly Locale[] = ['en', 'ja', 'vi', 'zh'];

export const LOCALE_OPTIONS: readonly LocaleOption[] = [
	{ code: 'en', shortLabel: 'EN', nativeName: 'English' },
	{ code: 'ja', shortLabel: '日本語', nativeName: '日本語' },
	{ code: 'vi', shortLabel: 'VI', nativeName: 'Tiếng Việt' },
	{ code: 'zh', shortLabel: '中文', nativeName: '中文' },
];

/**
 * Map a raw language tag or alias (e.g. "ja-JP", "zh-Hans-CN", "vi_VN", "en-US")
 * to one of our 4 supported locales, or null if unsupported.
 */
export function normalizeLocale(raw: string | null | undefined): Locale | null {
	if (!raw) return null;
	const cleaned = raw.trim().toLowerCase();
	if (!cleaned) return null;

	const primary = cleaned.split(/[-_]/)[0];
	switch (primary) {
		case 'en':
			return 'en';
		case 'ja':
		case 'jp':
			return 'ja';
		case 'vi':
		case 'vn':
			return 'vi';
		case 'zh':
		case 'cn':
			return 'zh';
		default:
			return null;
	}
}

/**
 * Extract a language preference from a URL query string (?lang=ja or ?l=ja)
 * or leading path segment (/ja, /ja/..., /vi, /zh, /en).
 * Query parameters take precedence over path prefixes when both exist.
 */
export function parseLocaleFromUrl(
	search: string,
	pathname = '/',
): Locale | null {
	const params = new URLSearchParams(search);
	const fromQuery =
		normalizeLocale(params.get('lang')) ?? normalizeLocale(params.get('l'));
	if (fromQuery) return fromQuery;

	const firstSegment = pathname.split('/').filter(Boolean)[0];
	return normalizeLocale(firstSegment);
}

/**
 * Resolve a supported locale from browser language preferences
 * (checks `navigator.languages` in order, then falls back to `navigator.language`).
 */
export function resolveBrowserLocale(
	browserLanguages?: readonly string[] | null,
	browserLanguage?: string | null,
): Locale | null {
	if (browserLanguages && browserLanguages.length > 0) {
		for (const candidate of browserLanguages) {
			const normalized = normalizeLocale(candidate);
			if (normalized) return normalized;
		}
	}
	return normalizeLocale(browserLanguage);
}

export interface LocaleResolutionInput {
	/** Priority 1: Explicit user action in the current session. */
	manualSelection?: string | null;
	/** Priority 2: Persisted `localStorage.getItem('lang')`. */
	savedPreference?: string | null;
	/** Priority 3: URL query (?lang= / ?l=) and pathname (/ja). */
	urlSearch?: string;
	urlPathname?: string;
	/** Priority 4: Browser `navigator.languages` and `navigator.language`. */
	browserLanguages?: readonly string[] | null;
	browserLanguage?: string | null;
}

export interface LocaleResolutionResult {
	locale: Locale;
	source: LocaleSource;
}

/**
 * Determine the active application language using strict priority order:
 * 1. (Highest) User's manually selected language -> saved to localStorage
 * 2. Saved user preference (`localStorage` `lang = "ja"`)
 * 3. URL language parameter/path (`?lang=ja`, `?l=ja`, or `/ja`)
 * 4. Browser language (`navigator.languages` / `navigator.language = "ja-JP"`)
 * 5. Default application language (`en`)
 */
export function resolveLocale(
	input: LocaleResolutionInput,
): LocaleResolutionResult {
	// 1. Manual selection
	const manual = normalizeLocale(input.manualSelection);
	if (manual) return { locale: manual, source: 'manual' };

	// 2. Saved preference in localStorage
	const saved = normalizeLocale(input.savedPreference);
	if (saved) return { locale: saved, source: 'storage' };

	// 3. URL parameter (?lang= or ?l=) or path prefix (/ja)
	const fromUrl = parseLocaleFromUrl(
		input.urlSearch ?? '',
		input.urlPathname ?? '/',
	);
	if (fromUrl) return { locale: fromUrl, source: 'url' };

	// 4. Browser language
	const fromBrowser = resolveBrowserLocale(
		input.browserLanguages,
		input.browserLanguage,
	);
	if (fromBrowser) return { locale: fromBrowser, source: 'browser' };

	// 5. Default fallback
	return { locale: DEFAULT_LOCALE, source: 'default' };
}

/** Safely read `localStorage.getItem('lang')` (handles private mode / SecurityError). */
export function readSavedLocale(): string | null {
	try {
		return window.localStorage.getItem(LOCAL_STORAGE_LANG_KEY);
	} catch {
		return null;
	}
}

/** Safely persist selected locale to `localStorage` under key `lang`. */
export function saveLocalePreference(locale: Locale): boolean {
	try {
		window.localStorage.setItem(LOCAL_STORAGE_LANG_KEY, locale);
		return true;
	} catch {
		return false;
	}
}

/** Resolve initial locale from the live browser environment. */
export function resolveInitialBrowserLocale(): LocaleResolutionResult {
	if (typeof window === 'undefined') {
		return { locale: DEFAULT_LOCALE, source: 'default' };
	}
	return resolveLocale({
		savedPreference: readSavedLocale(),
		urlSearch: window.location.search,
		urlPathname: window.location.pathname,
		browserLanguages:
			typeof navigator !== 'undefined' ? navigator.languages : null,
		browserLanguage:
			typeof navigator !== 'undefined' ? navigator.language : null,
	});
}

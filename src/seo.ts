import { SUPPORTED_LOCALES } from './i18n/resolveLocale';
import type { Locale } from './i18n/types';

const OG_LOCALES: Record<Locale, string> = {
	en: 'en_US',
	ja: 'ja_JP',
	vi: 'vi_VN',
	zh: 'zh_CN',
};

function upsertMeta(
	attr: 'name' | 'property',
	key: string,
	content: string,
): void {
	let el = document.head.querySelector(`meta[${attr}="${key}"]`);
	if (!el) {
		el = document.createElement('meta');
		el.setAttribute(attr, key);
		document.head.appendChild(el);
	}
	el.setAttribute('content', content);
}

function upsertLink(
	rel: string,
	href: string,
	extra?: Record<string, string>,
): void {
	const hreflang = extra?.['hreflang'];
	const selector = hreflang
		? `link[rel="${rel}"][hreflang="${hreflang}"]`
		: `link[rel="${rel}"]:not([hreflang])`;
	let el = document.head.querySelector(selector);
	if (!el) {
		el = document.createElement('link');
		el.setAttribute('rel', rel);
		if (extra) {
			for (const [k, v] of Object.entries(extra)) {
				el.setAttribute(k, v);
			}
		}
		document.head.appendChild(el);
	}
	el.setAttribute('href', href);
}

/**
 * Synchronize <html lang>, <title>, meta descriptions, OpenGraph/Twitter tags,
 * canonical URL, and hreflang alternates whenever the active locale changes.
 */
export function syncDocumentSeo(
	locale: Locale,
	pageTitle: string,
	metaDescription: string,
): void {
	if (typeof document === 'undefined' || typeof window === 'undefined') return;

	document.documentElement.lang = locale;
	document.title = pageTitle;

	const baseUrl = `${window.location.origin}${window.location.pathname}`;
	const canonicalUrl = locale === 'en' ? baseUrl : `${baseUrl}?lang=${locale}`;

	upsertMeta('name', 'description', metaDescription);
	upsertMeta('property', 'og:title', pageTitle);
	upsertMeta('property', 'og:description', metaDescription);
	upsertMeta('property', 'og:locale', OG_LOCALES[locale]);
	upsertMeta('property', 'og:url', canonicalUrl);
	upsertMeta('name', 'twitter:title', pageTitle);
	upsertMeta('name', 'twitter:description', metaDescription);

	upsertLink('canonical', canonicalUrl);
	upsertLink('alternate', baseUrl, { hreflang: 'x-default' });
	for (const code of SUPPORTED_LOCALES) {
		upsertLink('alternate', `${baseUrl}?lang=${code}`, { hreflang: code });
	}
}

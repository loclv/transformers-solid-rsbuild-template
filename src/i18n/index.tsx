import {
	createContext,
	createEffect,
	createMemo,
	createSignal,
	onCleanup,
	useContext,
	type Accessor,
	type ParentProps,
} from 'solid-js';
import type { TrainingSample } from '../ml/dataset';
import { syncDocumentSeo } from '../seo';
import { en } from './locales/en';
import { ja } from './locales/ja';
import { vi } from './locales/vi';
import { zh } from './locales/zh';
import {
	LOCAL_STORAGE_LANG_KEY,
	normalizeLocale,
	resolveInitialBrowserLocale,
	saveLocalePreference,
} from './resolveLocale';
import type { Locale, LocaleSource, TranslationDictionary } from './types';

export {
	DEFAULT_LOCALE,
	LOCAL_STORAGE_LANG_KEY,
	LOCALE_OPTIONS,
	SUPPORTED_LOCALES,
	normalizeLocale,
	parseLocaleFromUrl,
	resolveBrowserLocale,
	resolveLocale,
} from './resolveLocale';
export type {
	Locale,
	LocaleOption,
	LocaleSource,
	TranslationDictionary,
} from './types';

const DICTIONARIES: Record<Locale, TranslationDictionary> = {
	en,
	ja,
	vi,
	zh,
};

export interface I18nContextValue {
	locale: Accessor<Locale>;
	source: Accessor<LocaleSource>;
	t: Accessor<TranslationDictionary>;
	setLocale: (next: Locale) => void;
	localizeSampleName: (sample: TrainingSample) => string;
}

const I18nContext = createContext<I18nContextValue>();

const STUDENT_NAME_PATTERN = /^Your ([01]) #(\d+)$/;

export function I18nProvider(props: ParentProps) {
	const initial = resolveInitialBrowserLocale();
	const [locale, setLocaleSignal] = createSignal<Locale>(initial.locale);
	const [source, setSource] = createSignal<LocaleSource>(initial.source);

	const t = createMemo(() => DICTIONARIES[locale()]);

	function setLocale(next: Locale): void {
		saveLocalePreference(next);
		setLocaleSignal(next);
		setSource('manual');
	}

	function localizeSampleName(sample: TrainingSample): string {
		const dict = t();
		if (sample.source === 'starter') {
			return dict.datasetGallery.starterNames[sample.id] ?? sample.name;
		}
		const match = STUDENT_NAME_PATTERN.exec(sample.name);
		if (match) {
			const label = match[1] === '1' ? 1 : 0;
			const num = Number(match[2]);
			return dict.datasetGallery.studentSampleName(label, num);
		}
		return sample.name;
	}

	// Keep <html lang>, <title>, descriptions, OG/Twitter, canonical, and hreflang synced
	createEffect(
		() => ({
			lang: locale(),
			pageTitle: t().meta.pageTitle,
			description: t().meta.metaDescription,
		}),
		({ lang, pageTitle, description }) => {
			syncDocumentSeo(lang, pageTitle, description);
		},
	);

	// Sync manual language changes across browser tabs via localStorage 'storage' event
	if (typeof window !== 'undefined') {
		const onStorage = (event: StorageEvent) => {
			if (event.key !== LOCAL_STORAGE_LANG_KEY) return;
			const updated = normalizeLocale(event.newValue);
			if (updated) {
				setLocaleSignal(updated);
				setSource('storage');
			} else if (event.newValue === null) {
				const resolved = resolveInitialBrowserLocale();
				setLocaleSignal(resolved.locale);
				setSource(resolved.source);
			}
		};
		window.addEventListener('storage', onStorage);
		onCleanup(() => window.removeEventListener('storage', onStorage));
	}

	return (
		<I18nContext
			value={{
				locale,
				source,
				t,
				setLocale,
				localizeSampleName,
			}}
		>
			{props.children}
		</I18nContext>
	);
}

export function useI18n(): I18nContextValue {
	return useContext(I18nContext);
}

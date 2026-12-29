import { For } from 'solid-js';
import { LOCALE_OPTIONS, useI18n } from '../i18n';
import { GlobeIcon } from './Icons';

export function LanguageSwitcher() {
	const { locale, setLocale, t } = useI18n();

	return (
		<div
			class="lang-switcher"
			role="group"
			aria-label={t().language.switcherAriaLabel}
		>
			<span class="lang-globe" aria-hidden="true">
				<GlobeIcon size={14} />
			</span>
			<For each={LOCALE_OPTIONS}>
				{(opt) => {
					const active = () => locale() === opt.code;
					return (
						<button
							type="button"
							lang={opt.code}
							class={['lang-btn', { active: active() }]}
							aria-pressed={active() ? 'true' : 'false'}
							aria-label={t().language.selectLanguage(opt.nativeName)}
							title={opt.nativeName}
							onClick={() => setLocale(opt.code)}
						>
							{opt.shortLabel}
						</button>
					);
				}}
			</For>
		</div>
	);
}

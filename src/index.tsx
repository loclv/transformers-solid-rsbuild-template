import { render } from '@solidjs/web';
import App from './App';
import { I18nProvider } from './i18n';
import { registerPwa } from './pwa';

registerPwa();

const root = document.getElementById('root');
if (root) {
	render(
		() => (
			<I18nProvider>
				<App />
			</I18nProvider>
		),
		root,
	);
}

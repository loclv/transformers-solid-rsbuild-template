import type { JSX } from '@solidjs/web';

interface IconProps {
	size?: number;
	class?: JSX.ClassValue;
}

function SvgIcon(props: IconProps & { children: JSX.Element }) {
	const size = () => props.size ?? 15;
	return (
		<svg
			width={size()}
			height={size()}
			viewBox="0 0 24 24"
			fill="none"
			stroke="currentColor"
			stroke-width="2"
			stroke-linecap="round"
			stroke-linejoin="round"
			aria-hidden="true"
			class={['btn-icon', props.class]}
		>
			{props.children}
		</svg>
	);
}

export function PlayIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<polygon points="6 4 20 12 6 20 6 4" />
		</SvgIcon>
	);
}

export function PauseIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<rect x="6" y="4" width="4" height="16" rx="1" />
			<rect x="14" y="4" width="4" height="16" rx="1" />
		</SvgIcon>
	);
}

export function StepForwardIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<polygon points="5 4 15 12 5 20 5 4" />
			<line x1="19" y1="5" x2="19" y2="19" />
		</SvgIcon>
	);
}

export function FastForwardIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<polygon points="13 19 22 12 13 5 13 19" />
			<polygon points="2 19 11 12 2 5 2 19" />
		</SvgIcon>
	);
}

export function RotateCcwIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
			<path d="M3 3v5h5" />
		</SvgIcon>
	);
}

export function PenIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M12 20h9" />
			<path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4Z" />
		</SvgIcon>
	);
}

export function EraserIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21" />
			<path d="M22 21H7" />
			<path d="m5 11 9 9" />
		</SvgIcon>
	);
}

export function TrashIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M3 6h18" />
			<path d="M8 6V4h8v2" />
			<path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
		</SvgIcon>
	);
}

export function PlusCircleIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<circle cx="12" cy="12" r="9" />
			<path d="M12 8v8" />
			<path d="M8 12h8" />
		</SvgIcon>
	);
}

export function SparklesIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3Z" />
			<path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15Z" />
		</SvgIcon>
	);
}

export function EyeIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" />
			<circle cx="12" cy="12" r="3" />
		</SvgIcon>
	);
}

export function EyeOffIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M9.88 9.88a3 3 0 1 0 4.24 4.24" />
			<path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c6.5 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68" />
			<path d="M6.61 6.61A13.52 13.52 0 0 0 2 12s3.5 7 10 7a9.74 9.74 0 0 0 5.39-1.61" />
			<line x1="2" y1="2" x2="22" y2="22" />
		</SvgIcon>
	);
}

export function CpuIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<rect x="6" y="6" width="12" height="12" rx="2" />
			<rect x="9" y="9" width="6" height="6" />
			<path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" />
		</SvgIcon>
	);
}

export function LoaderIcon(props: IconProps) {
	return (
		<SvgIcon {...props} class={['btn-icon-spin', props.class]}>
			<path d="M21 12a9 9 0 1 1-6.22-8.56" />
		</SvgIcon>
	);
}

export function GlobeIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<circle cx="12" cy="12" r="9" />
			<path d="M3 12h18" />
			<path d="M12 3a14 14 0 0 1 0 18" />
			<path d="M12 3a14 14 0 0 0 0 18" />
		</SvgIcon>
	);
}

export function GridIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<rect x="3" y="3" width="7" height="7" rx="1" />
			<rect x="14" y="3" width="7" height="7" rx="1" />
			<rect x="3" y="14" width="7" height="7" rx="1" />
			<rect x="14" y="14" width="7" height="7" rx="1" />
		</SvgIcon>
	);
}

export function CrosshairIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<circle cx="12" cy="12" r="8" />
			<line x1="22" y1="12" x2="18" y2="12" />
			<line x1="6" y1="12" x2="2" y2="12" />
			<line x1="12" y1="6" x2="12" y2="2" />
			<line x1="12" y1="22" x2="12" y2="18" />
		</SvgIcon>
	);
}

export function BarChartColsIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<line x1="6" y1="20" x2="6" y2="10" />
			<line x1="12" y1="20" x2="12" y2="4" />
			<line x1="18" y1="20" x2="18" y2="14" />
		</SvgIcon>
	);
}

export function BarChartRowsIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<line x1="4" y1="6" x2="14" y2="6" />
			<line x1="4" y1="12" x2="20" y2="12" />
			<line x1="4" y1="18" x2="10" y2="18" />
		</SvgIcon>
	);
}

export function SlidersIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<line x1="4" y1="21" x2="4" y2="14" />
			<line x1="4" y1="10" x2="4" y2="3" />
			<line x1="12" y1="21" x2="12" y2="12" />
			<line x1="12" y1="8" x2="12" y2="3" />
			<line x1="20" y1="21" x2="20" y2="16" />
			<line x1="20" y1="12" x2="20" y2="3" />
			<line x1="2" y1="14" x2="6" y2="14" />
			<line x1="10" y1="8" x2="14" y2="8" />
			<line x1="18" y1="16" x2="22" y2="16" />
		</SvgIcon>
	);
}

export function ArrowRightIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<line x1="5" y1="12" x2="19" y2="12" />
			<polyline points="12 5 19 12 12 19" />
		</SvgIcon>
	);
}

export function XIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<line x1="18" y1="6" x2="6" y2="18" />
			<line x1="6" y1="6" x2="18" y2="18" />
		</SvgIcon>
	);
}

export function LayersIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<polygon points="12 2 2 7 12 12 22 7 12 2" />
			<polyline points="2 12 12 17 22 12" />
			<polyline points="2 17 12 22 22 17" />
		</SvgIcon>
	);
}

export function UploadIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
			<polyline points="17 8 12 3 7 8" />
			<line x1="12" y1="3" x2="12" y2="15" />
		</SvgIcon>
	);
}

export function DownloadIcon(props: IconProps) {
	return (
		<SvgIcon {...props}>
			<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
			<polyline points="7 10 12 15 17 10" />
			<line x1="12" y1="15" x2="12" y2="3" />
		</SvgIcon>
	);
}

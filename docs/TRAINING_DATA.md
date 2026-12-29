# Training Data Input & Schema Guide

NeuronLab supports adding custom `0` and `1` examples in two ways: drawing directly on the **Drawing Pad** or entering/importing structured data inside the **Training Data** section via **Input / Import Data** (`src/components/TrainingDataInput.tsx`).

All training samples are stored client-side in `localStorage` under the key `neuronlab_01_dataset_v1`. No server upload occurs.

## 1. Sample Schema (`TrainingSample`)

Defined in `src/ml/dataset.ts`:

```ts
interface TrainingSample {
	id: string;
	label: 0 | 1;
	pixels: number[]; // length 64 (row-major 8x8), values clamped to [0, 1]
	name: string;
	source: 'starter' | 'student';
}
```

- `0.0` represents blank white background; `1.0` represents solid dark ink.
- Row-major order means index `row * 8 + col` (`0` = top-left, `7` = top-right, `63` = bottom-right).

## 2. Accepted Input Formats

`parseTrainingInput(raw, fallbackLabel, fallbackName?)` auto-detects three formats:

### A. JSON (single object or array)

Accepts either a flat `64`-element `pixels` array or a nested `8×8` matrix. If `label` is omitted, the selected target digit (`0` or `1`) is used.

```json
[
	{
		"label": 0,
		"name": "Boxy 0",
		"pixels": [
			[0, 1, 1, 1, 1, 1, 1, 0],
			[0, 1, 0, 0, 0, 0, 1, 0],
			[0, 1, 0, 0, 0, 0, 1, 0],
			[0, 1, 0, 0, 0, 0, 1, 0],
			[0, 1, 0, 0, 0, 0, 1, 0],
			[0, 1, 0, 0, 0, 0, 1, 0],
			[0, 1, 0, 0, 0, 0, 1, 0],
			[0, 1, 1, 1, 1, 1, 1, 0]
		]
	}
]
```

### B. 8×8 ASCII / Binary Grid

Exactly 8 non-empty lines with 8 symbols per line (spaces, commas, and `|` separators are stripped automatically):

| Character  | Mapped Intensity |
| ---------- | ---------------- |
| `.` or `0` | `0.00`           |
| `:`        | `0.35`           |
| `+`        | `0.68`           |
| `#` or `1` | `1.00`           |

```text
..+##+..
.+#++#+.
.#+..+#.
.#+..+#.
.#+..+#.
.#+..+#.
.+#++#+.
..+##+..
```

### C. 64-Number Vector

64 comma-, semicolon-, or whitespace-separated finite numbers:

- If all values are `<= 1`, they are clamped into `[0, 1]`.
- If the maximum value is `> 1` and `<= 255`, all values are divided by `255` before clamping into `[0, 1]` (convenient for 8-bit grayscale data).

## 3. Import, File Upload & Export Workflow

- **Live Preview**: As you type or paste, the first valid parsed sample renders immediately in the 8×8 preview thumbnail alongside the detected count and format.
- **Append vs. Replace**: Choose **Append to dataset** (keeps existing examples and deduplicates conflicting IDs) or **Replace dataset** (replaces all current samples with the validated import).
- **File Upload**: Load `.json`, `.txt`, or `.csv` files locally using `FileReader` (never uploaded to a server).
- **Export JSON**: Download the current dataset as `neuronlab-training-data.json` with pixel floats rounded to 3 decimal places for clean round-trip editing.
- **Restore Starter Data**: Click **Restore Starter Data** at any time to revert to the 12 built-in samples (6 zeros and 6 ones).

## 4. Starter Dataset

`createStarterDataset()` provides 12 balanced `8×8` samples:

- **Digit `0` (6 samples)**: `Classic Oval 0`, `Wide Round 0`, `Narrow 0`, `Tilted 0`, `Compact 0`, `Off-Center 0`
- **Digit `1` (6 samples)**: `Straight 1`, `Serif 1`, `Slanted 1`, `Left-Aligned 1`, `Right-Aligned 1`, `Hooked 1`

Starter sample names are localized by stable `id` across `en`, `ja`, `vi`, and `zh`.

## 5. Validation & Testing

Run the dataset parser/exporter unit tests with Bun:

```bash
bun test scripts/dataset.test.ts
```

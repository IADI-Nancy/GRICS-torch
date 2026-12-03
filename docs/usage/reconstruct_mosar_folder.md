# MOSAR batch reconstruction

`pipelines/reconstruct_mosar_folder.py` scans a MOSAR folder recursively for Siemens `.dat` files and invokes the existing MPRAGE or joint MP2RAGE pipeline in separate processes. By default it runs three cases in order: non-rigid correction using measured navigator eigenmodes, rigid linear correction using the linear-time surrogate, and rigid Fourier correction using the linear-time surrogate. The non-rigid and rigid configurations currently use `lambda_r = 0.5`. Each method exports one DICOM series for MPRAGE or three series for MP2RAGE (INV1, INV2, combined).

Install the optional workbook dependency with `python -m pip install openpyxl==3.1.5`, or install the project with its `batch` extra. From the repository root:

```bash
python pipelines/reconstruct_mosar_folder.py /home/pyuser/wkdir/data/GRICS-torch/MOSAR --output-root runs/mosar_espirit_crop090_lambda05_comparison --device gpu --coil-sensitivity-config espirit
```

The script scans once and exits. Rerun the same command after copying more acquisitions. `--dry-run` lists pending acquisitions using only raw headers; it does not convert data, reconstruct, or update the workbook. `--modes rigid_linear rigid_fourier` restricts the methods for that launch. `--workbook PATH.xlsx` selects a workbook explicitly; otherwise every launch uses `OUTPUT_ROOT/progress.xlsx`. The default output root is `runs/mosar_espirit_crop090_lambda05_comparison`, and the default coil-sensitivity selection is ESPIRiT. Use a new output root for this comparison so earlier non-rigid results at a different regularization strength cannot be mistaken for completed new results.

## Without navigator-derived motion signals

The folder runner selects navigator use per case, rather than through a global switch. Its default cases are `non_rigid`, `rigid_linear_without_navigators`, and `rigid_fourier_without_navigators`, each with a separate output directory and Excel completion column. The measured-navigator alternatives `no_moco`, `rigid_linear`, and `rigid_fourier` remain selectable through `--modes`. Single-acquisition Siemens pipelines still accept `--without-navigators`; the folder runner uses the explicit case names below.

The two rigid cases without navigators use `navigator_signal_source="linear_time"` and `motion_binning_mode="uniform_time"`: one increasing scanner-time channel replaces registered navigator eigenmodes, and retained imaging readouts are sorted chronologically into `N_motion_states` contiguous groups whose counts differ by at most one. For MP2RAGE, both contrasts use a shared scanner-time reference and are binned together, rather than restarting the ramp for each contrast. Navigator registration and SVD are skipped; sequence-specific navigator identification/removal still runs so navigator samples do not enter imaging k-space. The current motion model uses the single time channel, so this tests motion proportional to time, not independently fitted motion per bin. This does not disable motion correction. The non-rigid case continues to use the normal measured navigator modes.

```bash
python pipelines/reconstruct_mosar_folder.py /home/pyuser/wkdir/data/GRICS-torch/MOSAR --device gpu --coil-sensitivity-config espirit --modes non_rigid rigid_linear_without_navigators rigid_fourier_without_navigators --output-root runs/mosar_espirit_crop090_lambda05_comparison
```

## ESPIRiT comparison

Run the same acquisitions and reconstruction modes with GPU ESPIRiT in a separate output root:

```bash
python pipelines/reconstruct_mosar_folder.py /home/pyuser/wkdir/data/GRICS-torch/MOSAR --device gpu --coil-sensitivity-config espirit --output-root runs/mosar_espirit
```

This creates `runs/mosar_espirit/progress.xlsx`; do not pass the completed Odille workbook to this comparison. The default ESPIRiT settings use a central 24-sample calibration cube, 6-sample kernels and full-resolution spatial map batching; see [coil sensitivity calculation](../implementation/coil_sensitivity_calculator.md). Imaging resolution and reconstruction settings are unchanged. The folder runner does not save or load ESPIRiT map checkpoints. Each reconstruction method calculates maps in memory and shares them between MP2RAGE contrasts. Existing map files are left untouched; retries calculate maps again. Choose a new output root when changing map settings; Excel remains the sole completion record.

For one acquisition, pass its Siemens `.dat` path instead of a directory. `--espirit-eigenvalue-crop VALUE` overrides the support threshold for that run only, without modifying the shared TOML. Use a separate output root for every cutoff. The sweep below defaults to CH2 day-1 MID56 followed by day-2 MID153. It finishes cutoffs 0.7, 0.6, and 0.5 for the first file before starting the second. Each contrast is decoded once per file and retained in RAM across cutoff trials; maps and reconstructions are recalculated for each cutoff. The temporary conversion stays leased until the file finishes, then conversion and RAM inputs are released. No reconstruction tensors or maps are saved. Each session/acquisition/cutoff has its own output folder and workbook. The sweep skips completed workbook entries; pending retries replace only their previous trial output. This in-memory sweep reports failures and continues without an automatic device fallback.

```bash
python validation_studies/navigator_motion_draft/run_espirit_crop_sweep.py --device gpu --output-root runs/mosar_espirit_CH2_crop_sweep
```

## Excel progress and retries

The **Acquisitions** sheet is the progress table: one row per `.dat` file, with subject folder, acquisition filename, MPRAGE/MP2RAGE type, navigator count per group, and a separate completion column for each reconstruction case. When loading an existing workbook, the runner appends the two rigid-without-navigators columns while preserving existing results. The `dicom_file_index` column assigns each acquisition a positive index within its subject folder. Existing indices are retained on resume; newly discovered files append after the highest existing index, even if their names sort earlier. Initially unindexed acquisitions are assigned in filename order. Keep this column unchanged to preserve series numbers. Rows are sorted by subject and acquisition. Each method cell is blank until its DICOM export succeeds, then contains the export manifest path. The **Attempts** sheet records successes, failures, skipped preparation, and log paths. Keep the worksheet names and column headers unchanged. Existing workbooks lose their subject summary on the next save; acquisition results and attempt history are preserved.

Edit and close the workbook between launches. Clear one method cell on **Acquisitions** to rerun exactly that file and method. Delete an acquisition row to rerun all selected cases for that file. No summary, attempt-history entry, or existing output folder overrides an empty method cell. Excel controls completion; source size and modification time are informational and do not automatically invalidate successful entries. MP2RAGE additionally requires saved INV1/INV2 phase DICOMs: selected methods whose completed manifests lack either phase series are explicitly queued for reconstruction again. Completed MPRAGE entries remain skipped. This allows resuming an existing workbook after enabling phase exports without rerunning MPRAGE. Preserve the same input root, workbook, and output root when resuming.

The workbook is updated atomically after each outcome, rather than only at the end. A lock prevents two batch instances from updating the same workbook simultaneously. If Excel cannot be saved, tracking errors are printed; close Excel and correct permissions before restarting.

## Input checks and reconstruction settings

The script reads the raw header's protocol name to distinguish MPRAGE and MP2RAGE; custom sequences may share an executable name. Unknown or conflicting protocol names are skipped without guessing from filenames. After conversion, it validates imaging set counters and the navigator layout, selects all available navigator ordinals (`[0]` or `[0, 1, 2]`), and passes that selection to the pipeline. MPRAGE uses first-set navigators; MP2RAGE uses second-set navigators and a shared motion model for both contrasts. Inconsistent layouts are reported and skipped.

The no-correction, rigid linear, and rigid Fourier runs use `config/reconstruction/rigid_3d_mosar.toml`; no-correction fixes motion to zero, linear explicitly uses `rigid_interpolation="linear"`/`warp_backend="gather"`, and Fourier uses `rigid_interpolation="fourier"`/`warp_backend="sparse"`. Non-rigid uses `config/reconstruction/nonrigid_3d_mosar.toml`. Navigator registration and coil sensitivity settings remain in their existing configuration files. No reconstruction TOML files are rewritten by the batch script.

Converted data stays leased only while that acquisition's methods are attempted, allowing reuse by their processes. The batch explicitly enables deletion on lease release and disables persistent preprocessing caches. Each failed method has its own log under `OUTPUT_ROOT/cases`; later methods and acquisitions are still attempted. Interrupted or unsuccessful runs are not marked complete. Each acquisition/method has a single fixed result folder, `cases/<subject>/<acquisition>_<identifier>/<method>/reconstruction/current/`. Retrying an empty method cell replaces that method's previous `current/` output, including a failed GPU attempt before CPU fallback. Completed methods are skipped and retain their saved outputs. Existing timestamped outputs are not scanned to infer completion.

## CPU fallback

With `--device gpu`, a reconstruction failing with a CUDA-library error or insufficient GPU workspace is retried once on CPU in a fresh process. The console explicitly announces the fallback. The **Attempts** sheet records `retrying_cpu` with the GPU error and then the CPU outcome; completion messages identify the device that succeeded. Each method retains separate `batch_gpu.log` and `batch_cpu.log` files. The successful method cell still contains its export manifest, so clearing it retains the usual retry behavior.

Input/configuration errors, incomplete exports, and killed processes without a GPU error report are recorded without a CPU retry. A failed CPU retry leaves the method cell empty; later methods/acquisitions are still attempted on the requested device. With `--device cpu`, each reconstruction is attempted once on CPU. A fallback restarts the whole reconstruction for that method, including preparation.

## Starting a batch

Pending reconstructions start immediately after checking Excel. There is no waiting period or file-stability test. Run the script when the input files are ready. Malformed inputs and reconstruction failures are recorded and skipped; only successful DICOM exports are marked complete. Inputs changing during preparation or reconstruction are not marked successful for that attempt.

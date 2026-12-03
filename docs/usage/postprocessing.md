# Postprocessing and export

`JointReconstructor.run()` returns the native image and motion model produced by the solver. Postprocessing is an optional calling-workflow step that turns that reconstruction into the image required for review, analysis, storage, or exchange.

## Why postprocess

The solver produces an image on the grid that is convenient for reconstruction. Before the image is reviewed or exported, the pipeline prepares it for its intended use:

1. **Restore the requested field of view and matrix.** The solver grid, encoded grid, and final reconstruction grid can differ. The pipeline zero-fills k-space to the encoded grid and center-crops to the reconstruction matrix specified in the acquisition header. This places the result on the requested final grid; it does not recreate anatomy outside the acquired field of view.
2. **Optionally normalize the intensity.** MRI intensity is not an absolute physical unit, and receive-coil sensitivity can make the same tissue appear brighter in one location than another. MRI manufacturers commonly offer intensity-correction options for this reason. GRICS-torch can similarly divide the reconstruction by its prepared GRICS reference image, producing a more uniform presentation scale when this is appropriate for the workflow.
3. **Encode pixels for DICOM.** DICOM output uses an unsigned 16-bit container, with 12 bits stored for each pixel. The exporter therefore converts the final magnitude image to integer values from 0 to 4095. This DICOM scaling is required for the file representation and is separate from the optional GRICS-reference normalization.

Keep the native image whenever the final image is changed so the solver result remains available for quality assessment or another downstream transformation. The returned motion model remains on the solver grid; changing the image grid does not transform its motion coordinates.

## Standard pipeline postprocessing

The Siemens 2D and 3D pipelines apply the following sequence after `JointReconstructor.run()`:

1. Preserve the solver output as `native_image`. This is the complex image on the solver grid and remains available for quality checks or a different downstream workflow.
2. Optionally normalize the image by the prepared GRICS reference image. The pipeline divides by the reference magnitude, replacing reference values below its mean magnitude with that mean to avoid unstable amplification in low-signal regions.
3. Restore the requested image grid. The pipeline restores the header encoded matrix in Fourier space, padding a smaller solver grid or trimming the reader's known acceleration-expanded grid, then center-crops the image to the reconstruction matrix in the ISMRMRD header. If the image already has the requested shape, this step leaves it unchanged.
4. Save and export the final image. Tensor output uses the normalized and zero-filled/cropped image. DICOM export then takes its magnitude and scales it to the 12-bit stored pixel range; the motion model remains on the solver grid.

The normalization setting comes from `config/postprocessing/nonrigid_2d_breast.toml` or `config/postprocessing/nonrigid_3d_breast.toml`. The zero-fill helpers obtain their encoded and reconstruction sizes from the acquisition header. If a converted header omits a reconstruction size, they derive it from the encoded matrix and field-of-view ratio.

For a prepared `data` object, the corresponding image steps are:

```python
from pipelines.utils.postprocessing import (
    grics_reference_image_for_normalization, grics_zero_fill_shapes,
    grics_zero_fill_volume_shapes, normalize_reconstruction_by_grics_reference,
    zero_fill_loaded_reconstruction,
)
from src.runtime.runtime_config import load_postprocessing_config

config_file = f"config/postprocessing/nonrigid_{data.params.data_dimension.lower()}_breast.toml"
postprocessing = load_postprocessing_config(config_file)
image, motion = reconstructor.run()
native_image = image.detach().cpu()
if postprocessing.normalize_image_by_grics_reference:
    reference_image = grics_reference_image_for_normalization(data, image)
    image, _ = normalize_reconstruction_by_grics_reference(image, reference_image)
shape_reader = grics_zero_fill_volume_shapes if data.params.data_dimension == "3D" else grics_zero_fill_shapes
target_shape, encoded_shape = shape_reader(data.input_loader)
image = zero_fill_loaded_reconstruction(image, target_shape, encoded_shape)
```

`grics_zero_fill_shapes(...)` reads the in-plane matrix sizes for 2D; `grics_zero_fill_volume_shapes(...)` adds the partition sizes for 3D. Both validate the loaded grid against the encoded grid and the reader's acceleration-dependent expansion. A supported expanded grid is reported explicitly and restored by centered Fourier cropping before the image-space field-of-view crop; unrelated oversized grids are rejected. `zero_fill_loaded_reconstruction(...)` applies the validated shape to the final two or three spatial axes with [`zero_fill_grics_image_to_shape(...)`](../../src/utils/zero_fill.py). The original motion model stays on the solver grid. In the 2D pipeline, this sequence runs in each slice worker; in the 3D pipeline, it runs once on the full volume.

## Save the native and final results

Call `write_reconstruction(...)` after the final image has been chosen. It saves the configured tensors and records metadata about the image stage. Pass `native_image` and set `image_stage="after_postprocessing"` so the output metadata distinguishes the saved final image from the solver image.

```python
from src.runtime.output_layout import write_reconstruction

write_reconstruction(
    data.params, image, motion, native_image=native_image,
    image_stage="after_postprocessing",
)
```

When no image transformation is applied, save the image returned by `run()` and use the default `image_stage`, `"before_postprocessing"`. The [output guide](outputs.md) describes the output files and saving flags.

## Export

Export follows postprocessing because exported pixels should represent the final chosen image. The Siemens 2D pipeline writes one DICOM per prepared slice with [`write_reconstruction_dicom(...)`](../../src/utils/dicom_export.py); the 3D pipeline uses [`write_volume_dicoms(...)`](../../src/utils/dicom_export.py) to expand the slab center into slice positions. Both convert the postprocessed complex image to magnitude, shift its minimum to zero, and scale its maximum to a value no greater than 4095. They store these values as `uint16` pixels with 12 meaningful bits (`BitsAllocated = 16`, `BitsStored = 12`). The volume exporter derives z spacing from the encoded z field of view and matrix size, preserving spacing even if z was zero-filled or cropped. The DICOM geometry and pixel matrix must describe the final image grid.

The Siemens pipelines provide concrete normalization, zero-filling, and DICOM-export examples. See the [2D T2 pipeline](../architecture/pipelines.md#2d-t2-pipeline), the [3D low-resolution pipeline](../architecture/pipelines.md#3d-low-resolution-pipeline), and the [output guide](outputs.md).

## Siemens navigator reconstruction and export

Run `python pipelines/siemens_MP2RAGE_navigators.py acquisition.dat --output-root runs/siemens_MP2RAGE_navigators` with a Siemens `.dat` input. The pipeline accepts only Siemens files and converts the acquisition once internally for both contrasts. Generated conversions are removed after use when `remove_temporary_data_after_run = true` (the default). `--device cpu|gpu` selects computation (default `gpu`); `--reconstruction-config` selects a 3D rigid or non-rigid reconstruction file (default `config/reconstruction/nonrigid_3d_mosar.toml`). `--dicom-header-dir` optionally supplies public metadata. `--dicom-file-index` optionally sets the positive acquisition index within its subject folder; otherwise standalone runs use the 1-based position among sorted sibling `.dat` files. Python callers can pass normal reconstruction overrides to `run_pipeline(...)`; navigator eigenmode settings come from `config/physiological_data/navigators.toml`.

`--without-navigators` replaces measured motion eigenmodes with one increasing scanner-time signal and equal-count temporal bins. See [the time-only comparison](reconstruct_mosar_folder.md#without-navigator-derived-motion-signals) for shared-contrast behavior and the resulting motion-model assumption.

For single-set MPRAGE such as P3, run `python pipelines/siemens_MPRAGE_navigators.py acquisition.dat --output-root runs/siemens_MPRAGE_navigators`. It uses first-set single navigators (`navigator_type="mosar-mprage"`, `navigator_set=0`, `navigator_imaging_set=0`, `navigator_directions=[0]`) and reconstructs only one image. The default reconstruction config is `config/reconstruction/rigid_3d_mosar.toml`; `--reconstruction-config` can select either supported 3D motion model. Output contains one magnitude DICOM series under `exports/dicom/mprage/` and an `exports/mprage.json` manifest. No inversion-image combination is performed. Both pipelines validate their expected set counters before reconstruction; the former `pipelines/mosar.py` entry point has been removed.

The MP2RAGE pipeline jointly reconstructs two separate images with one shared motion model. INV2 is prepared first so its coil sensitivity maps can be reused for INV1, preserving their relative complex phase. Both use second-set navigator modes on the shared scanner clock. The pipeline explicitly replaces per-contrast physiological standardization with INV2 readout means and standard deviations for both contrasts, preserving the same motion-signal zero. It retains the configured navigator endpoint policy, including holding values before the first or after the last navigator when `navigator_extrapolation = "edge"`. Readouts from both contrasts are clustered together into common motion states, using both sets of readout energies for energy-based binning. Their navigator signals are evaluated at their own acquisition timestamps. The shared navigator surrogate is assumed to describe motion during both contrast acquisitions.

Both complex volumes are zero-filled/cropped to the header reconstruction grid before combination. Independent reference-image intensity normalization is omitted to preserve their relative amplitude. The complex combination is `conj(INV1) * INV2 / max(Den, threshold * percentile(Den, p))`, where `Den = abs(INV1)**2 + abs(INV2)**2` and the maximum in the denominator is applied voxelwise. The settings `combination.denominator_floor_fraction` (0.01) and `combination.denominator_reference_percentile` (99) in `config/reconstruction/mp2rage_joint.toml` control this floor. The percentile includes all volume voxels and is calculated on CPU. This replaces the supplied MATLAB helper’s maximum-based reference. If the percentile is zero, zero denominators produce zero output and positive denominators retain the ordinary ratio. This denominator floor attenuates low-signal background. Completely zero input volumes explicitly produce a zero output. DICOMs export the signed real component, bounded by −0.5 and 0.5, preserving the phase-sensitive MP2RAGE contrast [1].

Navigator exports set `PatientName` and `PatientID` to the input `.dat` file’s parent folder name, such as `20240123_sp240009_P3`. Series numbers follow `1000 * file_index + contrast_offset + phase_offset + reconstruction_offset`. File indices start at 1 per subject. Contrast offsets are 0 for MPRAGE or combined MP2RAGE, 100 for INV1, and 200 for INV2; phase adds 10. Reconstruction offsets are 0 (uncorrected), 1 (non-rigid), 2 (rigid Fourier without navigators), and 3 (rigid Fourier with navigators). Rigid linear without/with navigators use offsets 4/5. The folder runner persists each acquisition’s index in the workbook so new files append without renumbering existing acquisitions; preserve that column when resuming. Each export retains its own unique series UID, including multiple acquisitions in the same subject folder.

Series descriptions and protocol names follow `MPRAGE|MP2RAGE [contrast] [PHASE] method RESEARCH ONLY`, with method labels `NO MOCO`, `NON-RIGID`, `NO NAVIG`, and `RIGID` for the four comparison modes. `NO NAVIG` denotes rigid Fourier reconstruction with the time-ramp surrogate; `RIGID` denotes rigid Fourier with measured navigators.

Navigator pipelines store sagittal rows with superior at the top when the original row progression was predominantly inferior-to-superior. Pixels are reversed together with their direction cosine and first-pixel position, preserving physical voxel locations. Stored pixels remain unsigned 16-bit integers with 12 meaningful bits; rescale tags recover intensity or phase values, which viewers may load as floating-point arrays.

The acquisition run contains `exports/dicom/inv1/`, `exports/dicom/inv2/`, and `exports/dicom/combined/`, each with one DICOM file per reconstructed partition. MP2RAGE also exports `exports/dicom/inv1_phase/` and `exports/dicom/inv2_phase/` with identical geometry and slice numbering, `ImageType` component `P`, and phase in radians over [−π, π]. Decode phase as `pixel_array * RescaleSlope + RescaleIntercept`; combine with the corresponding rescaled magnitude as `magnitude * exp(1j * phase)`. Both magnitude and phase retain 12-bit DICOM quantization, so recombination has that precision rather than exact tensor precision. These phase series are saved even when reconstruction tensor saving is disabled; MPRAGE still exports only its magnitude series. The series have distinct identifiers and the contrast/method numbers described above, with a shared study and frame of reference. INV1 and INV2 export magnitudes with fixed scaling over each complete volume. The combined series exports signed values through 12-bit unsigned pixels with `RescaleIntercept = -0.5` and `RescaleSlope = 1/4095`; a DICOM reader must apply these tags to recover the signed image. `VOILUTFunction = "LINEAR_EXACT"` supplies continuous display windowing over that range [2]. Inversion time and flip angle come from the matching sequence entry when available and are omitted for the combined image. Geometry and slice positions match across all five MP2RAGE series.

The validation-study collector [`refresh_masked_dicom_collection.py`](../../validation_studies/navigator_motion_draft/refresh_masked_dicom_collection.py) refreshes completed exports in `volunteer/S<series number>/*.dcm` folders without reconstruction. It replaces only combined MP2RAGE pixel values using one shared rigid-Fourier INV2 mask per acquisition: 2 mm Gaussian sigma, a smoothstep between 2% and 8% of its smoothed 99th-percentile intensity, multiplied by the largest filled 3D head component above 8%, a 7.5 mm preserved margin, and a 3 mm outer taper. Masked background has signed value zero. All parameters are explicit CLI arguments. Magnitude and phase pixels and all spatial geometry are preserved; display labels are standardized and new series/SOP identifiers avoid viewer caching. Source exports and the reconstruction workbook are unchanged. Combined exports lacking a completed rigid reference are explicitly deferred and listed in the collection manifest. Run the same command after additional reconstructions finish to refresh the collection.

```bash
python validation_studies/navigator_motion_draft/refresh_masked_dicom_collection.py --input-root runs/mosar_espirit_crop070_all_subjects --output-root runs/mosar_espirit_crop070_dicoms_by_volunteer --modes no_moco non_rigid rigid_fourier_without_navigators rigid_fourier --sigma-mm 2 --reference-percentile 99 --lower-fraction 0.02 --upper-fraction 0.08 --support-threshold-fraction 0.08 --support-margin-mm 7.5 --support-feather-mm 3
```

`exports/mp2rage.json` records the source acquisition, shared motion normalization, combination formula, and DICOM paths/identifiers. Normal reconstruction tensors are controlled by `save_reconstruction_tensors`; when enabled, the INV2 result folder also contains `image_mp2rage_combined.pt`. The returned dictionary includes `contrasts`, `combined_image`, `dicom_series`, `manifest_file`, and `run_folder`. Each GN cycle updates the INV2 image, then the INV1 image with the same motion fixed, then updates the motion from both weighted squared data residuals. Early stopping uses their combined weighted data residual. Motion regularization and preconditioner regularization are applied once to the summed system.

`config/reconstruction/mp2rage_joint.toml` supplies `contrast_weights` in `[INV2, INV1]` order; both default to 1.0 and must be finite positive values. Both k-space banks use INV2's intensity normalization divisor, preserving their relative signal amplitudes. Equal weights do not imply independent unit-signal normalization or estimated noise whitening. The manifest records weights, the common divisor, and joint reconstruction provenance. With tensor saving enabled, `images_joint_native.pt` has shape `[2, x, y, z]` in that order, `motion_parameters_shared.pt` stores the common model, and `joint_motion_states.pt` stores shared signal centers and per-contrast chronological labels. Per-contrast motion files contain the same parameters. The full k-space and residual banks remain on CPU; Jacobian gradient caches are reconstructed for one contrast at a time to bound GPU residency. This saves GPU memory at the cost of transfers and gradient recomputation. Per-contrast logs include the same shared motion-solve timing and joint run wall time; those totals should not be summed across contrasts.

Use `--no-motion-correction` with `pipelines/siemens_MP2RAGE_navigators.py` to reconstruct INV1 and INV2 iteratively with motion fixed to zero at every resolution. Coil-map estimation, image regularization, CG settings, and contrast combination stay configured as usual; navigator extraction and binning still run. The exported DICOM series include `NO_MOCO` in their descriptions, and run metadata records `motion_correction=false`. The MPRAGE pipeline accepts the same flag and reconstructs one image without motion correction. Omitting the flag enables motion correction.

## References

[1] Marques, J. P., et al. (2010). MP2RAGE, a self bias-field corrected sequence for improved segmentation and T1-mapping at high field. NeuroImage, 49(2), 1271–1281. [PubMed](https://pubmed.ncbi.nlm.nih.gov/19819338/).

[2] NEMA. [DICOM PS3.3, C.11.2: VOI LUT Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.2.html).

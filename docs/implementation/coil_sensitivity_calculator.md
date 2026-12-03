# CoilSensitivityCalculator implementation details

Source: [CoilSensitivityCalculator](../../src/preprocessing/CoilSensitivityCalculator.py).

## Calibration choices

`coil_sensitivity_config` selects the configuration file containing `coil_sensitivity_method` (`espirit` or `odille-spline`). `reference_kspace` is an optional `calculate()` argument, not a TOML setting.

| Method | Implementation and benefit |
| --- | --- |
| `espirit` | PyTorch ESPIRiT uses repetition-averaged reference k-space when supplied, otherwise imaging k-space. A separate reference permits calibration independent of imaging sampling. Calibration is volumetric for 3D and two-dimensional for singleton-z inputs. |
| `odille-spline` | Uses repetition-averaged imaging k-space, even when a separate reference is supplied. Coil magnitudes and phases are smoothed separately, allowing independent control of amplitude and phase variation. |

`espirit_calibration_width` sets the central fully sampled calibration region (default 24), `espirit_kernel_width` the patch width (default 6), and `espirit_max_iter` the power-method iteration budget. `espirit_svd_threshold` selects calibration singular vectors relative to the largest singular value; `espirit_eigenvalue_crop` masks map voxels by eigenvalue. Calibration is cropped on the host before averaging and transfer. Empty all-coil calibration samples raise an error instead of treating missing samples as measurements.

## Odille-spline method

These equations describe this implementation's `odille-spline` path. Let $k_{c,e}$ denote imaging k-space for coil $c$ and repetition $e$, with $N_e$ repetitions. Centered unitary inverse FFT gives coil images, their magnitudes, and the root-sum-of-squares reference:

$$
I_c=\mathcal F_{xyz}^{-1}\!\left(\frac{1}{N_e}\sum_e k_{c,e}\right),\qquad A_c=|I_c|,\qquad B=\sqrt{\sum_c A_c^2}.
$$

For 2D inputs the z axis is singleton. The complex phase proxy is damped in weak-signal regions using a fixed global threshold; it is the complex proxy, rather than wrapped phase angles, that is smoothed:

$$
\tau=0.05\max_{c,r}A_c(r),\qquad P_c(r)=\frac{I_c(r)}{\max(A_c(r),\tau)}.
$$

Define the per-plane smoothing filter $H_\eta$ below, where $\mathcal F_{xy}$ is the centered unitary 2D FFT. For centered integer frequency indices $p,q$ and plane size $N_x,N_y$, the exact smoothing symbol includes the unitary-FFT size factors:

$$
H_\eta(y)=\mathcal F_{xy}^{-1}\!\left(\frac{\mathcal F_{xy}(y)}{1+\eta W}\right),\qquad W_{p,q}=16\left[\frac{\sin^2(\pi p/N_x)}{\sqrt{N_x}}+\frac{\sin^2(\pi q/N_y)}{\sqrt{N_y}}\right].
$$

In code, $W$ is built as 16 times the sum of the real 1D FFTs of centered kernels with coefficients $(-1/4,1/2,-1/4)$. If either plane dimension is below three, the code sets $W=0$. Filtering is periodic in x/y and independent across z; $H_0$ is the identity. This direct Fourier division avoids an iterative smoothing solve.

With $\eta_A$=`spline_magnitude_smoothing` and $\eta_P$=`spline_phase_smoothing`, the filtered quantities are:

$$
\widetilde A_c=|H_{\eta_A}(A_c)|,\qquad \widetilde B=|H_{\eta_A}(B)|,\qquad \widetilde P_c=H_{\eta_P}(P_c).
$$

Separate weights control magnitude and phase smoothness. The map denominator replaces only exact reference zeros, using $\epsilon_C$=`coil_sensitivity_eps`; positive low-signal reference values are preserved:

$$
D(r)=\begin{cases}\widetilde B(r),&\widetilde B(r)>0,\\ \epsilon_C,&\widetilde B(r)=0,\end{cases}\qquad S_c^0(r)=\frac{\widetilde A_c(r)e^{i\arg\widetilde P_c(r)}}{D(r)}.
$$

Finally, maps have global maximum magnitude one:

$$
S_c(r)=\frac{S_c^0(r)}{\max_{d,r'}|S_d^0(r')|}.
$$

A non-positive map maximum raises an error. This convention fixes global scale; it does not impose voxel-wise sum-of-squares unity. The reconstruction calibration image is prepared independently by `CalibrationImageCalculator`, using its own smoothing setting. See [calibration-weighted image configuration](../usage/configuration/configuration.md#loaded-automatically).

## Device and precision choices

ESPIRiT uses PyTorch on the runtime device for the calibration SVD and spatial map evaluation; no CuPy backend is required. Calculations use complex64 and return complex128 maps. The covariance of kernels of width $k$ has Fourier bandwidth at most $2k-1$ per spatial axis. The implementation builds these compact covariance coefficients, evaluates the same Fourier polynomial at full-resolution grid points in spatial batches, and applies the configured power iterations and first-coil phase convention. It does not interpolate sensitivity maps or allocate a full-volume coil-by-coil covariance bank. `espirit_workspace_mb` controls spatial evaluation workspace; calibration SVD, compact coefficients and full output maps require additional storage. CUDA failures propagate to the caller; the folder runner logs and performs its explicit CPU retry policy. Spline filtering uses mixed precision internally and returns complex128 maps.

## Coil workspace

Odille estimation uses the [automatic coil batching policy](encoding_operator.md#automatic-coil-batching) for both spatial FFTs and spline filtering. The final complex128 maps are allocated before choosing the temporary workspace. A first pass accumulates the RSS reference and global magnitude maximum; a second pass recomputes coil images, applies the common phase threshold, and writes smoothed maps by coil group. Global map normalization is applied in place. Recomputing images trades an extra inverse FFT per coil for avoiding persistent full-coil image, magnitude, and phase buffers. The formula and smoothing precision remain unchanged apart from floating-point accumulation order.

`CalibrationImageCalculator` also accumulates its RSS reference by coil group, and `DataPreparer` groups the inverse FFT and coil combination used for the initial image. All three stages log their selected GPU coil group size. Loaded k-space, final maps, and single-volume reference/spline workspace still need to fit on the device.

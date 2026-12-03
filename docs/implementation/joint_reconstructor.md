# JointReconstructor implementation details

Source: [JointReconstructor](../../src/reconstruction/JointReconstructor.py). See the [algorithm](../algorithm.md) for notation and [architecture](../architecture/reconstruction.md) for state ownership.

## Update choices

`ResolutionLevels` defines the coarse-to-fine scales and `GN_iterations_per_level` the iteration budget at each scale. `N_motion_states` sets one state count or a per-level schedule; merging is supported only with `reconstruction_motion_type="non-rigid"`.

The image solve starts from the current image; the motion solve starts from a zero increment. These starting points reuse the image estimate and express motion refinement as a local correction. `lambda_r` controls image magnitude regularization, or distance to `external_image_regularizer` when supplied. `initial_image`, `initial_motion`, and `external_image_regularizer` are constructor arguments, not TOML settings. `use_calibration_weighted_image=true` instead solves for $p$ in $x=Cp$ using `calibration_image_prior` and penalizes $p$; it cannot be combined with an external image prior. `reconstruction_motion_type` selects rigid increment regularization or non-rigid spatial-gradient regularization, both weighted by `lambda_m`. The non-rigid penalty acts on the spatial gradient of the updated total field and contributes the current field's regularization term to the right-hand side. Penalizing the total field controls accumulated spatial roughness across iterations.

`motion_preconditioner=true` enables non-rigid motion preconditioning using local Jacobian-normal blocks and pseudo Gauss–Seidel factors. Factors use complex64 storage; triangular solves run on the CPU, including for GPU reconstruction, so transfers have a cost. The local approximation avoids a full motion matrix; compact factors save memory. See [preconditioner details](motion_preconditioner.md) for factor layout and limits.

Let $\lambda_{\mathrm{eff}}$ and $\mu_{\mathrm{eff}}$ be the scaled image and motion weights. Without calibration weighting or an external image prior, the image system is:

$$
(E^H E+\lambda_{\mathrm{eff}}I)\rho=E^H k.
$$

For non-rigid motion, the current field contributes to the right-hand side because the penalty acts on $\alpha+\delta\alpha$:

$$
(J^H J+\mu_{\mathrm{eff}}G^H G)\delta\alpha=J^H\delta k-\mu_{\mathrm{eff}}G^H G\alpha.
$$

Here $G$ is the spatial regularization gradient. Rigid motion instead penalizes the increment and omits the current-field term:

$$
(\mathrm{Re}(J^H J)+\mu_{\mathrm{eff}}D)\delta\alpha=\mathrm{Re}(J^H\delta k),
$$

with $D$ selected by `rigid_motion_damping` (see [rigid damping](#rigid-damping)).

## Rigid damping

The rigid parameters of a state are translations in voxels and rotations in radians, and the curvatures of $J^HJ$ for the two differ by orders of magnitude: on the Shepp–Logan validations, the diagonal of the rotation block is 240 to 270 times that of the translations at $128^2$ and about 440 times at $128\times128\times64$, and the ratio grows with the matrix size. With $D=I$ (`rigid_motion_damping="identity"`), the probe scale follows the rotation block, so $\lambda_m=0.2$ is about 0.1 times the rotation curvature but 30 (2D) to 60 (3D) times the translation curvature: a Gauss–Newton iteration then recovers about 90 % of the remaining rotation error and 3.5 % (2D) or 1.6 % (3D) of the remaining translation error.

With `rigid_motion_damping="diagonal"` (default), $D=\mathrm{diag}(\mathrm{Re}(J^HJ))$, the damping of Marquardt [1], and $\mu_{\mathrm{eff}}=\lambda_m$. A parameter that is not coupled to the others then moves $1/(1+\lambda_m)$ of its Gauss–Newton step, whatever its unit and the resolution level. The parameters of a state change only that state's k-space lines, so $J^HJ$ is block diagonal over the states, and the probe equal to one on parameter $j$ of every state returns column $j$ of every block: $D$ costs $N_\alpha$ products of the motion normal operator per Gauss–Newton iteration (3 in 2D, 6 in 3D). CG solves the scaled system

$$
(S\,\mathrm{Re}(J^HJ)\,S+\lambda_m I)\delta\alpha'=S\,\mathrm{Re}(J^H\delta k),\qquad \delta\alpha=S\delta\alpha',\qquad S=D^{-1/2},
$$

which has a unit diagonal; neither probe estimation nor voxel-aware scaling applies to it. A parameter whose curvature is below $10^{-12}$ of the largest of its kind (a state without k-space data, a constant image) is not updated, with a message.

## Regularization normalization

The effective weights are $\lambda_{\mathrm{eff}}=\lambda_r s_{\mathrm{image}}$ and $\mu_{\mathrm{eff}}=\lambda_m s_{\mathrm{motion}}$, except for the rigid motion step with `rigid_motion_damping="diagonal"` ([rigid damping](#rigid-damping)). `regularization_scaling` selects `direct` or `voxel_aware`; `cg_use_reg_scale_proxy` controls probe estimation. Weights are not interchangeable between modes, image parameterizations, or data scales.

### Direct weights

With `regularization_scaling="direct"` and `cg_use_reg_scale_proxy=false`, both scales equal one: `lambda_r` and `lambda_m` apply directly.

### Probe-based scaling

With `regularization_scaling="direct"` and `cg_use_reg_scale_proxy=true`, `cg_reg_scale_num_probes` random probes estimate relative data/regularizer operator magnitudes. The estimate is cached separately for image and motion at each resolution level, avoiding repeated probe work and holding the scale fixed within that level. See [CG probe scaling](conjugate_gradient_solver.md#linear-system-and-regularization) for the formula and guards.

### Voxel-aware scaling

With `regularization_scaling="voxel_aware"`, scaling explicitly accounts for resolution, physical spacing, and data magnitude. Write $n_\ell$ and $n_f$ for level and full-resolution voxel counts, $q=\sqrt{n_\ell/n_f}$, $a$ for `kspace_scale`, and $h_i=h_{f,i}N_{f,i}/N_{\ell,i}$ for level voxel spacing in mm:

$$
s_{\mathrm{image}}=q a\|b\|_2,\qquad s_{\mathrm{motion}}=q(\min_i h_i)^4\|J^H\delta k\|_2.
$$

Here $b$ is the back-projected measured data before adding a centered prior. Non-rigid gradient regularization also uses $h_i$. Full-resolution spacing is supplied through the constructor argument `voxel_spacing_mm`; `kspace_scale` is also a constructor argument, derived upstream from `normalize_kspace`, `kspace_norm_mode`, and `kspace_norm_eps`.

These scales are recomputed for each solve. Probe estimation is skipped in this mode, even when `cg_use_reg_scale_proxy=true`; that option affects only `direct` scaling.

### External image prior

In [`_solve_image()`](../../src/reconstruction/JointReconstructor.py), an external prior $z$ returned by `external_image_regularizer` uses the same image scale $s$ as the zero-centered penalty. With $\lambda_{\mathrm{eff}}=\lambda_r s$, the centered-prior problem is:

$$
\min_\rho\;\|E\rho-k\|_2^2+\lambda_{\mathrm{eff}}\|\rho-z\|_2^2,\qquad (E^H E+\lambda_{\mathrm{eff}}I)\rho=E^H k+\lambda_{\mathrm{eff}}z.
$$

The scale is determined before adding the prior term to the right-hand side: prior magnitude does not enter the probe estimate or voxel-aware data norm. There is no separate normalization of $z$; the caller must supply it in the current image's units. The API argument `regularization_weight` can replace `lambda_r`, but the selected scaling still applies.

### Calibration-weighted prior

With `use_calibration_weighted_image=true`, the prior is instead multiplicative: `calibration_image_prior` defines $C$, and [`CalibrationPriorEncodingOperator`](../../src/reconstruction/joint_reconstructor_utils/calibration_prior.py) replaces $E$ by $EC$:

$$
\rho=Cp,\qquad \min_p\;\|ECp-k\|_2^2+\lambda_{\mathrm{eff}}\|p\|_2^2.
$$

Probe scaling therefore measures $(EC)^H(EC)$ against the identity, while voxel-aware scaling uses $b=(EC)^Hk$ in the voxel-aware image-scale formula. The internally generated $C$ has mean magnitude one, as described in [coil-map normalization](coil_sensitivity_calculator.md#odille-spline-equations); caller-supplied calibration images are validated but not rescaled to unit mean. The penalty controls the image relative to $C$, rather than its raw intensity. This mode cannot be combined with an external centered prior.

## Outer stopping

`gn_early_stopping=true` enables Gauss–Newton early stopping by comparing $\|\delta k\|_2/(\|k\|_2+10^{-12})$ within a resolution level. This residual uses the updated image and motion from before that iteration's motion update. On an increase, the saved image/motion pair that produced the best accepted residual is restored. `update_motion_on_final_iteration=false` omits the final motion update so the output image matches its motion model. These checks are separate from [CG stopping](conjugate_gradient_solver.md#stopping-and-returned-solution). Restoring an accepted pair prevents a worsening iteration from becoming the level output.

## Joint contrast reconstruction

`MultiContrastJointReconstructor` alternates one image solve per contrast with one shared motion solve. Native images are stored with a leading contrast axis; acquisition sampling and residuals stay in per-contrast collections. All images use the same complex sensitivity maps and one acquisition intensity normalization divisor. Each image retains its own calibration prior.

For contrast data residuals $r_c = y_c - E_c(\alpha)x_c$, motion Jacobians $J_c$, and configured positive weights $w_c$, the linearized data normal and RHS are $H = \sum_c w_c J_c^H J_c$ and $b = \sum_c w_c J_c^H r_c$. Real motion steps use their real parts. The existing rigid increment damping or non-rigid total-field regularization is added to this summed system once. Each image CG solve divides its image regularization weight by $w_c$, equivalent to weighting that contrast's data term. Effective regularization still follows the configured direct or voxel-aware scaling policy, evaluated once for the joint motion RHS.

`DataPreparer.prepare_reconstructor_inputs(defer_motion_binning=True)` prepares contrast data without fitting an independent state partition and leaves the single-image reconstruction-ready flag false. `PreparedContrast.from_prepared_data` captures that data for joint reconstruction. `MotionBinner.assign_joint_states` then assigns all readouts together. Resolution preparation crops each acquisition separately, removes only states absent from every contrast, and performs any non-rigid state reduction on the pooled contrast data. A state can remain empty in one contrast. Rigid transforms use common state IDs; non-rigid spatial coefficients multiply the common state signal values derived from each contrast's synchronized readouts.

`JointContrastJacobian` constructs one contrast Jacobian at a time and sums normal products and adjoint residuals. The non-rigid preconditioner sums weighted local normal blocks before adding the regularization stencil and factoring. Acquisition and residual banks reside on CPU while image/parameter arithmetic runs on the configured device. GN rollback restores both images and their common motion together when the combined weighted data residual increases. The single-image solver remains the path for MPRAGE and other existing workflows.

## References

[1] Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *Journal of the Society for Industrial and Applied Mathematics*, **11**(2), 431–441. [doi:10.1137/0111030](https://doi.org/10.1137/0111030).

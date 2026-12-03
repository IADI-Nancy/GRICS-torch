# Reconstruction architecture

`JointReconstructor` owns the multi-resolution image and motion solve for one prepared slice or volume. Its input contract comes from [data preparation](data_preparation.md); notebook and pipeline usage is in the [standard reconstruction workflow](pipelines.md#standard-reconstruction).

## Data flow

```mermaid
flowchart TD
    Prepared[Prepared k-space, coil maps, sampling layout,<br/>motion signal and params] --> Solver[JointReconstructor]
    Resampling[Resolution helpers] -->|"In: full acquisition and level scale<br/>Out: level data and initial estimates"| Solver
    Motion[MotionOperator] -->|"In: current motion model<br/>Out: state-specific warps"| Encoding[EncodingOperator]
    Motion --> Jacobian[MotionPerturbationSimulator]
    Encoding -->|"In: image, coil maps and sampling<br/>Out: forward, adjoint and normal operations"| Solver
    Jacobian -->|"In: current image and motion<br/>Out: linearized motion operations"| Solver
    CG[ConjugateGradientSolver] -->|"In: encoding or motion system<br/>Out: image or motion increment"| Solver
    Solver --> Result[Image and motion model]

    %% Invisible links keep prepared inputs above all supporting components.
    Prepared ~~~ Resampling
    Prepared ~~~ Motion
    Prepared ~~~ CG

    classDef coordinator fill:#bfdbfe,stroke:#1d4ed8,stroke-width:3px,color:#172554
    classDef pythonClass fill:#dbeafe,stroke:#2563eb,color:#172554
    class Solver coordinator
    class Motion,Encoding,Jacobian,CG pythonClass
```

Blue nodes are Python classes; the darker node coordinates reconstruction. Uncolored nodes are inputs, helpers, or outputs. `In` and `Out` describe each component's contract. `JointReconstructor` builds and connects the operators; it owns the reconstruction state and iteration policy.

## Solver state

The full-resolution acquisition stays in `Data_full`. Each resolution has its own cropped k-space, resized coil maps, remapped sampling indices, and image and motion estimates. Resolution helpers remove states without acquired samples in the current crop; non-rigid reconstruction can additionally merge states. Rigid state IDs connect the compact per-level motion model to retained transforms in the original state order. The next level receives image and motion estimates with this mapping; temporary operators and the previous level data dictionary are released before preparing the next level. At the native grid, level data shares the read-only full-resolution coil maps instead of interpolating a duplicate. Initialization and output semantics are in the [motion guide](../usage/configuration/motion.md#motion-binning-and-reconstruction-states).

Iteration residuals reuse one prediction buffer, which may reside on CPU according to the operator workspace policy; source acquisition tensors and parameter updates retain their device ownership. K-space buffer storage is described in the [encoding implementation](../implementation/encoding_operator.md#k-space-buffer-storage).

Within a Gauss–Newton iteration, fixed motion defines the encoding operator for the image solve. The updated image produces a k-space residual, which the motion Jacobian uses to solve for an increment. Rigid motion penalizes increment magnitude; non-rigid motion penalizes spatial variation of the updated field and can use a motion preconditioner.

`JointReconstructor` owns iteration counts, final-motion-update policy, and early stopping. The logger records progress but does not choose updates. Encoding and motion-Jacobian operators each own a `CoilBatchPlanner` that selects FFT coil groups from live GPU workspace availability or the CPU cache budget; this changes execution grouping without changing the prepared data or solver state. Memory policy and limits are described in [automatic coil batching](../implementation/encoding_operator.md#automatic-coil-batching).

For multiple contrasts, `MultiContrastJointReconstructor` owns the contrast image bank, shared state partition, and single motion model. Its `JointReconstructor` workers own per-contrast image CG settings and calibration priors. `DataPreparer` can defer binning for joint preparation; `PreparedContrast` owns the resulting CPU acquisition storage; sensitivity maps and the current warp are shared on the compute device. `JointContrastJacobian` streams per-contrast Jacobians and sums their weighted normal products and adjoint residuals. Joint state selection retains a state if any contrast has samples at that resolution. Solver equations and weighting are described in [joint contrast reconstruction](../implementation/joint_reconstructor.md#joint-contrast-reconstruction).

## Optional path and output boundary

Calibration-weighted reconstruction changes the image variable to `x = C p`, where `C` is the calibration magnitude supplied by preparation. This changes the image encoding and regularization, not the motion solve. Voxel-aware regularization scaling requires encoded voxel spacing from the caller.

`run()` returns the image and motion model; the caller owns postprocessing and final export. The usage documentation describes [output files](../usage/outputs.md) and [standard reconstruction workflow](pipelines.md#standard-reconstruction).

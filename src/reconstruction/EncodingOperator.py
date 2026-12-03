import os
import torch
from src.utils.fftnc import fftnc, ifftnc
from src.reconstruction.utils.coil_batching import CoilBatchPlanner

class EncodingOperator:
    """
    MRI encoding of one shared image into all acquisition repetitions.

    SamplingIndices describes complete readout lines, assigned to disjoint
    motion states within each repetition, as produced by MotionSamplingPreparer.
    Incomplete lines are supported through the composed normal operator.
    Forward encoding uses the same image for every repetition; the adjoint
    sums their contributions without averaging. Nex counts acquisitions,
    while the reconstructed image has only spatial axes.

    Methods:
    - forward(x)   : forward operator (image -> k-space)
    - adjoint(y)  : adjoint operator (k-space -> image)
    - normal(x)   : normal operator (image -> image)

    Implementation notes (performance; results identical to the reference
    implementation up to floating-point summation order):
    - the coil axis is processed in automatic GPU-memory-sized FFT batches;
    - the warped image of a state is computed once and reused for every
      repetition (it does not depend on the repetition);
    - the adjoint warp uses the transposed sparse operator cached inside
      MotionOperator instead of re-transposing the operator at every call;
    - contributions of all repetitions are accumulated before the adjoint
      warp (the warp is linear), so each state costs one adjoint warp.
    """

    def __init__(self, smaps, Nsamples, SamplingIndices, Nex, motionOperator):
        self.device = smaps.device
        self.smaps = smaps
        self.Nex = Nex
        self.Nsamples = Nsamples
        self.SamplingIndices = SamplingIndices
        self.motionOperator = motionOperator
        Ncoils, Nx, Ny, Nz = smaps.shape
        self._is_3d = int(Nz) > 1
        self._shape = (Nx, Ny, Nz) if self._is_3d else (Nx, Ny)
        # Arithmetic precision follows the motion operator (complex64 or complex128); inputs are cast on
        # entry. Full forward/adjoint/normal outputs are complex128; the shared coil/phase
        # kernel retains compute precision for accumulation by its caller.
        self.compute_dtype = getattr(motionOperator, 'compute_dtype', torch.complex128)
        # Coil maps with the coil axis first and spatial axes matching the image.
        self._smaps_b = smaps if self._is_3d else smaps.squeeze(-1)
        self._coil_batches = CoilBatchPlanner(self._smaps_b, self.compute_dtype, 'encoding')
        self._fft_dims = (1, 2, 3) if self._is_3d else (1, 2)
        self._phase_fft_dims = (2, 3) if self._is_3d else (2,)
        # Sampling is fixed throughout a CG solve; build the phase masks once for optimized normal operator.
        self._phase_encoding_masks = self._build_phase_encoding_masks()
        # normal() assumes complete readout lines; otherwise fall back to adjoint(forward).
        self._complete_lines = self._check_complete_lines()
        # Motion-state batching groups states into memory-budgeted chunks on CPU or GPU.
        # Coil batching is independent and remains active in both execution paths.
        # State batching pays off for launch-bound (small) problems and costs memory traffic on large ones:
        # default = batch when a state has at most GRICS_STATE_BATCH_MAX_VOXELS voxels (2^19), gather backend only.
        _mode = os.environ.get('GRICS_STATE_BATCH', 'auto')
        _small = self._smaps_b[0].numel() <= int(os.environ.get('GRICS_STATE_BATCH_MAX_VOXELS', str(2 ** 19)))
        self._batch_motion_states = (getattr(motionOperator, 'warp_backend', 'sparse') == 'gather'
                                     and (_mode == '1' or (_mode == 'auto' and _small)))
        if self._batch_motion_states:
            self._stacked_masks = self._stack_phase_masks()

    # ___________________________________
    # Classic operators
    # ___________________________________

    def forward(self, image, *, output_device=None):
        """Encode an image: warp -> coil weighting -> FFT -> sample selection."""
        output_device = self.device if output_device is None else torch.device(output_device)
        if self._batch_motion_states:
            return self._forward_with_state_batching(image, output_device)
        Ncoils = self.smaps.shape[0]
        N_motion_states = len(self.SamplingIndices[0])
        KspaceData = torch.zeros((Ncoils, self.Nex, self.Nsamples), dtype=torch.complex128, device=output_device)
        image_flat = image.reshape(-1).to(self.compute_dtype)
        for motion_state in range(N_motion_states):
            WarpedImage = self._warp(image_flat, motion_state)
            for c0, c1 in self._coil_batches.batches():
                WarpedImageFT = fftnc(WarpedImage.unsqueeze(0) * self._coil_batches.coil_maps(c0, c1), dims=self._fft_dims).reshape(c1 - c0, -1)
                for nex in range(self.Nex):
                    indices = self.SamplingIndices[nex][motion_state]
                    if indices.numel():
                        KspaceData[c0:c1, nex, indices.to(output_device)] = WarpedImageFT[:, indices].to(device=output_device, dtype=KspaceData.dtype)
                del WarpedImageFT
        return KspaceData.flatten()

    def adjoint(self, KspaceData):
        """Back-project k-space: zero-fill -> inverse FFT -> coil combination -> adjoint warp."""
        if self._batch_motion_states:
            return self._adjoint_with_state_batching(KspaceData)
        Ncoils = self.smaps.shape[0]
        N_motion_states = len(self.SamplingIndices[0])
        KspaceData = KspaceData.reshape(Ncoils, self.Nex, self.Nsamples)
        n_voxels = self._smaps_b[0].numel()
        Image = torch.zeros(self._shape, dtype=self.compute_dtype, device=self.device)
        for motion_state in range(N_motion_states):
            WarpedImage = torch.zeros_like(Image)
            for c0, c1 in self._coil_batches.batches():
                for nex in range(self.Nex):
                    indices = self.SamplingIndices[nex][motion_state]
                    if not indices.numel():
                        continue
                    KspaceDataNex = torch.zeros((c1 - c0, n_voxels), dtype=self.compute_dtype, device=self.device)
                    KspaceDataNex[:, indices] = self._coil_batches.kspace_samples(KspaceData, c0, c1, nex, indices)
                    image_coils = ifftnc(KspaceDataNex.reshape(c1 - c0, *self._shape), dims=self._fft_dims)
                    WarpedImage += (image_coils * self._coil_batches.coil_maps(c0, c1, conjugate=True)).sum(dim=0)
                    del KspaceDataNex, image_coils
            Image += self._unwarp(WarpedImage, motion_state)
        return Image.flatten().to(torch.complex128)

    def normal(self, image):
        """Apply E^H E, equivalent to adjoint(forward(image)), using the optimized paths below."""
        if not self._complete_lines:
            return self.adjoint(self.forward(image, output_device=self._coil_batches.kspace_output_device(self.Nex, self.Nsamples)))
        if self._batch_motion_states:
            return self._normal_with_state_batching(image)
        return self._normal_one_state_at_a_time(image)

    def residual(self, image, measured, *, output_device=None):
        """Compute measured-minus-predicted with one full buffer, CPU-stored if needed."""
        device = self._coil_batches.kspace_output_device(self.Nex, self.Nsamples) if output_device is None else torch.device(output_device)
        residual = self.forward(image, output_device=device).reshape(self.smaps.shape[0], self.Nex, self.Nsamples)
        measured = measured.reshape_as(residual)
        # Subtract coil by coil to avoid a second full prediction or host copy.
        for coil in range(self.smaps.shape[0]):
            torch.sub(measured[coil].to(device), residual[coil], out=residual[coil])
        return residual.flatten()

    # ____________________________________________
    # Optimized normal operators
    # ____________________________________________

    def _normal_one_state_at_a_time(self, image):
        """Apply the full E^H E, including warps, processing one motion state at a time."""
        N_motion_states = len(self.SamplingIndices[0])
        image_flat = image.reshape(-1).to(self.compute_dtype)
        Image = torch.zeros(self._shape, dtype=self.compute_dtype, device=self.device)
        for motion_state in range(N_motion_states):
            WarpedImage = self._warp(image_flat, motion_state)
            ImageSum = self.normal_without_motion(WarpedImage, motion_state)
            Image += self._unwarp(ImageSum, motion_state)
        return Image.flatten().to(torch.complex128)

    def normal_without_motion(self, image_in_acquisition_frame, motion_state):
        """Apply encoding followed by its adjoint, excluding both motion warps.

        motion_state selects sampling masks only; it does not move the image.
        The caller must supply an image already in the acquisition frame:

            normal(): reference image -> warp -> this method -> adjoint warp
            motion Jacobian: gradient-weighted perturbation -> this method

        Coil sensitivities and sampling are applied, summing over coils and
        repetitions. Input/output have spatial shape; output uses compute_dtype.
        Coils are batched on CPU/GPU regardless of motion-state batching.
        Complete readout lines allow phase-only FFTs (no readout-axis FFT).
        """
        if not self._complete_lines:
            raise ValueError('The phase normal kernel requires complete readout lines.')
        image = image_in_acquisition_frame.reshape(self._shape).to(self.compute_dtype)
        result = torch.zeros_like(image)
        for c0, c1 in self._coil_batches.batches():
            spectrum = torch.fft.fftn(image.unsqueeze(0) * self._coil_batches.coil_maps(c0, c1), dim=self._phase_fft_dims, norm="ortho")
            for nex in range(self.Nex):
                phase_mask = self._phase_encoding_masks[nex][motion_state]
                if phase_mask is None:
                    continue
                coil_images = torch.fft.ifftn(spectrum * phase_mask, dim=self._phase_fft_dims, norm="ortho")
                result += (coil_images * self._coil_batches.coil_maps(c0, c1, conjugate=True)).sum(dim=0)
                del coil_images
            del spectrum
        return result

    # _______________________________________________________
    # Optimized operators with memory-budgeted state batching
    # _______________________________________________________

    def _forward_with_state_batching(self, image, output_device):
        Ncoils = self.smaps.shape[0]
        KspaceData = torch.zeros((Ncoils, self.Nex, self.Nsamples), dtype=torch.complex128, device=output_device)
        image_flat = image.reshape(-1).to(self.compute_dtype)
        for s0, s1 in self._chunks():
            W = self.motionOperator.warp_all(image_flat, (s0, s1)).reshape(s1 - s0, 1, *self._shape)
            for c0, c1 in self._coil_batches.batches(s1 - s0):
                WFT = fftnc(W * self._coil_batches.coil_maps(c0, c1).unsqueeze(0), dims=tuple(d + 1 for d in self._fft_dims)).reshape(s1 - s0, c1 - c0, -1)
                for motion_state in range(s0, s1):
                    for nex in range(self.Nex):
                        indices = self.SamplingIndices[nex][motion_state]
                        if indices.numel():
                            KspaceData[c0:c1, nex, indices.to(output_device)] = WFT[motion_state - s0][:, indices].to(device=output_device, dtype=KspaceData.dtype)
                del WFT
        return KspaceData.flatten()

    def _adjoint_with_state_batching(self, KspaceData):
        Ncoils = self.smaps.shape[0]
        KspaceData = KspaceData.reshape(Ncoils, self.Nex, self.Nsamples)
        n_voxels = self._smaps_b[0].numel()
        Image = torch.zeros(n_voxels, dtype=self.compute_dtype, device=self.device)
        for s0, s1 in self._chunks():
            Y = torch.zeros((s1 - s0, n_voxels), dtype=self.compute_dtype, device=self.device)
            for c0, c1 in self._coil_batches.batches(s1 - s0):
                for nex in range(self.Nex):
                    Kfull = torch.zeros((s1 - s0, c1 - c0, n_voxels), dtype=self.compute_dtype, device=self.device)
                    for motion_state in range(s0, s1):
                        indices = self.SamplingIndices[nex][motion_state]
                        if indices.numel():
                            Kfull[motion_state - s0][:, indices] = self._coil_batches.kspace_samples(KspaceData, c0, c1, nex, indices)
                    img = ifftnc(Kfull.reshape(s1 - s0, c1 - c0, *self._shape), dims=tuple(d + 1 for d in self._fft_dims))
                    Y += (img * self._coil_batches.coil_maps(c0, c1, conjugate=True).unsqueeze(0)).sum(dim=1).reshape(s1 - s0, -1)
                    del Kfull, img
            Image += self.motionOperator.warp_T_all(Y, (s0, s1))
        return Image.to(torch.complex128)

    def _normal_with_state_batching(self, image):
        """Apply the full E^H E, including warps, to memory-budgeted groups of states."""
        image_flat = image.reshape(-1).to(self.compute_dtype)
        Image = torch.zeros(image_flat.numel(), dtype=self.compute_dtype, device=self.device)
        phase_dims = tuple(d + 1 for d in self._phase_fft_dims)
        for s0, s1 in self._chunks():
            W = self.motionOperator.warp_all(image_flat, (s0, s1)).reshape(s1 - s0, 1, *self._shape)
            Y = torch.zeros((s1 - s0, image_flat.numel()), dtype=self.compute_dtype, device=self.device)
            for c0, c1 in self._coil_batches.batches(s1 - s0):
                WFT = torch.fft.fftn(W * self._coil_batches.coil_maps(c0, c1).unsqueeze(0), dim=phase_dims, norm="ortho")
                for nex in range(self.Nex):
                    masks = self._stacked_masks[nex]
                    if masks is None:
                        continue
                    img = torch.fft.ifftn(WFT * masks[s0:s1], dim=phase_dims, norm="ortho")
                    Y += (img * self._coil_batches.coil_maps(c0, c1, conjugate=True).unsqueeze(0)).sum(dim=1).reshape(s1 - s0, -1)
                    del img
                del WFT
            Image += self.motionOperator.warp_T_all(Y, (s0, s1))
        return Image.to(torch.complex128)

    # ___________________________________
    # Helpers
    # ___________________________________

    def _warp(self, image_flat, motion_state):
        return self.motionOperator.warp(image_flat, motion_state).reshape(self._shape)

    def _unwarp(self, image, motion_state):
        return self.motionOperator.warp_T(image.reshape(-1), motion_state).reshape(self._shape)

    def _build_phase_encoding_masks(self):
        """Extract phase masks in unshifted FFT order for the normal operator."""
        Ncoils, Nx, Ny, Nz = self.smaps.shape
        phase_shape = (Ny, Nz) if Nz > 1 else (Ny,)
        masks = []
        for nex in range(self.Nex):
            nex_masks = []
            for motion_state in range(len(self.SamplingIndices[nex])):
                SamplingIndices = self.SamplingIndices[nex][motion_state]
                if SamplingIndices.numel() == 0:
                    nex_masks.append(None)
                    continue
                # Flattened indices are x * (Ny * Nz) + y * Nz + z.
                # The x=0 samples identify every acquired phase line, regardless
                # of index ordering. No full spatial mask is needed.
                phase_indices = SamplingIndices[SamplingIndices < Ny * Nz]
                phase_mask = torch.zeros(Ny * Nz, dtype=torch.bool, device=self.device)
                phase_mask[phase_indices] = True
                nex_masks.append(torch.fft.ifftshift(phase_mask.reshape(phase_shape)))
            masks.append(nex_masks)
        return masks

    def _check_complete_lines(self):
        """True when every state's samples are whole readout lines (all kx for each acquired ky[, kz])."""
        Ncoils, Nx, Ny, Nz = self.smaps.shape
        n_phase = Ny * Nz
        for nex in range(self.Nex):
            for motion_state, indices in enumerate(self.SamplingIndices[nex]):
                if indices.numel() == 0:
                    continue
                phase = indices % n_phase
                lines = torch.unique(phase)
                if indices.numel() != Nx * lines.numel() or torch.unique(indices).numel() != indices.numel():
                    print(f"[encoding] repetition {nex}, state {motion_state}: samples are not complete readout lines; "
                          "E^H E will use adjoint(forward), which is slower.", flush=True)
                    return False
        return True

    def _stack_phase_masks(self):
        """Per repetition: mask [Nm, 1, 1, Ny(, Nz)] for state-batched coil spectra."""
        stacked = []
        for nex_masks in self._phase_encoding_masks:
            shape = next((m.shape for m in nex_masks if m is not None), None)
            if shape is None:
                stacked.append(None); continue
            masks = [m if m is not None else torch.zeros(shape, dtype=torch.bool, device=self.device) for m in nex_masks]
            # [Nm, 1 (coil), 1 (readout axis), Ny(, Nz)] so that it broadcasts against [Nm, Nc, Nx, Ny(, Nz)]
            stacked.append(torch.stack(masks).unsqueeze(1).unsqueeze(1))
        return stacked

    def _chunks(self):
        Ncoils = self.smaps.shape[0]
        budget = int(float(os.environ.get('GRICS_STATE_BATCH_BUDGET_GB', '2')) * 2**30)
        return self.motionOperator.state_chunks(Ncoils * self._smaps_b[0].numel() * self._coil_batches.element_size,
                                               budget_bytes=self._coil_batches.state_budget(budget))

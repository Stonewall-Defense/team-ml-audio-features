###############################################################################
# Global Imports
###############################################################################
import math
from typing import Optional, Sequence
import warnings

###############################################################################
# 3PP Imports
###############################################################################
import torch

###############################################################################
# Local Imports
###############################################################################
from .amp_scale import ScalingType, create_scaler
from .types import AudioPreprocessor, AudioPostprocessor, BaseFeatureSource
from .util import scale_spec

###############################################################################
# Fixed Wavelets
###############################################################################

class FixedWaveletFeatureSource(BaseFeatureSource):
    def __init__(self,
                 sample_rate: int,
                *,
                preprocessors: Sequence[AudioPreprocessor] = (),
                postprocessors: Sequence[AudioPostprocessor] = (),
                hop_length: int = 256,
                f_min: float = 20,
                f_max: Optional[float] = None,
                q: float = 0.8,
                n_wavelets: int = 128
                 ):
        super().__init__(preprocessors=preprocessors, postprocessors=postprocessors)

        # keeping scaling type to power for now;
        # equivalent structures in feature_source.py wrap FeatureSource in a "channel"
        self.scalingtype = ScalingType.POWER

        if sample_rate < 1:
            raise ValueError("sample_rate must be >= 1")

        norm_f_min = f_min / sample_rate
        norm_f_max = 0.4 if f_max is None else f_max / sample_rate

        self._wavelet = FixedWavelet(n_wavelets, hop_length=hop_length, norm_f_min=norm_f_min, norm_f_max=norm_f_max, q=q)
        self.amplitude_to_DB = create_scaler(ScalingType.POWER)


    def _make_specs(self, wav: torch.Tensor) -> torch.Tensor:
        spec = self._wavelet(wav)  # (batch, wavelets, frames)
        power = self.amplitude_to_DB(spec)
        return scale_spec(power).unsqueeze(1)  # (batch, 1, wavelets, frames)


class FixedWavelet(torch.nn.Module):
    def __init__(self,
                n_wavelets: int,
                *,
                hop_length: Optional[int] = 256,
                norm_f_min: float = 20/44100,
                norm_f_max: float = 0.4,
                q: float = 0.8
                ):
        super().__init__()

        self.n_wavelets = n_wavelets
        self.q = q

        if (
            hop_length < 1
            or q <= 0
            ):
            raise ValueError("Invalid transform configuration")

        if not 0 < norm_f_min < norm_f_max < 0.5:
            raise ValueError("Require 0 < norm_f_min < norm_f_max < 0.5. Units are not Hz here.")

        if n_wavelets < 2:
            raise ValueError("Spawn more overwavelets")

        norm_log_freqs = torch.logspace(math.log10(norm_f_min), math.log10(norm_f_max), n_wavelets, base=10)

        sigma_n = q / (2 * math.pi * norm_log_freqs)

        half_lengths = torch.ceil(4 * sigma_n).long()
        half = int(half_lengths.max().item())

        self.kernel_size = 2 * half + 1
        self.hop_length = hop_length
        self.pad_left = half
        self.pad_right = half + 1 # match STFT frame count

        # Shared time coordinates
        n = torch.arange(-half, half + 1)


        # Frequency-dependent Gaussian envelopes
        envelope = torch.exp(
            -0.5 * (n[None, :] / sigma_n[:, None]).square()
        )

        # Explicitly truncate each wavelet at its own support
        mask = n.abs()[None, :] <= half_lengths[:, None]
        envelope = envelope * mask


        angles = -2 * torch.pi * norm_log_freqs[:, None] * n[None, :]

        real = torch.cos(angles) * envelope
        imag = torch.sin(angles) * envelope

        # Zero-mean correction, independently per wavelet
        real = real - envelope * (
            real.sum(dim=-1, keepdim=True)
            / envelope.sum(dim=-1, keepdim=True)
        )

        # Unit-energy normalization
        norm = (
            (real.square() + imag.square())
            .sum(dim=-1, keepdim=True)
            .clamp_min(1e-12)
            .sqrt()
        )

        self.register_buffer("wavelet_real", real / norm)
        self.register_buffer("wavelet_imag", imag / norm)
        self.register_buffer("frequencies", norm_log_freqs)
        self.register_buffer("kernel_lengths", 2 * half_lengths + 1)

    def forward(self, x: torch.Tensor):
        if x.dim() == 1:
            x = x.unsqueeze(0).unsqueeze(0)  # (1, 1, T)
        elif x.dim() == 2:
            x = x.unsqueeze(1)               # (B, 1, T)
        else:
            raise ValueError("x.dim() unsupported in FixedWavelet()!")

        # We're keeping 4 sigma of the gaussian envelope in the kernel:
        # guard against a kernel so large we can't pad it
        if x.shape[-1] <= self.pad_right:
            raise ValueError(f"Input length ({x.shape[-1]}) must exceed pad_right ({self.pad_right})")

        x = torch.nn.functional.pad(x, (self.pad_left, self.pad_right), mode="reflect")
        x = x.squeeze(1)                                          # (B, T_padded)

        frames = x.unfold(-1, self.kernel_size, self.hop_length)        # (B, frames, kernel_size)

        real = torch.matmul(frames, self.wavelet_real.T)              # (B, frames, n_wavelets)
        imag = torch.matmul(frames, self.wavelet_imag.T)

        power = real.square() + imag.square()                             # (B, frames, n_wavelets)

        # Match torch.stft output layout: (B, freq, frames)
        return power.permute(0, 2, 1)

"""features slot."""

from __future__ import annotations

from dataclasses import dataclass

from caarma.components.base import FeatureExtractor
from caarma.registry import ConfigError, register


@dataclass(frozen=True)
class FbankParams:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop: int = 160
    n_mels: int = 80
    coef: float = 0.97          # pre-emphasis

    def check(self) -> None:
        if self.win_length > self.n_fft:
            raise ConfigError("features/fbank: win_length cannot exceed n_fft")


@register("features", "fbank")
class Fbank(FeatureExtractor):
    """Log-Mel filterbank of the original CAARMA (feature/fbanks.py; identical to the author's fbanks_new.py)."""

    Params = FbankParams

    def __init__(self, params: FbankParams, **_):
        super().__init__()
        from feature.fbanks import Mel_Spectrogram
        self.n_mels = params.n_mels
        self.net = Mel_Spectrogram(sample_rate=params.sample_rate, n_fft=params.n_fft,
                                   win_length=params.win_length, hop=params.hop,
                                   n_mels=params.n_mels, coef=params.coef)

    def forward(self, waveform):
        return self.net(waveform)


@dataclass(frozen=True)
class WaveformParams:
    pass


@register("features", "waveform")
class Waveform(FeatureExtractor):
    """Passthrough: the encoder computes its own front end (ReDimNet2)."""

    Params = WaveformParams

    def __init__(self, params: WaveformParams, **_):
        super().__init__()

    def forward(self, waveform):
        return waveform

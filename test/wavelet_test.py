###############################################################################
# 3PP Imports
###############################################################################
import torch
import warnings

###############################################################################
# Testing Imports
###############################################################################
import unittest

###############################################################################
# Local Imports
###############################################################################
from AudioMlSpecTools import FixedWaveletFeatureSource, FixedWavelet, load_wav, scale_spec, AmplitudeToDB

# Constants
SAMPLE_RATE = 44_100
N_RUNS = 100

# Audio data
wav, _ = load_wav("test/res/380ACP-7-7WYYO4zK0hPS-9.wav")

ones = torch.ones(SAMPLE_RATE)

feat_source = FixedWaveletFeatureSource(SAMPLE_RATE)
wavelet = FixedWavelet(128)

class TestFixedWavelet(unittest.TestCase):
    def test_results(self):
        ref = scale_spec(AmplitudeToDB(stype="power", top_db=80.0)(wavelet(wav))).unsqueeze(1)
        out = feat_source(wav)
        # check that feature source and directly calling fixedwavelet give the same thing
        isclose = torch.allclose(ref, out, atol=0.01)

        print((out - ref).abs().max(), out.min(), out.max(), ref.min(), ref.max())

        self.assertEqual(ref.shape, out.shape)
        self.assertTrue(isclose)

"""Model adapters import without external data, weights, or montage files."""

import importlib
import os
import unittest
from unittest.mock import patch


ADAPTER_MODULES = (
    "models.mirepnet.adapter",
    "models.cbramod.adapter",
    "models.neurogpt.adapter",
    "models.ifnet.adapter",
    "models.eegnet.adapter",
    "models.adfcnn.adapter",
)


class ModelAdapterImportTests(unittest.TestCase):
    def test_all_six_adapters_import_without_external_assets(self):
        missing_assets = {
            "BSC_PRETRAINED_WEIGHTS": "/definitely-missing/pretrained",
            "MIREPNET_WEIGHT": "/definitely-missing/mirepnet.pth",
            "CBRAMOD_WEIGHT": "/definitely-missing/cbramod.pth",
            "NEUROGPT_WEIGHT": "/definitely-missing/neurogpt/pytorch_model.bin",
            "NEUROGPT_CHANNEL_MATRIX": "/definitely-missing/tMatrix_value.npy",
        }
        with patch.dict(os.environ, missing_assets, clear=False):
            for name in ADAPTER_MODULES:
                with self.subTest(module=name):
                    module = importlib.import_module(name)
                    self.assertTrue(hasattr(module, "ADAPTER"))
                    self.assertTrue(callable(module.ADAPTER))


if __name__ == "__main__":
    unittest.main()

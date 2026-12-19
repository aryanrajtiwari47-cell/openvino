# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import unittest

import numpy as np
import openvino as ov
from openvino import Layout, opset13 as ops

from openvino.tools.ovc.moc_frontend.preprocessing import apply_preprocessing


class TestApplyPreprocessingLayout(unittest.TestCase):
    def test_clearing_guessed_layout_preserves_other_inputs_layout(self):
        p1 = ops.parameter([1, 3, 8, 8], np.float32, name="input1")
        p2 = ops.parameter([1, 3, 8, 8], np.float32, name="input2")
        model = ov.Model([ops.add(p1, p2)], [p1, p2])

        argv = argparse.Namespace(layout_values={
            "input1": {"source_layout": "?C??", "target_layout": None, "source_guessed": True},
            "input2": {"source_layout": "NCHW", "target_layout": None},
        })

        apply_preprocessing(model, argv)

        self.assertEqual(model.get_parameters()[0].layout, Layout())
        self.assertEqual(model.get_parameters()[1].layout, Layout("NCHW"))

    def test_clearing_guessed_layout_multiple_inputs(self):
        p1 = ops.parameter([1, 3, 8, 8], np.float32, name="input1")
        p2 = ops.parameter([1, 3, 8, 8], np.float32, name="input2")
        p3 = ops.parameter([1, 8, 8, 3], np.float32, name="input3")
        out = ops.add(ops.add(p1, p2), ops.transpose(p3, ops.constant([0, 3, 1, 2], np.int64)))
        model = ov.Model([out], [p1, p2, p3])

        argv = argparse.Namespace(layout_values={
            "input1": {"source_layout": "NCHW", "target_layout": None},
            "input2": {"source_layout": "?C??", "target_layout": None, "source_guessed": True},
            "input3": {"source_layout": "NHWC", "target_layout": None},
        })

        apply_preprocessing(model, argv)

        self.assertEqual(model.get_parameters()[0].layout, Layout("NCHW"))
        self.assertEqual(model.get_parameters()[1].layout, Layout())
        self.assertEqual(model.get_parameters()[2].layout, Layout("NHWC"))

    def test_guessed_layout_with_target_layout_is_not_cleared(self):
        p1 = ops.parameter([1, 3, 8, 8], np.float32, name="input1")
        p2 = ops.parameter([1, 3, 8, 8], np.float32, name="input2")
        model = ov.Model([ops.add(p1, p2)], [p1, p2])

        argv = argparse.Namespace(layout_values={
            "input1": {"source_layout": "NCHW", "target_layout": "NHWC", "source_guessed": True},
            "input2": {"source_layout": "NCHW", "target_layout": None},
        })

        apply_preprocessing(model, argv)

        self.assertEqual(model.get_parameters()[0].layout, Layout("NHWC"))
        self.assertEqual(model.get_parameters()[1].layout, Layout("NCHW"))

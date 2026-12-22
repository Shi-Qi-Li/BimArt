import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from quant_eval import vlm_eval


def response(score):
    evidence = "Both hands are hidden." if score is None else "The gold wrist jumps near the end."
    return json.dumps({"overall_score": score, "evidence": evidence})


class VlmEvaluationTest(unittest.TestCase):
    def test_all_frames_and_original_timestamps_reach_the_processor(self):
        processor = Mock()
        processor.video_processor.temporal_patch_size = 2
        processor.return_value = {"video_grid_thw": np.array([[32, 4, 4]]), "input_ids": np.zeros((1, 80))}
        frames = np.arange(64, dtype=np.uint8).reshape(64, 1, 1, 1)
        with patch.object(vlm_eval, "decode_video", return_value=frames):
            vlm_eval.prepare_inputs(processor, "motion.mp4", "Judge the motion")
            kwargs = processor.call_args.kwargs
            self.assertIs(kwargs["do_sample_frames"], False)
            self.assertIs(kwargs["videos"][0], frames)
            self.assertEqual(kwargs["video_metadata"], [
                {"fps": 30, "total_num_frames": 64, "frames_indices": list(range(64))}
            ])
            processor.return_value["video_grid_thw"][0, 0] = 2
            with self.assertRaisesRegex(ValueError, "temporal groups"):
                vlm_eval.prepare_inputs(processor, "motion.mp4", "Judge the motion")

    def test_low_frame_rate_is_rejected_before_decoding(self):
        probe = json.dumps({"streams": [{"avg_frame_rate": "2/1"}]})
        with patch.object(vlm_eval.subprocess, "check_output", return_value=probe):
            with self.assertRaisesRegex(ValueError, "30 fps"):
                vlm_eval.decode_video("low.mp4")

    def test_one_overall_score_with_evidence(self):
        for value in [None, 1, 5]:
            self.assertEqual(vlm_eval.parse_rating(response(value))["overall_score"], value)
        for value in [True, 0, 6, 4.5, "3"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                vlm_eval.parse_rating(response(value))
        with self.assertRaises(ValueError):
            vlm_eval.parse_rating('{"overall_score": 3, "evidence": " "}')
        with self.assertRaises(ValueError):
            vlm_eval.parse_rating('{"overall_score": 3, "evidence": "Wrist jumps.", "contact": 2}')

    def test_resume_retries_failures_and_excludes_hidden_scores_from_means(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(videos=root, out=root, model="test", window=None,
                                   prompt=root / "prompt.txt", check=False, overwrite=False)
            args.prompt.write_text("First prompt")
            for run in (0, 1):
                (root / f"motion_batch0_run{run}.mp4").write_bytes(bytes([run]))
            with (
                patch.object(vlm_eval, "load_processor"),
                patch.object(vlm_eval, "prepare_inputs", return_value=({}, 64)),
                patch.object(vlm_eval, "load_model"),
                patch.object(vlm_eval, "generate", side_effect=[
                    response(None), "bad JSON", response(4), response(2), response(3),
                ]) as generate,
            ):
                with self.assertRaisesRegex(ValueError, "invalid responses"):
                    vlm_eval.evaluate(args)
                vlm_eval.evaluate(args)
                self.assertEqual(generate.call_count, 3)
                summary = json.loads((root / "summary.json").read_text())
                self.assertEqual(summary["failed"], {})
                self.assertEqual(summary["metrics"], {"mean_overall_score": 4, "count": 1, "unobservable": 1})
                self.assertEqual(summary["scores"], {"motion_batch0_run0.mp4": None, "motion_batch0_run1.mp4": 4})
                clip = json.loads((root / "scores" / "motion_batch0_run1.json").read_text())
                self.assertEqual(clip["overall_score"], 4)
                self.assertEqual(clip["evidence"], json.loads(response(4))["evidence"])
                self.assertNotIn("scores", clip)
                args.prompt.write_text("Revised prompt")
                vlm_eval.evaluate(args)
                self.assertEqual(generate.call_count, 5)
                summary = json.loads((root / "summary.json").read_text())
                self.assertEqual(summary["metrics"]["mean_overall_score"], 2.5)


if __name__ == "__main__":
    unittest.main()

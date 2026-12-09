#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "numpy==2.2.4",
#   "pillow==11.1.0",
#   "pyyaml==6.0.2",
# ]
# ///
"""Unit and smoke tests for `visual_gallery.py` and workflow YAML definitions."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

import visual_gallery as vg


def _write_test_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGBA").save(path)


def _patterned_rgba(width: int = 48, height: int = 32, shift: int = 0) -> np.ndarray:
    y, x = np.meshgrid(
        np.arange(height, dtype=np.int32),
        np.arange(width, dtype=np.int32),
        indexing="ij",
    )
    r = ((x * 5 + shift) % 256).astype(np.uint8)
    g = ((y * 7 + shift) % 256).astype(np.uint8)
    b = (((x + y) * 3) % 256).astype(np.uint8)
    a = np.full((height, width), 255, dtype=np.uint8)
    return np.stack([r, g, b, a], axis=-1)


class VisualGalleryTests(unittest.TestCase):
    def test_identical_images_have_zero_flip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "frame.png"
            _write_test_png(p, _patterned_rgba())
            _, premul, non_blank = vg.load_rgba_png(p)
            self.assertTrue(non_blank)
            metrics = vg.compare_images(premul, premul)
            self.assertEqual(metrics.flip_mean, 0.0)
            self.assertEqual(metrics.flip_p95, 0.0)
            self.assertEqual(metrics.flip_max, 0.0)
            self.assertEqual(metrics.max_block_flip_mean, 0.0)
            self.assertEqual(metrics.max_local_error, 0.0)

    def test_different_images_produce_positive_flip_and_heatmap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p_a = tmp_path / "a.png"
            p_b = tmp_path / "b.png"
            heat = tmp_path / "heat.png"
            _write_test_png(p_a, _patterned_rgba(shift=0))
            _write_test_png(p_b, _patterned_rgba(shift=64))
            _, premul_a, _ = vg.load_rgba_png(p_a)
            _, premul_b, _ = vg.load_rgba_png(p_b)
            metrics = vg.compare_images(premul_a, premul_b, heatmap_out=heat)
            self.assertGreater(metrics.flip_mean, 0.05)
            self.assertGreaterEqual(metrics.flip_p95, metrics.flip_mean)
            self.assertGreaterEqual(metrics.flip_max, metrics.flip_p95)
            self.assertGreater(metrics.max_local_error, 0.01)
            self.assertTrue(heat.is_file())
            with Image.open(heat) as hm:
                self.assertEqual(hm.size, (48, 32))
                self.assertEqual(hm.mode, "RGB")

    def test_blank_and_uniform_frames_do_not_fail_gallery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            transparent = tmp_path / "transparent.png"
            uniform = tmp_path / "uniform.png"
            _write_test_png(transparent, np.zeros((16, 16, 4), dtype=np.uint8))
            _write_test_png(uniform, np.full((16, 16, 4), 128, dtype=np.uint8))
            _, _, nb_trans = vg.load_rgba_png(transparent)
            _, _, nb_unif = vg.load_rgba_png(uniform)
            self.assertFalse(nb_trans)
            self.assertFalse(nb_unif)

            gpu_dir = tmp_path / "gpu"
            out_dir = tmp_path / "out"
            _write_test_png(gpu_dir / "suite/case_trans/light.png", np.zeros((16, 16, 4), dtype=np.uint8))
            _write_test_png(gpu_dir / "suite/case_unif/dark.png", np.full((16, 16, 4), 128, dtype=np.uint8))
            report = vg.evaluate_gallery(gpu_dir=gpu_dir, output_dir=out_dir)
            self.assertTrue(report["passed"])
            self.assertEqual(report["summary"]["stages"], 2)
            self.assertEqual(report["summary"]["passed"], 2)
            self.assertEqual(report["summary"]["failed"], 0)
            self.assertEqual(report["summary"]["blank"], 2)

    def test_end_to_end_gallery_report_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpu_dir = root / "in-gpu"
            cpu_dir = root / "in-cpu"
            base_dir = root / "in-base"
            out_dir = root / "gallery-out"
            summary_md = root / "summary.md"

            img = _patterned_rgba(32, 24, shift=0)
            _write_test_png(gpu_dir / "controls/button" / "primary" / "00_initial.png", img)
            _write_test_png(cpu_dir / "controls/button" / "primary" / "00_initial.png", img)
            _write_test_png(base_dir / "controls/button" / "primary" / "00_initial.png", img)

            report = vg.evaluate_gallery(
                gpu_dir=gpu_dir,
                cpu_dir=cpu_dir,
                baseline_dir=base_dir,
                output_dir=out_dir,
                require_baseline=True,
                repository="water-rs/hydrolysis-m3",
                commit_sha="deadbeef",
                summary_file=summary_md,
            )
            self.assertTrue(report["passed"])
            self.assertEqual(report["summary"]["suites"], 1)
            self.assertEqual(report["summary"]["cases"], 1)
            self.assertEqual(report["summary"]["stages"], 1)
            self.assertEqual(report["summary"]["passed"], 1)
            self.assertEqual(report["summary"]["failed"], 0)

            self.assertTrue((out_dir / "report.json").is_file())
            self.assertTrue((out_dir / "index.html").is_file())
            self.assertTrue(
                (out_dir / "diff-cpu/controls/button/primary/00_initial.png").is_file()
            )
            self.assertTrue(
                (out_dir / "diff-baseline/controls/button/primary/00_initial.png").is_file()
            )
            loaded = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["repository"], "water-rs/hydrolysis-m3")
            html = (out_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("water-rs/hydrolysis-m3", html)
            self.assertNotIn("/*__GALLERY_REPORT_JSON__*/", html)
            md = summary_md.read_text(encoding="utf-8")
            self.assertIn("Visual Conformance & Showcase Gallery — PASS", md)
            self.assertIn("`controls/button`", md)

    def test_gallery_report_json_with_coverage_and_blank_frames_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "report.json"
            summary_md = root / "summary.md"
            payload = {
                "schema_version": 1,
                "title": "WaterUI Catalog Gallery",
                "summary": {
                    "total_suites": 1,
                    "total_cases": 2,
                    "total_stages": 2,
                    "passed_stages": 2,
                    "failed_stages": 0,
                    "blank_stages": 2,
                    "worst_flip_mean": None,
                    "worst_block_flip_mean": None,
                    "worst_local_error": None,
                },
                "coverage": {
                    "summary": {
                        "total": 3,
                        "rendered": 1,
                        "failed": 0,
                        "no_case": 1,
                        "feature_disabled": 1,
                    },
                    "entries": [
                        {
                            "component": "button",
                            "kind": "parent",
                            "status": "rendered",
                            "cases": ["styles"],
                        },
                        {
                            "component": "slider",
                            "kind": "native",
                            "status": "no_case",
                        },
                        {
                            "component": "webview",
                            "kind": "native",
                            "status": "feature_disabled",
                        },
                    ],
                },
                "suites": [
                    {
                        "name": "catalog",
                        "cases": [
                            {
                                "name": "button-styles",
                                "appearance": "light",
                                "viewport_width": 375,
                                "viewport_height": 667,
                                "scale_factor": 2.0,
                                "stages": [
                                    {
                                        "name": "light",
                                        "image_path": "catalog/button-styles/light.png",
                                        "candidate_label": "Hydrolysis",
                                        "width": 750,
                                        "height": 1334,
                                        "blank": {
                                            "reason": "FullyTransparent",
                                            "non_transparent_ratio": 0.0,
                                            "max_channel_spread": 0,
                                        },
                                        "comparison": None,
                                        "passed": True,
                                        "failures": [],
                                    }
                                ],
                            },
                            {
                                "name": "spacer",
                                "appearance": "dark",
                                "viewport_width": 375,
                                "viewport_height": 667,
                                "scale_factor": 2.0,
                                "stages": [
                                    {
                                        "name": "dark",
                                        "image_path": "catalog/spacer/dark.png",
                                        "candidate_label": "Hydrolysis",
                                        "width": 750,
                                        "height": 1334,
                                        "blank": {
                                            "reason": {
                                                "UniformColor": {"rgba": [0, 0, 0, 255]}
                                            },
                                            "non_transparent_ratio": 1.0,
                                            "max_channel_spread": 0,
                                        },
                                        "comparison": None,
                                        "passed": True,
                                        "failures": [],
                                    }
                                ],
                            },
                        ],
                    }
                ],
            }
            report_path.write_text(json.dumps(payload), encoding="utf-8")

            exit_code = vg.main(
                [
                    "--report-json",
                    str(report_path),
                    "--flip-mean-max",
                    "0.01",
                    "--flip-p95-max",
                    "0.02",
                    "--summary-file",
                    str(summary_md),
                ]
            )
            self.assertEqual(exit_code, 0)
            md = summary_md.read_text(encoding="utf-8")
            self.assertIn("## WaterUI Catalog Gallery — PASS", md)
            self.assertIn("### Catalog Coverage", md)
            self.assertIn("**Total**: `3` | **Rendered**: `1` | **Failed**: `0` | **No Case**: `1` | **Feature Disabled**: `1`", md)
            self.assertIn("| `button` | `parent` | `rendered` | `styles` | — |", md)
            self.assertIn("| `slider` | `native` | `no_case` | — | — |", md)
            self.assertIn("| `webview` | `native` | `feature_disabled` | — | — |", md)

    def test_gallery_report_json_fails_on_coverage_failure_and_flip_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cov_fail_path = root / "cov-fail.json"
            cov_fail_summary = root / "cov-fail.md"
            cov_fail_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "title": "Catalog Failure",
                        "summary": {
                            "total_suites": 1,
                            "total_cases": 1,
                            "total_stages": 1,
                            "passed_stages": 1,
                            "failed_stages": 0,
                            "blank_stages": 0,
                            "worst_flip_mean": None,
                            "worst_block_flip_mean": None,
                            "worst_local_error": None,
                        },
                        "coverage": {
                            "summary": {
                                "total": 1,
                                "rendered": 0,
                                "failed": 1,
                                "no_case": 0,
                                "feature_disabled": 0,
                            },
                            "entries": [
                                {
                                    "component": "map",
                                    "kind": "native",
                                    "status": "failed",
                                    "cases": ["basic"],
                                    "failures": ["dark: timed out after 30s"],
                                }
                            ],
                        },
                        "suites": [
                            {
                                "name": "catalog",
                                "cases": [
                                    {
                                        "name": "basic",
                                        "appearance": "light",
                                        "viewport_width": 375,
                                        "viewport_height": 667,
                                        "scale_factor": 2.0,
                                        "stages": [
                                            {
                                                "name": "light",
                                                "image_path": "catalog/basic/light.png",
                                                "candidate_label": None,
                                                "width": 750,
                                                "height": 1334,
                                                "blank": {
                                                    "reason": None,
                                                    "non_transparent_ratio": 1.0,
                                                    "max_channel_spread": 255,
                                                },
                                                "comparison": None,
                                                "passed": True,
                                                "failures": [],
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()):
                exit_code = vg.main(
                    [
                        "--report-json",
                        str(cov_fail_path),
                        "--summary-file",
                        str(cov_fail_summary),
                    ]
                )
            self.assertEqual(exit_code, 1)
            self.assertIn("dark: timed out after 30s", cov_fail_summary.read_text(encoding="utf-8"))

            flip_fail_path = root / "flip-fail.json"
            flip_fail_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "title": "Parity Gallery",
                        "summary": {
                            "total_suites": 1,
                            "total_cases": 1,
                            "total_stages": 1,
                            "passed_stages": 1,
                            "failed_stages": 0,
                            "blank_stages": 0,
                            "worst_flip_mean": 0.08,
                            "worst_block_flip_mean": 0.12,
                            "worst_local_error": 0.25,
                        },
                        "suites": [
                            {
                                "name": "parity",
                                "cases": [
                                    {
                                        "name": "button",
                                        "appearance": "light",
                                        "viewport_width": 375,
                                        "viewport_height": 667,
                                        "scale_factor": 2.0,
                                        "stages": [
                                            {
                                                "name": "light",
                                                "image_path": "parity/button/light.png",
                                                "candidate_label": "Hydrolysis",
                                                "width": 750,
                                                "height": 1334,
                                                "blank": {
                                                    "reason": None,
                                                    "non_transparent_ratio": 1.0,
                                                    "max_channel_spread": 255,
                                                },
                                                "comparison": {
                                                    "reference_path": "parity/button/light__ref.png",
                                                    "reference_label": "Apple",
                                                    "heatmap_path": "parity/button/light__heat.png",
                                                    "metrics": {
                                                        "flip_mean": 0.08,
                                                        "flip_p95": 0.15,
                                                        "flip_max": 0.40,
                                                        "max_block_flip_mean": 0.12,
                                                        "max_local_error": 0.25,
                                                    },
                                                },
                                                "passed": True,
                                                "failures": [],
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()):
                exit_code = vg.main(
                    [
                        "--report-json",
                        str(flip_fail_path),
                        "--flip-mean-max",
                        "0.04",
                        "--flip-p95-max",
                        "0.20",
                    ]
                )
            self.assertEqual(exit_code, 1)
            self.assertEqual(
                vg.main(
                    [
                        "--report-json",
                        str(flip_fail_path),
                        "--flip-mean-max",
                        "0.10",
                        "--flip-p95-max",
                        "0.20",
                    ]
                ),
                0,
            )

    def test_gallery_report_json_empty_respects_allow_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "empty.json"
            report_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "title": "Empty Gallery",
                        "summary": {
                            "total_suites": 0,
                            "total_cases": 0,
                            "total_stages": 0,
                            "passed_stages": 0,
                            "failed_stages": 0,
                            "blank_stages": 0,
                            "worst_flip_mean": None,
                            "worst_block_flip_mean": None,
                            "worst_local_error": None,
                        },
                        "suites": [],
                    }
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(vg.main(["--report-json", str(report_path)]), 1)
            self.assertEqual(
                vg.main(["--report-json", str(report_path), "--allow-empty"]), 0
            )

    def test_workflow_yaml_files_are_valid(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        wf_dir = repo_root / ".github" / "workflows"
        visual_wf = wf_dir / "visual-gallery.yml"
        self.assertTrue(visual_wf.is_file(), f"missing {visual_wf}")
        for yml_path in sorted(wf_dir.glob("*.yml")):
            text = yml_path.read_text(encoding="utf-8")
            self.assertNotIn("apt-get", text, f"{yml_path} must not invoke apt-get")
            parsed = yaml.safe_load(text)
            self.assertIsInstance(parsed, dict)
            self.assertIn("jobs", parsed)

        visual_text = visual_wf.read_text(encoding="utf-8")
        self.assertIn(
            "water-rs/.github/.github/actions/setup-linux-deps@main",
            visual_text,
        )
        self.assertIn("water preview --all", visual_text)
        self.assertIn("--report-json", visual_text)
        for runner_label in ("ubuntu-latest", "macos-latest", "windows-latest"):
            self.assertIn(runner_label, visual_text)

        visual_parsed = yaml.safe_load(visual_text)
        on_block = visual_parsed.get("on") or visual_parsed.get(True)
        wf_inputs = on_block["workflow_call"]["inputs"]
        for expected_input in (
            "backend",
            "platform",
            "runs-on",
            "theme",
            "reference",
            "path",
            "working-directory",
            "frame",
            "scale",
            "flip-mean-max",
            "flip-p95-max",
            "allow-empty",
            "artifact-name",
            "retention-days",
            "water-version",
            "water-artifact",
            "water-path",
        ):
            self.assertIn(expected_input, wf_inputs, f"missing input: {expected_input}")

        gallery_steps = visual_parsed["jobs"]["gallery"]["steps"]
        setup_linux_steps = [
            step
            for step in gallery_steps
            if step.get("uses") == "water-rs/.github/.github/actions/setup-linux-deps@main"
        ]
        self.assertEqual(len(setup_linux_steps), 1)
        self.assertEqual(setup_linux_steps[0]["with"]["profile"], "desktop")
        self.assertIn("libclang", setup_linux_steps[0]["with"]["extra"])

        stow_steps = [
            step for step in gallery_steps if step.get("uses") == "water-rs/stow@main"
        ]
        self.assertEqual(len(stow_steps), 1)

        self.assertGreaterEqual(visual_parsed["jobs"]["gallery"]["timeout-minutes"], 75)

        cache_steps = [
            step
            for step in gallery_steps
            if step.get("id") == "cache-water-cli"
            and step.get("uses") == "actions/cache/restore@v4"
        ]
        self.assertEqual(len(cache_steps), 1)
        self.assertEqual(cache_steps[0]["with"]["path"], "${{ runner.temp }}/water-cli")
        self.assertIn(
            "water-cli-${{ runner.os }}-${{ runner.arch }}-${{ steps.waterui-main.outputs.sha }}",
            cache_steps[0]["with"]["key"],
        )

        save_cache_steps = [
            step
            for step in gallery_steps
            if step.get("uses") == "actions/cache/save@v4"
            and step.get("with", {}).get("path") == "${{ runner.temp }}/water-cli"
        ]
        self.assertEqual(len(save_cache_steps), 1)
        self.assertEqual(save_cache_steps[0]["with"]["key"], cache_steps[0]["with"]["key"])

        sha_steps = [
            step for step in gallery_steps if step.get("id") == "waterui-main"
        ]
        self.assertEqual(len(sha_steps), 1)
        self.assertIn(
            "git ls-remote https://github.com/water-rs/waterui.git refs/heads/main",
            sha_steps[0].get("run", ""),
        )

        source_build_steps = [
            step for step in gallery_steps if "cargo install" in step.get("run", "")
        ]
        self.assertEqual(len(source_build_steps), 2)
        self.assertIn("inputs.water-path != ''", source_build_steps[0].get("if", ""))
        self.assertIn("inputs.water-path == ''", source_build_steps[1].get("if", ""))
        self.assertIn(
            "https://github.com/water-rs/waterui.git",
            source_build_steps[1].get("run", ""),
        )
        self.assertIn("VCToolsInstallDir", visual_text)
        self.assertIn("LIBGL_ALWAYS_SOFTWARE=1", visual_text)
        self.assertIn("GALLIUM_DRIVER=llvmpipe", visual_text)

    def test_setup_linux_deps_action_and_flake_are_valid(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        flake_text = (repo_root / "flake.nix").read_text(encoding="utf-8")
        self.assertIn("GTK_NIX_XDG_DATA_DIRS", flake_text)
        self.assertIn("gsettings-desktop-schemas", flake_text)
        flake_lock = json.loads((repo_root / "flake.lock").read_text(encoding="utf-8"))
        self.assertEqual(flake_lock.get("root"), "root")

        action_path = repo_root / ".github" / "actions" / "setup-linux-deps" / "action.yml"
        self.assertTrue(action_path.is_file(), f"missing {action_path}")
        action_text = action_path.read_text(encoding="utf-8")
        self.assertNotIn("apt-get", action_text)
        for expected_var in (
            "WATER_HYDROLYSIS_FORCE_SOFTWARE_GPU_ADAPTER",
            "__EGL_VENDOR_LIBRARY_DIRS",
            "LIBGL_DRIVERS_PATH",
            "XDG_DATA_DIRS",
        ):
            self.assertIn(expected_var, action_text)
        parsed = yaml.safe_load(action_text)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed.get("runs", {}).get("using"), "composite")
        inputs = parsed.get("inputs", {})
        for key in ("profile", "gpu", "runtime-fonts", "extra"):
            self.assertIn(key, inputs, f"missing setup-linux-deps input: {key}")


if __name__ == "__main__":
    unittest.main()

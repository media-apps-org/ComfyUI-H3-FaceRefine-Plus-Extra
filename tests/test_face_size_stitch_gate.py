from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]

# Minimal ComfyUI stubs allow exercising the CPU compositing path outside ComfyUI.
fake_nested = types.ModuleType("comfy.nested_tensor")
fake_nested.NestedTensor = type("NestedTensor", (), {})
fake_comfy = types.ModuleType("comfy")
fake_comfy.__path__ = []
fake_comfy.nested_tensor = fake_nested
fake_paths = types.ModuleType("folder_paths")
fake_paths.models_dir = "models"
fake_paths.get_filename_list = lambda _key: []
fake_paths.get_full_path = lambda *_args: None
fake_mm = types.ModuleType("comfy.model_management")
fake_mm.get_torch_device = lambda: torch.device("cpu")
fake_mm.throw_exception_if_processing_interrupted = lambda: None
sys.modules.setdefault("comfy", fake_comfy)
sys.modules.setdefault("comfy.nested_tensor", fake_nested)
sys.modules.setdefault("folder_paths", fake_paths)
sys.modules.setdefault("comfy.model_management", fake_mm)

SPEC = importlib.util.spec_from_file_location(
    "h3_face_stitch_size_gate_test", ROOT / "nodes.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _inputs():
    base = torch.zeros((3, 16, 16, 3), dtype=torch.float32)
    refined = torch.ones_like(base)
    transform = {
        "boxes": [(0.0, 0.0, 16.0, 16.0)] * 3,
        "canvas": (16, 16),
        "src_size": (16, 16),
        "crop_factor": 2.0,
        "face_height_px": [2.0, 4.0, 6.0],
        "face_rect": [(4.0, 4.0, 8.0, 8.0)] * 3,
        "weights": [1.0, 0.5, 1.0],
        "detected": [True, True, True],
    }
    return base, refined, transform


def _run(mode, lower=3.0, upper=5.0):
    base, refined, transform = _inputs()
    transform["stitch_policy"] = {
        "face_size_gate": mode,
        "full_stitch_below_px": lower,
        "skip_stitch_above_px": upper,
    }
    return MODULE.H3FaceStitch().run(
        base_images=base,
        refined_crops=refined,
        transform=transform,
        paste_region="full_crop",
        mask_dilation=0,
        feather=0,
        colour_match=0.0,
        blend=1.0,
        undetected_frames="fade_out",
        feather_scales_with_crop=True,
    )[0]


def test_face_size_gate_disabled_preserves_legacy_compositing_weights():
    base, refined, transform = _inputs()
    output, = MODULE.H3FaceStitch().run(
        base_images=base,
        refined_crops=refined,
        transform=transform,
        paste_region="full_crop",
        mask_dilation=0,
        feather=0,
        colour_match=0.0,
        blend=1.0,
        undetected_frames="fade_out",
        feather_scales_with_crop=True,
    )
    assert torch.allclose(output[0], torch.ones_like(output[0]))
    assert torch.allclose(output[1], torch.full_like(output[1], 0.5))
    assert torch.allclose(output[2], torch.ones_like(output[2]))


def test_skip_large_faces_preserves_original_pixels_at_upper_threshold():
    output = _run("skip_large_faces", lower=3.0, upper=5.0)
    # Face heights [2, 4, 6]: the first two are composited, the last is untouched.
    assert torch.allclose(output[0], torch.ones_like(output[0]))
    assert torch.allclose(output[1], torch.full_like(output[1], 0.5))
    assert torch.count_nonzero(output[2]) == 0


def test_fade_large_faces_smoothly_multiplies_existing_detection_weights():
    output = _run("fade_large_faces", lower=2.0, upper=6.0)
    # Smoothstep gate weights are [1.0, 0.5, 0.0]; tracker weights are [1,.5,1].
    assert torch.allclose(output[0], torch.ones_like(output[0]))
    assert torch.allclose(output[1], torch.full_like(output[1], 0.25))
    assert torch.count_nonzero(output[2]) == 0


def test_gate_uses_explicit_face_height_when_crop_box_is_frame_clamped():
    base, refined, transform = _inputs()
    # Crop box height / crop_factor would be 4px, but the tracker's explicit
    # face height is 6px. Explicit face measurement must take precedence.
    transform["boxes"][2] = (0.0, 0.0, 16.0, 8.0)
    transform["face_height_px"][2] = 6.0
    transform["stitch_policy"] = {
        "face_size_gate": "skip_large_faces",
        "skip_stitch_above_px": 5.0,
    }
    output, = MODULE.H3FaceStitch().run(
        base_images=base, refined_crops=refined, transform=transform,
        paste_region="full_crop", mask_dilation=0, feather=0,
        colour_match=0.0, blend=1.0, feather_scales_with_crop=True,
    )
    assert torch.count_nonzero(output[2]) == 0


def test_legacy_transform_falls_back_to_crop_factor_for_face_height():
    base, refined, transform = _inputs()
    transform.pop("face_height_px")
    transform["stitch_policy"] = {
        "face_size_gate": "skip_large_faces",
        "skip_stitch_above_px": 3.0,
    }
    output, = MODULE.H3FaceStitch().run(
        base_images=base, refined_crops=refined, transform=transform,
        paste_region="full_crop", mask_dilation=0, feather=0,
        colour_match=0.0, blend=1.0, feather_scales_with_crop=True,
    )
    # Legacy estimated heights are 4px, so all frames are skipped.
    assert torch.count_nonzero(output) == 0


@pytest.mark.parametrize(
    ("lower", "upper"),
    [(10.0, 10.0), (20.0, 10.0), (0.0, 10.0), (float("nan"), 20.0)],
)
def test_size_gate_rejects_invalid_thresholds(lower, upper):
    base, refined, transform = _inputs()
    transform["stitch_policy"] = {
        "face_size_gate": "fade_large_faces",
        "full_stitch_below_px": lower,
        "skip_stitch_above_px": upper,
    }
    with pytest.raises(ValueError, match="0 < full_stitch_below_px"):
        MODULE.H3FaceStitch().run(
            base_images=base, refined_crops=refined, transform=transform,
            paste_region="full_crop", mask_dilation=0, feather=0,
            colour_match=0.0, blend=1.0,
        )


def test_size_gate_rejects_misaligned_face_height_timeline():
    base, refined, transform = _inputs()
    transform["face_height_px"] = [4.0]
    transform["stitch_policy"] = {
        "face_size_gate": "fade_large_faces",
        "full_stitch_below_px": 3.0,
        "skip_stitch_above_px": 5.0,
    }
    with pytest.raises(ValueError, match="shorter than the crop-box timeline"):
        MODULE.H3FaceStitch().run(
            base_images=base, refined_crops=refined, transform=transform,
            paste_region="full_crop", mask_dilation=0, feather=0,
            colour_match=0.0, blend=1.0,
        )



def test_stitch_completion_logs_applied_ranges_and_source_face_heights(capsys):
    base, refined, transform = _inputs()
    transform["stitch_policy"] = {
        "face_size_gate": "skip_large_faces",
        "skip_stitch_above_px": 5.0,
    }

    MODULE.H3FaceStitch().run(
        base_images=base,
        refined_crops=refined,
        transform=transform,
        paste_region="full_crop",
        mask_dilation=0,
        feather=0,
        colour_match=0.0,
        blend=1.0,
        feather_scales_with_crop=True,
    )

    output = capsys.readouterr().out
    assert "stitch complete: 2/3 frames" in output
    assert "stitch applied: frames 1-2" in output
    assert "1:2.0px" in output
    assert "2:4.0px" in output
    assert "stitch skipped (zero composite weight): frames 3-3" in output
    assert "3:6.0px" in output


def test_face_size_gate_widgets_are_optional_for_workflow_compatibility():
    inputs = MODULE.H3FaceStitch.INPUT_TYPES()
    assert "face_size_gate" not in inputs["required"]
    assert "full_stitch_below_px" not in inputs["required"]
    assert "skip_stitch_above_px" not in inputs["required"]
    assert inputs["optional"]["face_size_gate"][1]["default"] == "disabled"
    assert inputs["optional"]["full_stitch_below_px"][1]["default"] == 60.0
    assert inputs["optional"]["skip_stitch_above_px"][1]["default"] == 80.0


# The Continuum runtime replaces the standalone stitch node with this residual-only
# implementation. Exercise the registered implementation as well as the base node.
RESIDUAL_SPEC = importlib.util.spec_from_file_location(
    "h3_face_refine_quality_fixes_v2_gate_test", ROOT / "quality_fixes_v2.py"
)
assert RESIDUAL_SPEC is not None and RESIDUAL_SPEC.loader is not None
RESIDUAL_MODULE = importlib.util.module_from_spec(RESIDUAL_SPEC)
sys.modules[RESIDUAL_SPEC.name] = RESIDUAL_MODULE
RESIDUAL_SPEC.loader.exec_module(RESIDUAL_MODULE)
RESIDUAL_STITCH = RESIDUAL_MODULE.build_residual_stitch(MODULE.H3FaceStitch)


def _run_residual(mode="skip_large_faces", lower=3.0, upper=5.0):
    base, refined, transform = _inputs()
    transform["stitch_policy"] = {
        "face_size_gate": mode,
        "full_stitch_below_px": lower,
        "skip_stitch_above_px": upper,
    }
    result = RESIDUAL_STITCH().run(
        base_images=base,
        refined_crops=refined,
        transform=transform,
        paste_region="full_crop",
        mask_dilation=0,
        feather=0,
        colour_match=0.0,
        blend=1.0,
        undetected_frames="fade_out",
        feather_scales_with_crop=True,
    )
    return base, result[0]


def test_continuum_residual_skip_large_faces_preserves_original_pixels():
    base, output = _run_residual("skip_large_faces", lower=3.0, upper=5.0)
    assert torch.allclose(output[0], torch.ones_like(output[0]))
    assert torch.allclose(output[1], torch.full_like(output[1], 0.5))
    assert torch.equal(output[2], base[2])


def test_continuum_residual_fade_gate_multiplies_existing_detection_weights():
    base, output = _run_residual("fade_large_faces", lower=2.0, upper=6.0)
    assert torch.allclose(output[0], torch.ones_like(output[0]))
    assert torch.allclose(output[1], torch.full_like(output[1], 0.25))
    assert torch.equal(output[2], base[2])


def test_continuum_residual_skips_warp_for_zero_weight_frames(monkeypatch):
    base, refined, transform = _inputs()
    transform["stitch_policy"] = {
        "face_size_gate": "skip_large_faces",
        "skip_stitch_above_px": 5.0,
    }
    visited = []
    original = RESIDUAL_MODULE._crop_grid

    def record_crop_grid(boxes, start, stop, **kwargs):
        visited.append((start, stop))
        return original(boxes, start, stop, **kwargs)

    monkeypatch.setattr(RESIDUAL_MODULE, "_crop_grid", record_crop_grid)
    RESIDUAL_STITCH().run(
        base_images=base,
        refined_crops=refined,
        transform=transform,
        paste_region="full_crop",
        mask_dilation=0,
        feather=0,
        colour_match=0.0,
        blend=1.0,
        undetected_frames="fade_out",
        feather_scales_with_crop=True,
    )
    assert visited == [(0, 2)]


def test_continuum_residual_logs_applied_and_skipped_frame_ranges(capsys):
    _run_residual("skip_large_faces", lower=3.0, upper=5.0)
    output = capsys.readouterr().out
    assert "residual stitch complete: 2/3 frames" in output
    assert "residual stitch applied: frames 1-2" in output
    assert "1:2.0px" in output
    assert "2:4.0px" in output
    assert "residual stitch skipped (zero composite weight): frames 3-3" in output
    assert "3:6.0px" in output


def test_continuum_residual_gate_rejects_invalid_thresholds():
    base, refined, transform = _inputs()
    transform["stitch_policy"] = {
        "face_size_gate": "fade_large_faces",
        "full_stitch_below_px": 5.0,
        "skip_stitch_above_px": 5.0,
    }
    with pytest.raises(ValueError, match="0 < full_stitch_below_px"):
        RESIDUAL_STITCH().run(
            base_images=base,
            refined_crops=refined,
            transform=transform,
            paste_region="full_crop",
            mask_dilation=0,
            feather=0,
            colour_match=0.0,
            blend=1.0,
        )

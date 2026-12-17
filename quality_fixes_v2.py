"""Residual-only stitch-back and Continuum runtime guidance for H3 FaceRefine.

Sampler 2 emits source-looking crops whose only difference from the tracked
source crop is ``decoded_refined - decoded_clean``. Stitch Back therefore must
transfer only that residual onto the untouched full-resolution source frame.

Important invariants:

* there is no magnification hard gate: downscaled crops are allowed to contribute
  a learned correction without replacing the higher-resolution source baseline;
* a zero sampler-2 correction is an exact no-op after stitch;
* the moving crop boundary carries zero correction outside its mask, so it cannot
  reveal synthetic black or an absolute resized-patch rectangle;
* colour_match removes only residual per-channel DC bias; it never rescales and
  repastes the absolute crop;
* 512x512 is the validated Continuum baseline. Larger canvases remain an explicit
  quality/performance A/B option, not a required fix for sub-1x crop magnification.
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


CONTINUUM_CANVAS_BASELINE = 512


if __package__:
    from . import quality_fixes as _q1
else:
    _path = Path(__file__).with_name("quality_fixes.py")
    _spec = importlib.util.spec_from_file_location("h3_face_refine_quality_fixes_v1", _path)
    if _spec is None or _spec.loader is None:
        raise ImportError("could not load sibling quality_fixes.py")
    _q1 = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _q1
    _spec.loader.exec_module(_q1)


def _crop_grid(
    boxes,
    start: int,
    stop: int,
    *,
    width: int,
    height: int,
    crop_w: int,
    crop_h: int,
    device,
):
    """Exact batched equivalent of nodes._affine_crop for align_corners=False."""

    n = stop - start
    theta = torch.empty((n, 2, 3), dtype=torch.float32, device=device)
    for row, index in enumerate(range(start, stop)):
        x, y, bw, bh = (float(v) for v in boxes[index])
        theta[row, 0, 0] = bw / float(width)
        theta[row, 0, 1] = 0.0
        theta[row, 0, 2] = (2.0 * x + bw) / float(width) - 1.0
        theta[row, 1, 0] = 0.0
        theta[row, 1, 1] = bh / float(height)
        theta[row, 1, 2] = (2.0 * y + bh) / float(height) - 1.0
    return F.affine_grid(theta, (n, 3, int(crop_h), int(crop_w)), align_corners=False)


def _warp_grid(boxes, start: int, stop: int, *, width: int, height: int, device):
    """Exact inverse of :func:`_crop_grid` for align_corners=False."""

    n = stop - start
    theta = torch.empty((n, 2, 3), dtype=torch.float32, device=device)
    for row, index in enumerate(range(start, stop)):
        x, y, bw, bh = (float(v) for v in boxes[index])
        theta[row, 0, 0] = float(width) / bw
        theta[row, 0, 1] = 0.0
        theta[row, 0, 2] = (float(width) - 2.0 * x) / bw - 1.0
        theta[row, 1, 0] = 0.0
        theta[row, 1, 1] = float(height) / bh
        theta[row, 1, 2] = (float(height) - 2.0 * y) / bh - 1.0
    return F.affine_grid(theta, (n, 3, int(height), int(width)), align_corners=False)


def _remove_residual_bias(delta: torch.Tensor, mask: torch.Tensor, amount: float) -> torch.Tensor:
    """Remove patch-wide residual colour/tone bias without touching absolute source pixels."""

    amount = float(amount)
    if amount <= 0.0:
        return delta
    weight = mask.clamp(0, 1)
    wsum = weight.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    mean = (delta * weight).sum(dim=(2, 3), keepdim=True) / wsum
    return delta - mean * amount


def _debug_mask_stats(mask: torch.Tensor, threshold: float = 0.05):
    """Return thresholded mask bbox, centroid and active-pixel fraction."""
    values = mask.detach().float().cpu()
    active = values > threshold
    ys, xs = torch.where(active)
    if xs.numel() == 0:
        return {"bbox": None, "center": None, "fraction": 0.0,
                "max": float(values.max().item()) if values.numel() else 0.0}
    return {
        "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
        "center": (round(float(xs.float().mean()), 2),
                   round(float(ys.float().mean()), 2)),
        "fraction": round(float(active.float().mean()), 6),
        "max": round(float(values.max().item()), 4),
    }


def _make_stitch_debug_frame(
    base_frame: torch.Tensor,
    applied_mask: torch.Tensor,
    crop_box,
    face_rect_canvas,
    canvas_size,
    frame_index: int,
) -> torch.Tensor:
    """Render source-space crop/face geometry and the effective stitch mask.

    Inputs are a ComfyUI IMAGE frame [H,W,C] and the actual post-warp mask
    [H,W]. The function is intentionally CPU/PIL-only and is called only when
    the optional diagnostic output is enabled.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    frame = (base_frame[..., :3].detach().float().clamp(0, 1).cpu().numpy() * 255.0)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    height, width = frame.shape[:2]
    image = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")

    # Tint pixels according to the exact mask applied to the residual at stitch.
    mask = applied_mask.detach().float().clamp(0, 1).cpu().numpy()
    if mask.shape != (height, width):
        mask = np.asarray(
            Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8)).resize(
                (width, height), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[..., 0] = 255  # magenta
    overlay[..., 2] = 255
    overlay[..., 3] = np.clip(mask * 105.0, 0, 105).astype(np.uint8)
    image = Image.alpha_composite(image.convert("RGBA"), Image.fromarray(overlay, "RGBA"))
    draw = ImageDraw.Draw(image, "RGBA")

    x, y, box_w, box_h = (float(v) for v in crop_box)
    crop_rect = (x, y, x + box_w, y + box_h)
    draw.rectangle(crop_rect, outline=(255, 220, 0, 255), width=2)  # yellow crop

    crop_cx, crop_cy = x + box_w / 2.0, y + box_h / 2.0
    _draw_cross(draw, crop_cx, crop_cy, color=(255, 145, 0, 255), radius=9, width=3)

    face_source = None
    if face_rect_canvas is not None and len(face_rect_canvas) == 4:
        fx, fy, fw, fh = (float(v) for v in face_rect_canvas)
        canvas_w, canvas_h = (float(v) for v in canvas_size)
        if canvas_w > 0 and canvas_h > 0:
            # Convert canvas-relative face-box coordinates into source-frame coordinates.
            face_x0 = x + fx * box_w / canvas_w
            face_y0 = y + fy * box_h / canvas_h
            face_x1 = x + (fx + fw) * box_w / canvas_w
            face_y1 = y + (fy + fh) * box_h / canvas_h
            draw.rectangle((face_x0, face_y0, face_x1, face_y1),
                           outline=(40, 255, 90, 255), width=3)  # green face box
            face_cx, face_cy = (face_x0 + face_x1) / 2.0, (face_y0 + face_y1) / 2.0
            _draw_cross(draw, face_cx, face_cy, color=(40, 255, 90, 255), radius=10, width=3)
            dx, dy = face_cx - crop_cx, face_cy - crop_cy
            label = f"f{frame_index}  face-center offset: dx={dx:+.1f}px dy={dy:+.1f}px"
        else:
            label = f"frame {frame_index}  face geometry unavailable"
    else:
        label = f"frame {frame_index}  face geometry unavailable"

    # Readable background for the diagnostic text.
    draw.rectangle((6, 6, min(width - 6, 510), 30), fill=(0, 0, 0, 185))
    draw.text((12, 11), label, fill=(255, 255, 255, 255))

    result = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(result).to(device=base_frame.device, dtype=base_frame.dtype)


def _draw_cross(draw, cx, cy, *, color, radius=8, width=2):
    """Draw a centre marker using rounded source-space coordinates."""
    cx, cy = int(round(float(cx))), int(round(float(cy)))
    draw.line((cx - radius, cy, cx + radius, cy), fill=color, width=width)
    draw.line((cx, cy - radius, cx, cy + radius), fill=color, width=width)


def _guidance_transform(value):
    """Soft-normalize the same singleton-list contract as Continuum's INPUT_IS_LIST node."""

    while isinstance(value, list):
        if len(value) != 1:
            return None
        value = value[0]
    return value if isinstance(value, Mapping) else None


def continuum_canvas_guidance(transform) -> str:
    """Return Continuum-specific canvas guidance from a tracker transform.

    The tracker is also used by the original standalone absolute-paste workflow, where
    sub-1x crop magnification really can mean replacing source detail with a lower-resolution
    reconstruction. Continuum's residual stitch has a different contract: the untouched
    full-resolution frame remains the baseline and only the learned residual is transferred.
    Therefore sub-1x magnification is informational on the Continuum path, not a reason to
    grow the canvas until it matches the largest crop.

    ``H3ContinuumFaceRefine`` declares ``INPUT_IS_LIST = True``. The outer guidance
    wrapper therefore sees ``transform`` as a singleton list before the production refine
    implementation calls its strict ``_single`` normalizer. Diagnostics must understand
    that same shape without modifying the value delegated downstream.
    """

    transform = _guidance_transform(transform)
    if transform is None:
        return (
            "Continuum canvas guidance unavailable: H3FACEXFORM must resolve to exactly "
            "one transform mapping"
        )

    canvas = transform.get("canvas")
    boxes = transform.get("boxes")
    if not isinstance(canvas, (tuple, list)) or len(canvas) != 2:
        return "Continuum canvas guidance unavailable: H3FACEXFORM is missing canvas geometry"

    width, height = int(canvas[0]), int(canvas[1])
    baseline = int(CONTINUUM_CANVAS_BASELINE)
    area_ratio = (width * height) / float(baseline * baseline)

    n_down = 0
    total = 0
    if isinstance(boxes, (list, tuple)):
        total = len(boxes)
        for box in boxes:
            try:
                crop_h = float(box[3])
            except (TypeError, ValueError, IndexError):
                continue
            if crop_h > 0.0 and height / crop_h < 1.0:
                n_down += 1

    down_text = (
        f"; {n_down}/{total} crop frame(s) are sub-1x"
        if total
        else ""
    )

    if width == baseline and height == baseline:
        return (
            f"Continuum canvas: {baseline}x{baseline} validated baseline{down_text}. "
            "Sub-1x crops are allowed here because residual stitch preserves the untouched "
            "full-resolution source; do not raise the canvas just to eliminate that statistic."
        )

    return (
        f"Continuum canvas: {width}x{height} uses ~{area_ratio:.2f}x the spatial token area "
        f"of {baseline}x{baseline}{down_text}. {baseline}x{baseline} is the validated baseline; "
        "use a larger canvas only when direct visual A/B testing shows a worthwhile refinement "
        "benefit, not merely to make magnification >= 1.0x."
    )


def build_continuum_canvas_guidance(base_class):
    class H3ContinuumFaceRefineGuided(base_class):
        def refine(self, crops, transform, *args, **kwargs):
            print(f"[H3FaceRefine] {continuum_canvas_guidance(transform)}")
            return super().refine(crops, transform, *args, **kwargs)

    H3ContinuumFaceRefineGuided.__name__ = base_class.__name__
    H3ContinuumFaceRefineGuided.__qualname__ = base_class.__qualname__
    H3ContinuumFaceRefineGuided._h3_continuum_canvas_guidance_v2 = True
    return H3ContinuumFaceRefineGuided



def _residual_stitch_weights(transform, boxes, frames: int, blend: float):
    """Build effective per-frame opacity and source-frame face heights."""
    policy = transform.get("stitch_policy", {})
    if policy is None:
        policy = {}
    if not isinstance(policy, Mapping):
        raise TypeError("H3FaceStitch transform.stitch_policy must be a mapping")
    mode = policy.get("face_size_gate", "disabled")
    if mode not in {"disabled", "skip_large_faces", "fade_large_faces"}:
        raise ValueError(f"Unsupported face_size_gate: {mode!r}")
    raw_heights = transform.get("face_height_px")
    if raw_heights is not None:
        if not isinstance(raw_heights, (list, tuple)) or len(raw_heights) < frames:
            raise ValueError("transform.face_height_px is shorter than the residual stitch timeline.")
        heights = [float(value) for value in raw_heights[:frames]]
    else:
        crop_factor = float(transform.get("crop_factor", 0.0))
        if mode != "disabled" and (not math.isfinite(crop_factor) or crop_factor <= 0.0):
            raise ValueError("Face size gate requires transform.face_height_px or a finite positive transform crop_factor.")
        heights = ([float(box[3]) / crop_factor for box in boxes]
                   if math.isfinite(crop_factor) and crop_factor > 0.0 else [None] * frames)
    if mode != "disabled":
        if any(value is None or not math.isfinite(value) or value <= 0.0 for value in heights):
            raise ValueError("Face size gate received invalid source-frame face heights.")
        lower = float(policy.get("full_stitch_below_px", 60.0))
        upper = float(policy.get("skip_stitch_above_px", 80.0))
        if not math.isfinite(lower) or not math.isfinite(upper) or lower <= 0.0 or upper <= lower:
            raise ValueError("Face size gate requires finite thresholds with 0 < full_stitch_below_px < skip_stitch_above_px.")
        if mode == "skip_large_faces":
            size_weights = [1.0 if value < upper else 0.0 for value in heights]
        else:
            size_weights = []
            for value in heights:
                t = min(1.0, max(0.0, (value - lower) / (upper - lower)))
                size_weights.append(1.0 - t * t * (3.0 - 2.0 * t))
    else:
        size_weights = [1.0] * frames
    effective = [max(0.0, float(blend)) * weight for weight in size_weights]
    return effective, heights


def _active_frame_runs(weights, max_frames: int):
    """Yield contiguous non-zero-opacity ranges, bounded for VRAM."""
    start = None
    for index, weight in enumerate(weights):
        active = float(weight) > 1e-6
        if active and start is None:
            start = index
        elif not active and start is not None:
            cursor = start
            while cursor < index:
                stop = min(cursor + int(max_frames), index)
                yield cursor, stop
                cursor = stop
            start = None
    if start is not None:
        cursor = start
        while cursor < len(weights):
            stop = min(cursor + int(max_frames), len(weights))
            yield cursor, stop
            cursor = stop


def _group_stitch_frames(records):
    groups, current = [], []
    for record in records:
        if current and record[0] != current[-1][0] + 1:
            groups.append(current)
            current = []
        current.append(record)
    if current:
        groups.append(current)
    return groups


def _format_stitch_frame_group(records):
    first, last = records[0][0] + 1, records[-1][0] + 1
    sizes = ", ".join(
        f"{index + 1}:{height:.1f}px" if height is not None else f"{index + 1}:unknown"
        for index, height in records
    )
    return f"frames {first}-{last} | face heights [{sizes}]"


def build_residual_stitch(base_class):
    class H3FaceStitchResidual(base_class):
        @classmethod
        def INPUT_TYPES(cls):
            schema = super().INPUT_TYPES()
            schema.setdefault("optional", {})["debug_overlay"] = (
                "BOOLEAN",
                {
                    "default": False,
                    "tooltip": "Emit a second IMAGE output with source crop (yellow), "
                               "face box/center (green), crop center (orange), and the "
                               "effective stitched mask (magenta). Enable only for diagnostics."
                },
            )
            return schema

        def run(
            self,
            base_images,
            refined_crops,
            transform,
            paste_region,
            mask_dilation,
            feather,
            colour_match,
            blend,
            undetected_frames="fade_out",
            masks=None,
            feather_scales_with_crop=False,
            debug_overlay=False,
        ):
            boxes = transform.get("boxes")
            frames = int(base_images.shape[0])
            if not isinstance(boxes, list) or len(boxes) != frames:
                raise ValueError("H3 Face Stitch Back requires one crop box per source frame")
            if int(refined_crops.shape[0]) != frames:
                raise ValueError(
                    "H3 Face Stitch Back requires exact frame alignment: "
                    f"base={frames}, refined={int(refined_crops.shape[0])}, transform={len(boxes)}"
                )

            cw, ch = (int(v) for v in transform["canvas"])
            width, height = (int(v) for v in transform["src_size"])
            if tuple(base_images.shape[1:3]) != (height, width):
                raise ValueError("H3 Face Stitch Back base image geometry differs from H3FACEXFORM")
            if tuple(refined_crops.shape[1:3]) != (ch, cw):
                raise ValueError("H3 Face Stitch Back refined crop geometry differs from H3FACEXFORM")

            detected = transform.get("detected")
            if not isinstance(detected, (list, tuple)) or len(detected) != frames:
                raise ValueError("H3 Face Stitch Back requires the aligned per-frame detected mask")
            detection_weights = _q1.safe_stitch_weights(
                [bool(value) for value in detected], str(undetected_frames)
            )
            face_rects = transform.get("face_rect")
            effective_weights, face_heights = _residual_stitch_weights(
                transform, boxes, frames, float(blend)
            )
            if detection_weights is not None:
                effective_weights = [
                    weight * float(detection_weights[index])
                    for index, weight in enumerate(effective_weights)
                ]

            import comfy.model_management as mm

            try:
                device = mm.get_torch_device()
            except Exception:
                device = base_images.device

            dtype = base_images.dtype
            output = base_images[..., :3].clone()
            debug_output = base_images[..., :3].clone() if debug_overlay else None
            per_frame_mb = (height * width * 3 * 4) / 2**20
            chunk = max(1, min(32, int(768 / max(per_frame_mb, 1e-6))))

            print(
                "[H3FaceRefine] stitch mode: VAE-roundtrip-cancelled residual transfer; "
                "no magnification hard gate"
            )

            for start, stop in _active_frame_runs(effective_weights, chunk):
                mm.throw_exception_if_processing_interrupted()
                n = stop - start

                base = base_images[start:stop, ..., :3].to(device).movedim(-1, 1).float()
                crop_grid = _crop_grid(
                    boxes,
                    start,
                    stop,
                    width=width,
                    height=height,
                    crop_w=cw,
                    crop_h=ch,
                    device=device,
                )
                source_canvas = F.grid_sample(
                    base,
                    crop_grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )
                corrected_canvas = (
                    refined_crops[start:stop, ..., :3].to(device).movedim(-1, 1).float()
                )

                mask_canvas = _q1._canvas_mask_batch(
                    start=start,
                    stop=stop,
                    height=ch,
                    width=cw,
                    paste_region=str(paste_region),
                    face_rects=face_rects,
                    dilation=int(mask_dilation),
                    masks=masks,
                    device=device,
                )
                if feather_scales_with_crop and int(feather) > 0:
                    mask_canvas = _q1._gaussian_blur(mask_canvas, int(feather)).clamp(0, 1)

                # corrected_canvas was constructed as:
                # source_crop + (decoded_refined - decoded_clean).
                # Subtracting the exact source crop here recovers only sampler 2's
                # VAE-cancelled learned correction. No absolute 512px patch survives.
                delta_canvas = corrected_canvas - source_canvas
                delta_canvas = _remove_residual_bias(
                    delta_canvas, mask_canvas, float(colour_match)
                )

                inverse_grid = _warp_grid(
                    boxes, start, stop, width=width, height=height, device=device
                )
                delta = F.grid_sample(
                    delta_canvas,
                    inverse_grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
                mask = F.grid_sample(
                    mask_canvas,
                    inverse_grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ).clamp(0, 1)
                if not feather_scales_with_crop and int(feather) > 0:
                    mask = _q1._gaussian_blur(mask, int(feather)).clamp(0, 1)

                opacity = torch.tensor(
                    effective_weights[start:stop], device=device, dtype=torch.float32
                ).view(n, 1, 1, 1)

                composed = (base + delta * mask * opacity).clamp(0, 1)
                output[start:stop] = composed.movedim(1, -1).to(output.device, dtype)

                if debug_overlay:
                    effective_mask = (mask * opacity).clamp(0, 1)
                    face_rects_batch = face_rects if isinstance(face_rects, (list, tuple)) else []
                    debug_frames = []
                    for row, frame_idx in enumerate(range(start, stop)):
                        face_rect = (
                            face_rects_batch[frame_idx]
                            if frame_idx < len(face_rects_batch)
                            else None
                        )
                        # Targeted console telemetry for the observed transition.
                        # Frame window 165-185 corresponds to ~6.88-7.71 s at 24 FPS.
                        if 165 <= frame_idx <= 185:
                            raw_crop = tuple(round(float(v), 3) for v in boxes[frame_idx])
                            raw_face = (
                                tuple(round(float(v), 3) for v in face_rect)
                                if face_rect is not None and len(face_rect) == 4
                                else repr(face_rect)
                            )
                            canvas_mask_stats = _debug_mask_stats(mask_canvas[row, 0])
                            source_mask_stats = _debug_mask_stats(effective_mask[row, 0])
                            detected_value = (
                                detected[frame_idx] if frame_idx < len(detected) else None
                            )
                            print(
                                "[H3FaceRefine][STITCH-DIAG] "
                                f"frame={frame_idx} t={frame_idx / 24.0:.3f}s "
                                f"detected={detected_value!r} crop_xywh={raw_crop} "
                                f"face_rect_canvas_xywh={raw_face} "
                                f"canvas_mask={canvas_mask_stats} "
                                f"warped_effective_mask={source_mask_stats}",
                                flush=True,
                            )

                        debug_frames.append(
                            _make_stitch_debug_frame(
                                base_images[frame_idx, ..., :3],
                                effective_mask[row, 0],
                                boxes[frame_idx],
                                face_rect,
                                (cw, ch),
                                frame_idx,
                            )
                        )
                    debug_output[start:stop] = torch.stack(debug_frames, dim=0).to(
                        debug_output.device, dtype
                    )

            applied = [
                (i, face_heights[i])
                for i, weight in enumerate(effective_weights)
                if weight > 1e-6
            ]
            skipped = [
                (i, face_heights[i])
                for i, weight in enumerate(effective_weights)
                if weight <= 1e-6
            ]
            policy = transform.get("stitch_policy") or {}
            print(
                f"[H3FaceRefine] residual stitch complete: {len(applied)}/{frames} "
                f"frames received non-zero composite weight (blend={float(blend):.3f}, "
                f"gate={policy.get('face_size_gate', 'disabled')}).",
                flush=True,
            )
            for group in _group_stitch_frames(applied):
                print(
                    "[H3FaceRefine] residual stitch applied: "
                    + _format_stitch_frame_group(group),
                    flush=True,
                )
            if not applied:
                print("[H3FaceRefine] residual stitch applied: none", flush=True)
            for group in _group_stitch_frames(skipped):
                print(
                    "[H3FaceRefine] residual stitch skipped (zero composite weight): "
                    + _format_stitch_frame_group(group),
                    flush=True,
                )

            return (output, debug_output if debug_overlay else output)

    H3FaceStitchResidual.RETURN_TYPES = ("IMAGE", "IMAGE")
    H3FaceStitchResidual.RETURN_NAMES = ("images", "stitch_debug")
    H3FaceStitchResidual.__name__ = base_class.__name__
    H3FaceStitchResidual.__qualname__ = base_class.__qualname__
    return H3FaceStitchResidual


def install_quality_fixes_v2(node_class_mappings: dict[str, type]) -> None:
    stitch = node_class_mappings.get("H3FaceStitch")
    if stitch is None:
        raise ImportError("FaceRefine node mappings are incomplete; cannot install residual stitch")
    node_class_mappings["H3FaceStitch"] = build_residual_stitch(stitch)

    # Continuum is an additive integration. Keep this installer usable by the original
    # standalone/partial mapping contract and attach path-specific canvas guidance only
    # when the Continuum node is actually registered.
    continuum = node_class_mappings.get("H3ContinuumFaceRefine")
    if continuum is not None and not getattr(
        continuum, "_h3_continuum_canvas_guidance_v2", False
    ):
        node_class_mappings["H3ContinuumFaceRefine"] = build_continuum_canvas_guidance(continuum)

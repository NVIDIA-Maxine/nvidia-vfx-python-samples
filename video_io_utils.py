# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""Framework-neutral PyAV helpers shared by all sample backends."""

import sys
from pathlib import Path

import av

COLOR_METADATA_FIELDS = ("color_range", "colorspace", "color_trc", "color_primaries")


def close_video_resources(
    cuda_stream, *, effect=None, input_container=None, output_container=None
) -> None:
    """Finish GPU work and attempt every close without masking a processing error."""
    cleanup_errors = []
    try:
        cuda_stream.synchronize()
    except Exception as exc:  # noqa: BLE001
        cleanup_errors.append(f"cuda_stream: {type(exc).__name__}: {exc}")

    for label, resource in (
        ("output_container", output_container),
        ("input_container", input_container),
        ("effect", effect),
    ):
        if resource is None:
            continue
        try:
            resource.close()
        except Exception as exc:  # noqa: BLE001
            cleanup_errors.append(f"{label}: {type(exc).__name__}: {exc}")

    try:
        cuda_stream.close()
    except Exception as exc:
        cleanup_errors.append(f"cuda_stream close: {type(exc).__name__}: {exc}")

    if cleanup_errors:
        joined = "; ".join(cleanup_errors)
        if sys.exc_info()[0] is not None:
            print(f"Warning: additional errors during cleanup: {joined}", file=sys.stderr)
        else:
            raise RuntimeError(f"Errors during cleanup: {joined}")


def is_10_bit_pix_fmt(pix_fmt: str | None) -> bool:
    if not pix_fmt:
        return False
    normalized = pix_fmt.lower()
    return "10" in normalized or normalized.startswith("p010")


def resolve_bit_depth(input_pix_fmt: str | None) -> int:
    return 10 if is_10_bit_pix_fmt(input_pix_fmt) else 8


def codec_candidates_for_bit_depth(bit_depth: int) -> tuple[tuple[str, str], ...]:
    if bit_depth == 10:
        return (
            ("hevc_nvenc", "p010le"),
            ("libx265", "yuv420p10le"),
        )
    return (
        ("hevc_nvenc", "yuv420p"),
        ("libx265", "yuv420p"),
    )


def stream_pix_fmt(stream) -> str | None:
    pix_fmt = stream.codec_context.pix_fmt
    if pix_fmt:
        return pix_fmt
    stream_format = getattr(stream, "format", None)
    return getattr(stream_format, "name", None)


def stream_fps(stream) -> float:
    return float(stream.average_rate) if stream.average_rate else 0.0


def copy_color_metadata(source, destination) -> None:
    """Copy standard color interpretation metadata between PyAV objects."""
    for field in COLOR_METADATA_FIELDS:
        value = getattr(source, field, None)
        if value is not None:
            setattr(destination, field, value)


def _stream_dimensions(stream) -> tuple[int, int]:
    width = stream.codec_context.width or stream.width
    height = stream.codec_context.height or stream.height
    return width, height


def print_video_info(
    title: str,
    source,
    *,
    frames: int | None = None,
    format_label: str = "Format",
) -> None:
    try:
        if isinstance(source, (str, Path)):
            with av.open(str(source)) as container:
                stream = container.streams.video[0]
                width, height = _stream_dimensions(stream)
                pix_fmt = stream_pix_fmt(stream)
                bit_depth = resolve_bit_depth(pix_fmt)
                fps = stream_fps(stream)
        else:
            stream = source
            width, height = _stream_dimensions(stream)
            pix_fmt = stream_pix_fmt(stream)
            bit_depth = resolve_bit_depth(pix_fmt)
            fps = stream_fps(stream)
    except Exception as exc:
        print(f"{title}: unavailable ({exc})")
        return

    print(f"{title}:")
    print(f"  Resolution: {width}x{height}")
    print(f"  {format_label}: {pix_fmt or 'unknown'}")
    print(f"  Bit depth:  {bit_depth}-bit")
    print(f"  Frames:     {frames}" if frames is not None else "  Frames:     unknown")
    print(f"  FPS:        {fps:.2f}" if fps else "  FPS:        unknown")

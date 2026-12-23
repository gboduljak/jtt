from typing import List, Literal, Tuple, Union

import cv2
import imageio
import matplotlib
import matplotlib.pyplot as plt
import mediapy as media
import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont

# ── color helpers ─────────────────────────────────────────────────────────────


def get_rainbow_colors(num_tracks):
    cmap = plt.get_cmap('gist_rainbow')
    colors = cmap(np.linspace(0, 1, num_tracks))[:, :3]  # [N, 3]
    return torch.tensor(colors, dtype=torch.float32)


# ── renderers ─────────────────────────────────────────────────────────────────

def render_video_layer(video_frame):
    """Return the raw RGB video frame as a uint8 numpy array [H, W, 3]."""
    frame = np.array(video_frame)
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def render_trail_layer_2d(
    tracks_px,      # [N, T, 2]  float  (x, y) in pixel space
    all_occ,        # [N, T]     bool
    curr_f,
    track_colors,   # [N, 3]     float 0-1
    H, W,
    marker_size=4,
    trail_length=10,
):
    """Render track trails directly from pixel-space coordinates."""
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    start_f = max(0, curr_f - trail_length)

    for hist_f in range(start_f, curr_f + 1):
        alpha = (hist_f - start_f + 1) / (curr_f - start_f + 1 + 1e-6)
        sz = marker_size if (hist_f == curr_f) else max(
            1, int(marker_size * 0.4))

        px = tracks_px[:, hist_f, 0]   # [N]  x
        py = tracks_px[:, hist_f, 1]   # [N]  y

        ix = px.long()
        iy = py.long()

        vis = (
            (ix >= 0) & (ix < W) &
            (iy >= 0) & (iy < H) &
            (~all_occ[:, hist_f])
        )

        if vis.sum() == 0:
            continue

        vtx = ix[vis].cpu().numpy()
        vty = iy[vis].cpu().numpy()
        vcols = (track_colors[vis].cpu().numpy()
                 * 255 * alpha).astype(np.uint8)

        for dx in range(-sz, sz + 1):
            for dy in range(-sz, sz + 1):
                if dx * dx + dy * dy <= sz * sz:
                    yy = np.clip(vty + dy, 0, H - 1)
                    xx = np.clip(vtx + dx, 0, W - 1)
                    canvas[yy, xx] = np.clip(
                        canvas[yy, xx].astype(np.int32) +
                        vcols.astype(np.int32), 0, 255
                    ).astype(np.uint8)

    return canvas


def composite_2d(video_canvas, trk_canvas, mode="side_by_side"):
    if mode == "side_by_side":
        return np.concatenate([video_canvas, trk_canvas], axis=1)
    elif mode == "stacked":
        return np.concatenate([video_canvas, trk_canvas], axis=0)
    elif mode == "overlay":
        m = trk_canvas.sum(axis=2) > 0
        out = video_canvas.copy()
        out[m] = np.clip(
            0.4 * video_canvas[m].astype(np.float32) +
            0.6 * trk_canvas[m].astype(np.float32),
            0, 255
        ).astype(np.uint8)
        return out
    raise ValueError(mode)


# ── main ──────────────────────────────────────────────────────────────────────

def run_joint_viz_2d(
    example,
    # [N, T, 2]  pixel-space (x, y), matches reproj_px from pipeline
    tracks_2d,
    occluded,              # [N, T]     bool
    track_query_frame=0,
    device="cuda",
    trail_length=10,
    marker_size=4,
    composite_mode="overlay",
    fps=12,
):
    """
    Visualise 2D pixel-space tracks on the raw video.

    Produces four panels:
      1. Raw video
      2. Tracks only (black background)
      3. Joint / composite  (video + tracks overlaid)

    tracks_2d : [N, T, 2]  float, (x, y) pixel coords — same format as
                reproj_px returned by track_points() in the pipeline.
    occluded  : [N, T]     bool  — same as all_occ from the pipeline.
    """
    def to_t(x):
        return torch.tensor(np.array(x), device=device, dtype=torch.float32)

    # ── slice from query frame ────────────────────────────────────────────────
    video = to_t(example["video"][track_query_frame:])   # [T, H, W, 3]
    H, W = int(video.shape[1]), int(video.shape[2])

    tracks_px = torch.tensor(
        np.array(tracks_2d), device=device, dtype=torch.float32
    )                                                    # [N, T, 2]
    occ = torch.tensor(
        np.array(occluded), device=device, dtype=torch.bool
    )                                                    # [N, T]

    N, T = tracks_px.shape[:2]
    num_frames = T

    track_colors = get_rainbow_colors(N).to(device)      # [N, 3]

    # ── render loop ───────────────────────────────────────────────────────────
    frames_vid = []
    frames_trk = []
    frames_comp = []

    for f in range(num_frames):
        # 1. raw video frame
        vid_canvas = render_video_layer(video[f].cpu().numpy())

        # 2. tracks on black
        trk_canvas = render_trail_layer_2d(
            tracks_px, occ, f,
            track_colors, H, W,
            marker_size=marker_size,
            trail_length=trail_length,
        )

        # 3. composite
        comp = composite_2d(vid_canvas, trk_canvas, mode=composite_mode)

        frames_vid.append(vid_canvas)
        frames_trk.append(trk_canvas)
        frames_comp.append(comp)

    media.show_videos(
        {
            "Video":                     np.stack(frames_vid),
            "Tracks (black bg)":         np.stack(frames_trk),
            f"Joint ({composite_mode})": np.stack(frames_comp),
        },
        fps=fps,
    )


def plot_tracks_on_reference_frame(
    tracks: np.ndarray,
    reference_frames: np.ndarray,
    show_dots=False
) -> np.ndarray:
    """
    tracks: [B, N, T, 2]
    images: [B, H, W, C]
    returns: [B, H, W, C]
    """
    _, h, _, c = reference_frames.shape
    assert c == 3

    images_back = np.clip(reference_frames, 0, 255).astype(np.uint8).copy()
    images_back = images_back.copy()

    tracks = rearrange(tracks, "b n t d -> b t n d")
    color_map = matplotlib.colormaps.get_cmap("cool")
    linewidth = max(int(5 * h / 512), 1)

    results = []
    for traj_set, img in zip(tracks, images_back):
        traj_len = traj_set.shape[0]
        for traj_idx in range(traj_set.shape[1]):
            traj = traj_set[:, traj_idx]  # (T, 2)
            for s in range(traj_len - 1):
                color = np.array(
                    color_map((s) / max(1, traj_len - 2))[:3]) * 255
                cv2.line(
                    img,
                    pt1=(int(traj[s, 0]), int(traj[s, 1])),
                    pt2=(int(traj[s + 1, 0]), int(traj[s + 1, 1])),
                    color=color,
                    thickness=linewidth,
                    lineType=cv2.LINE_AA
                )
                if show_dots:
                    cv2.circle(
                        img, (traj[s, 0], traj[s, 1]), linewidth, color, -1)
        results.append(img)

    results = np.stack(results, dtype=np.uint8)
    return results

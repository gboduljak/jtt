import matplotlib.pyplot as plt
import mediapy as media
import numpy as np
import torch

from vis.math import quat2rot


def get_rainbow_colors(num_tracks):
    cmap = plt.get_cmap('gist_rainbow')
    colors = cmap(np.linspace(0, 1, num_tracks))[:, :3]  # [N, 3]
    return torch.tensor(colors, dtype=torch.float32)


# ── coordinate utilities ──────────────────────────────────────────────────────

def unproject_to_camera_space(depth_frame, intrinsics):
    if depth_frame.ndim == 3:
        depth_frame = depth_frame.squeeze(-1)
    H, W = depth_frame.shape
    device = depth_frame.device
    v, u = torch.meshgrid(torch.arange(H, device=device),
                          torch.arange(W, device=device), indexing='ij')
    u = (u.float() + 0.5) / W
    v = (v.float() + 0.5) / H
    fx, fy = intrinsics[0, 0].float(), intrinsics[1, 1].float()
    px, py = intrinsics[0, 2].float(), intrinsics[1, 2].float()
    z_cam = depth_frame.flatten().float()
    x_cam = (u.flatten() - px) * z_cam / fx
    y_cam = (v.flatten() - py) * z_cam / fy
    return torch.stack([x_cam, y_cam, z_cam], dim=1)   # [N,3] eye-space XYZ


def quat_to_rotmat(q):
    """[4] wxyz quaternion → [3,3] rotation matrix (world←cam)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = torch.stack([
        torch.stack([1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)]),
        torch.stack([2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)]),
        torch.stack([2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)]),
    ])                                                  # [3,3]
    return R


def world_to_eye(pts_world, cam_pos, cam_quat):
    """
    pts_world : [N, 3]
    cam_pos   : [3]   camera position in world space
    cam_quat  : [4]   wxyz quaternion  (world←cam convention)

    Returns [N, 3] in camera eye space, SAME convention as unproject_to_camera_space:
      +X right, +Y up, +Z into scene.
    """
    R_world_from_cam = quat_to_rotmat(cam_quat)   # world←cam
    R_cam_from_world = R_world_from_cam.T          # cam←world

    pts_rel = pts_world - cam_pos.unsqueeze(0)
    pts_eye = pts_rel @ R_cam_from_world.T         # [N,3] in eye space
    return pts_eye


# ── debug: print range comparison so we can see if spaces align ──────────────

def debug_alignment(cam_pts_eye, tracks_eye, label="frame 0"):
    print(f"\n── {label} ──────────────────────────────────")
    for name, pts in [("RGB cloud", cam_pts_eye), ("Tracks   ", tracks_eye)]:
        if pts.shape[0] == 0:
            print(f"  {name}: EMPTY")
            continue
        print(f"  {name}  x:[{pts[:,0].min():.2f}, {pts[:,0].max():.2f}]"
              f"  y:[{pts[:,1].min():.2f}, {pts[:,1].max():.2f}]"
              f"  z:[{pts[:,2].min():.2f}, {pts[:,2].max():.2f}]")


# ── renderers ─────────────────────────────────────────────────────────────────

def _fit(pts_eye, H, W, zoom_level):
    """Return (center, scale) that maps eye-space cloud into canvas."""
    center = pts_eye.mean(dim=0)
    spread = torch.median(torch.norm(pts_eye - center, dim=1))
    scale = (min(H, W) / 4) * zoom_level / (spread + 1e-6)
    return center, scale


def _to_px(pts_eye, center, scale, H, W):
    pts = (pts_eye - center) * scale
    x = (pts[:, 0] + W / 2).long()
    y = (H / 2 - pts[:, 1]).long()
    return x, y


def render_rgb_layer(cam_pts, colors, H, W, zoom_level, center=None, scale=None):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    if cam_pts.shape[0] == 0:
        return canvas, center, scale
    if center is None or scale is None:
        center, scale = _fit(cam_pts, H, W, zoom_level)
    x, y = _to_px(cam_pts, center, scale, H, W)
    m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    canvas[y[m].cpu().numpy(), x[m].cpu().numpy()] = (
        colors[m].cpu().numpy() * 255).astype(np.uint8)
    return canvas, center, scale


def render_trail_layer(all_tracks_eye, all_occ, curr_f,
                       center, scale, track_colors, H, W,
                       marker_size=4, trail_length=10):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    start_f = max(0, curr_f - trail_length)

    for hist_f in range(start_f, curr_f + 1):
        is_curr = (hist_f == curr_f)
        alpha = (hist_f - start_f + 1) / (curr_f - start_f + 1 + 1e-6)
        sz = marker_size if is_curr else max(1, int(marker_size * 0.4))

        x, y = _to_px(all_tracks_eye[:, hist_f], center, scale, H, W)
        vis = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (~all_occ[:, hist_f])

        if vis.sum() == 0:
            continue

        vtx = x[vis].cpu().numpy()
        vty = y[vis].cpu().numpy()
        vcols = (track_colors[vis].cpu().numpy()
                 * 255 * alpha).astype(np.uint8)

        for dx in range(-sz, sz + 1):
            for dy in range(-sz, sz + 1):
                if dx * dx + dy * dy <= sz * sz:
                    yy = np.clip(vty + dy, 0, H - 1)
                    xx = np.clip(vtx + dx, 0, W - 1)
                    canvas[yy, xx] = np.clip(
                        canvas[yy, xx].astype(np.int32) +
                        vcols.astype(np.int32), 0, 255).astype(np.uint8)
    return canvas


def composite(rgb_canvas, trk_canvas, mode="side_by_side"):
    if mode == "side_by_side":
        return np.concatenate([rgb_canvas, trk_canvas], axis=1)
    elif mode == "stacked":
        return np.concatenate([rgb_canvas, trk_canvas], axis=0)
    elif mode == "overlay":
        m = trk_canvas.sum(axis=2) > 0
        out = rgb_canvas.copy()
        out[m] = np.clip(0.4 * rgb_canvas[m].astype(np.float32) +
                         0.6 * trk_canvas[m].astype(np.float32), 0, 255).astype(np.uint8)
        return out
    raise ValueError(mode)


# ── main ──────────────────────────────────────────────────────────────────────

def get_camera_matrices(focal_length, positions, quaternions, sensor_width, img_size):
    H, W = img_size
    num_frames = positions.shape[0]
    device = positions.device
    fx = focal_length / sensor_width
    fy = fx * (W / H)
    px, py = 0.5, 0.5

    # K is intentionally left unchanged (negative fy is by design)
    K = torch.tensor([[fx, 0, px], [0, -fy, py], [0, 0, 1]],
                     device=device).float()
    intrinsics = K.unsqueeze(0).repeat(num_frames, 1, 1)

    rotation_matrices = quat2rot(quaternions)
    matrix_world = torch.eye(4, device=device).unsqueeze(
        0).repeat(num_frames, 1, 1)
    matrix_world[:, :3, :3] = rotation_matrices
    matrix_world[:, :3, 3] = positions
    return intrinsics, matrix_world


def run_joint_viz3d(
    example,
    tracks_3d_world,          # [N, T, 3]  world-space positions
    occluded,                 # [N, T]     bool occlusion
    track_query_frame=0,
    device="cuda",
    zoom=3.5,
    depth_threshold=0.95,
    trail_length=10,
    marker_size=4,
    composite_mode="side_by_side",
    fps=12,
    debug=True,
    video_key="video"
):
    def to_t(x): return torch.tensor(
        np.array(x),
        device=device,
        dtype=torch.float32
    )

    # ── slice everything consistently from track_query_frame ─────────────────
    video = to_t(example[video_key][track_query_frame:])          # [T, H, W, 3]
    H, W = int(video.shape[1]), int(video.shape[2])

    min_d, max_d = example["metadata"]["depth_range"]
    depth_full_all = min_d + to_t(example["depth"]) * (max_d - min_d) / 65535.0
    # [T, H, W]  ← FIX
    depth_full = depth_full_all[track_query_frame:]

    # Build intrinsics & poses for ALL frames, then slice to match
    intrinsics_all, _ = get_camera_matrices(
        to_t(example['camera']['focal_length']),
        to_t(example['camera']['positions']),
        to_t(example['camera']['quaternions']),
        to_t(example['camera']['sensor_width']),
        (H, W),
    )
    # [T, 3, 3]  ← FIX
    intrinsics = intrinsics_all[track_query_frame:]

    cam_positions = to_t(example['camera']['positions'])[
        track_query_frame:]    # [T, 3]
    cam_quaternions = to_t(example['camera']['quaternions'])[
        track_query_frame:]  # [T, 4]

    # ── tracks ────────────────────────────────────────────────────────────────
    tracks_world_t = to_t(tracks_3d_world)   # [N, T, 3]
    occ = torch.tensor(np.array(occluded), device=device, dtype=torch.bool)
    track_colors = get_rainbow_colors(tracks_world_t.shape[0]).to(device)
    N, T = tracks_world_t.shape[:2]
    num_frames = T

    # Pre-compute eye-space positions for all tracks, all frames
    all_tracks_eye = torch.zeros(N, T, 3, device=device)
    for f in range(num_frames):
        all_tracks_eye[:, f] = world_to_eye(
            tracks_world_t[:, f],
            cam_positions[f],
            cam_quaternions[f],
        )

    # ── global center & scale anchored to frame 0 (query frame) ──────────────
    cam_pts_f0 = unproject_to_camera_space(depth_full[0], intrinsics[0])
    d_mask_f0 = depth_full[0].flatten() < (max_d * depth_threshold)
    global_center, global_scale = _fit(cam_pts_f0[d_mask_f0], H, W, zoom)

    if debug:
        debug_alignment(cam_pts_f0[d_mask_f0], all_tracks_eye[:, 0])

    # ── render loop ───────────────────────────────────────────────────────────
    frames_rgb = []
    frames_trk = []
    frames_comp = []

    for f in range(num_frames):
        cam_pts = unproject_to_camera_space(depth_full[f], intrinsics[f])
        colors = video[f].reshape(-1, 3) / 255.0
        d_mask = depth_full[f].flatten() < (max_d * depth_threshold)

        rgb_canvas, _, _ = render_rgb_layer(
            cam_pts[d_mask], colors[d_mask], H, W, zoom_level=zoom,
            center=global_center, scale=global_scale,
        )

        trk_canvas = render_trail_layer(
            all_tracks_eye, occ, f,
            global_center, global_scale,
            track_colors, H, W,
            marker_size=marker_size,
            trail_length=trail_length,
        )

        comp = composite(rgb_canvas, trk_canvas, mode=composite_mode)
        frames_rgb.append(rgb_canvas)
        frames_trk.append(trk_canvas)
        frames_comp.append(comp)

    media.show_videos(
        {
            "RGB Depth Cloud":           np.stack(frames_rgb),
            "3-D Tracks":                np.stack(frames_trk),
            f"Joint ({composite_mode})": np.stack(frames_comp),
        },
        fps=fps,
    )

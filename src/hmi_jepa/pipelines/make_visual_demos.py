"""Generate presentation-ready animated MP4/GIF visual demos and a standalone HTML showcase."""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
import subprocess
from typing import List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import yaml

from .. import ENV_REGISTRY
from ..envs import StateSnapshot
from ..envs.renderer import apply_dynamic_distractor
from ..eval import ResultStore
from ..models import CounterfactualPolicy, VisualJEPAWorldModel
from .benchmark_data import frames as to_frame_tensor
from .benchmark_training import build_actor
from .replay_v6 import original_commands
from .rollouts import load_demo_inputs

BG_DARK = (15, 23, 42)
CARD_DARK = (30, 41, 59)
BORDER = (51, 65, 85)
TEXT_LIGHT = (248, 250, 252)
TEXT_MUTED = (148, 163, 184)
ACCENT_TEAL = (20, 184, 166)
ACCENT_BLUE = (59, 130, 246)
ACCENT_RED = (244, 63, 94)
ACCENT_GREEN = (34, 197, 94)
ACCENT_AMBER = (245, 158, 11)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _to_pil(arr: np.ndarray) -> Image.Image:
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _encode_video_and_gif(frames_rgb: Sequence[np.ndarray], out_stem: Path, fps: int = 12) -> Tuple[Path, Path]:
    """Encode crisp H.264 MP4 (PowerPoint/Web compatible) and 2-pass palette GIF via ffmpeg."""
    if not frames_rgb:
        raise ValueError("No frames to encode")
    h, w, _ = frames_rgb[0].shape
    # Ensure even dimensions for yuv420p
    w_even = w if w % 2 == 0 else w + 1
    h_even = h if h % 2 == 0 else h + 1

    raw_bytes = bytearray()
    for fr in frames_rgb:
        if fr.shape[0] != h_even or fr.shape[1] != w_even:
            canvas = np.full((h_even, w_even, 3), BG_DARK, dtype=np.uint8)
            canvas[: fr.shape[0], : fr.shape[1]] = fr
            raw_bytes.extend(canvas.tobytes())
        else:
            raw_bytes.extend(fr.tobytes())

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = out_stem.with_suffix(".mp4")
    gif_path = out_stem.with_suffix(".gif")

    cmd_mp4 = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w_even}x{h_even}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    subprocess.run(cmd_mp4, input=bytes(raw_bytes), check=True)

    palette_path = out_stem.with_suffix(".palette.png")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4_path),
                "-vf",
                f"fps={fps},palettegen=stats_mode=diff",
                str(palette_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4_path),
                "-i",
                str(palette_path),
                "-lavfi",
                f"fps={fps} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
                str(gif_path),
            ],
            check=True,
        )
    finally:
        palette_path.unlink(missing_ok=True)

    return mp4_path, gif_path


@torch.inference_mode()
def _smooth_mujoco_rollout(
    env,
    policy: CounterfactualPolicy,
    plan: dict,
    spec: dict,
    horizon: int,
    render_size: int = 320,
    sub_samples_per_macro: int = 2,
) -> Tuple[List[np.ndarray], List[float], List[int], float]:
    """Run exact MuJoCo closed-loop rollout while recording smooth intermediate physics frames."""
    snap = plan["snapshots"][0].clone()
    parent, act, observed = plan["parent"], plan["action"], plan["observed"]
    goal_marker = plan.get("display_goal", plan["target"][0])
    target_vec = plan["target"][0]
    region = slice(*spec["target"])
    eps = plan["eps"][0]

    env.restore_snapshot(snap)
    init_err_mm = float(np.linalg.norm((env._state - target_vec)[region]) * 1000.0)
    frames_hd: List[np.ndarray] = [env.render(size=render_size, goal_state=goal_marker)]
    errs_mm: List[float] = [init_err_mm]
    cmd_ids: List[int] = [0]

    belief = None
    s = env.sim
    for t in range(horizon):
        result = policy(parent, act, observed, plan["goal"], belief, replan=t > 0)
        if isinstance(result, tuple):
            act, belief = result
        else:
            act = result
        command = act[0].cpu().numpy()

        env.restore_snapshot(snap)
        a_clip = np.clip(command, -1.0, 1.0)
        cmd = (
            0.54 * a_clip + 0.30 * eps
            if env.regime == "cube_contact"
            else a_clip * (0.54 + 0.48 * eps)
        )
        capture_steps = set(
            np.linspace(0, s._n_steps - 1, sub_samples_per_macro, dtype=int).tolist()
        )
        for m_i in range(env.macro_steps):
            s.set_control(np.r_[np.clip(cmd, -1.0, 1.0), 0.0, 1.0])
            for sub_i in range(s._n_steps):
                env.mj.mj_step(s.model, s.data)
                if sub_i in capture_steps:
                    if m_i == env.macro_steps - 1 and sub_i == s._n_steps - 1:
                        env.mj.mj_forward(s.model, s.data)
                    env._state = env._read()
                    frames_hd.append(env.render(size=render_size, goal_state=goal_marker))
                    errs_mm.append(float(np.linalg.norm((env._state - target_vec)[region]) * 1000.0))
                    cmd_ids.append(t + 1)

        env.mj.mj_forward(s.model, s.data)
        env._state = env._read()
        snap = env.get_snapshot()
        obs_64 = env.render(size=env.image_size)
        parent = parent if t == 0 else observed
        observed = to_frame_tensor([obs_64], parent.device)

    final_err_mm = errs_mm[-1]
    return frames_hd, errs_mm, cmd_ids, final_err_mm


def _compose_dual_3d_frame(
    left_img: np.ndarray,
    right_img: np.ndarray,
    left_err: float,
    right_err: float,
    cmd_step: int,
    total_cmds: int,
    tol_mm: float,
    title: str,
    subtitle: str,
    is_final: bool = False,
) -> np.ndarray:
    sz = left_img.shape[0]
    # Ensure wide enough card footer for text at 256px
    panel_w = max(sz, 344)
    pad = 24
    gap = 28
    header_h = 84
    footer_h = 104
    width = pad * 2 + panel_w * 2 + gap
    height = header_h + sz + footer_h

    canvas = Image.new("RGB", (width, height), BG_DARK)
    draw = ImageDraw.Draw(canvas)

    f_tag = _load_font(12, bold=True)
    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_label = _load_font(15, bold=True)
    f_metric = _load_font(16, bold=True)
    f_small = _load_font(12, bold=False)

    # Header
    draw.text((pad, 14), "HMI-JEPA V6  /  REAL MUJOCO OGBENCH CUBE (UR5e)", fill=ACCENT_TEAL, font=f_tag)
    draw.text((pad, 32), title, fill=TEXT_LIGHT, font=f_title)
    draw.text((pad, 60), subtitle, fill=TEXT_MUTED, font=f_sub)

    # Step pill top-right
    step_txt = "START" if cmd_step == 0 else f"COMMAND {cmd_step} / {total_cmds}"
    pill_w = 138
    draw.rounded_rectangle(
        [width - pad - pill_w, 22, width - pad, 52],
        radius=12,
        fill=CARD_DARK,
        outline=ACCENT_TEAL if cmd_step > 0 else BORDER,
        width=2,
    )
    draw.text((width - pad - pill_w + 16, 30), step_txt, fill=TEXT_LIGHT, font=f_small)

    # Paste rendered 3D frames centered in panel_w with colored borders
    lx = pad
    rx = pad + panel_w + gap
    y0 = header_h
    img_off = (panel_w - sz) // 2

    left_ok = left_err <= tol_mm
    right_ok = right_err <= tol_mm
    left_border = ACCENT_GREEN if (is_final and left_ok) else (ACCENT_RED if is_final else BORDER)
    right_border = ACCENT_GREEN if (is_final and right_ok) else (ACCENT_TEAL if right_ok else ACCENT_TEAL)

    draw.rounded_rectangle([lx + img_off - 3, y0 - 3, lx + img_off + sz + 3, y0 + sz + 3], radius=8, outline=left_border, width=3)
    draw.rounded_rectangle([rx + img_off - 3, y0 - 3, rx + img_off + sz + 3, y0 + sz + 3], radius=8, outline=right_border, width=3)
    canvas.paste(_to_pil(left_img), (lx + img_off, y0))
    canvas.paste(_to_pil(right_img), (rx + img_off, y0))

    # Footer panels
    fy = y0 + sz + 14
    for x, name, sub_tag, err, ok, accent in [
        (lx, "V3 CWM + INTACT", "Rigid shift (K=I) · Readout", left_err, left_ok, ACCENT_BLUE),
        (rx, "V6 Unified (Ours)", "Label-free 16D RGB · 0.56 ms", right_err, right_ok, ACCENT_TEAL),
    ]:
        draw.rounded_rectangle([x, fy, x + panel_w, fy + 76], radius=10, fill=CARD_DARK, outline=BORDER, width=1)
        draw.text((x + 12, fy + 10), name, fill=TEXT_LIGHT, font=f_label)
        draw.text((x + 12, fy + 31), sub_tag, fill=TEXT_MUTED, font=f_small)

        # Error readout + status badge
        err_col = ACCENT_GREEN if ok else (ACCENT_RED if is_final else TEXT_LIGHT)
        err_txt = f"{err:5.1f} mm"
        draw.text((x + panel_w - 98, fy + 10), err_txt, fill=err_col, font=f_metric)

        badge_txt = "IN TOL" if ok else ("FAIL" if is_final else f"tol {tol_mm:.0f}mm")
        badge_bg = (20, 83, 45) if ok else ((127, 29, 29) if is_final else (30, 58, 95))
        badge_fg = ACCENT_GREEN if ok else (ACCENT_RED if is_final else TEXT_MUTED)
        draw.rounded_rectangle([x + panel_w - 98, fy + 34, x + panel_w - 12, fy + 52], radius=6, fill=badge_bg)
        draw.text((x + panel_w - 86, fy + 37), badge_txt, fill=badge_fg, font=f_small)

        # Progress error bar (lower is better; marker at tolerance)
        bar_x0, bar_x1, bar_y = x + 12, x + panel_w - 12, fy + 60
        max_mm = 100.0
        draw.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 8], radius=4, fill=(15, 23, 42))
        frac = min(err / max_mm, 1.0)
        fill_x = bar_x0 + int((bar_x1 - bar_x0) * frac)
        draw.rounded_rectangle([bar_x0, bar_y, max(bar_x0 + 6, fill_x), bar_y + 8], radius=4, fill=ACCENT_GREEN if ok else accent)
        tol_x = bar_x0 + int((bar_x1 - bar_x0) * (tol_mm / max_mm))
        draw.line([(tol_x, bar_y - 2), (tol_x, bar_y + 10)], fill=ACCENT_AMBER, width=2)

    return np.asarray(canvas, dtype=np.uint8)


def generate_3d_rollout_demos(root: Path, out_dir: Path) -> dict:
    summary = {}
    for regime, title, subtitle, stem in [
        (
            "cube_contact",
            "3D Cube-Contact: Rigid CWM vs V6 Unified",
            "Same MuJoCo snapshot & hidden 3D actuator offset · Gold ring = 20 mm goal tolerance",
            "demo_01_cube_contact_3d",
        ),
        (
            "cube_gain",
            "3D Cube-Gain: Rigid CWM vs V6 Unified",
            "Same MuJoCo snapshot & hidden 3D gain fault · Gold ring = 30 mm goal tolerance",
            "demo_02_cube_gain_3d",
        ),
    ]:
        saved = torch.load(root / f"{regime}_demo.pt", map_location="cpu", weights_only=True)
        cfg = saved["cfg"]
        spec = cfg["regimes"][regime]
        env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
        plan = load_demo_inputs(saved, 0, torch.device("cpu"))
        if spec["target"] == [0, 3]:
            marker = plan["target"][0].copy()
            marker[3:] = marker[:3]
            marker[5] += 0.017
            plan["display_goal"] = marker

        enc, reg = cfg["encoder"], cfg["regularizer"]
        rollouts = {}
        try:
            for key in ("cwm_intact_direct", "unified_hmi_v6"):
                wm = VisualJEPAWorldModel(
                    enc["name"],
                    enc["kwargs"],
                    reg["name"],
                    reg["kwargs"],
                    env.action_dim,
                    env.readout_dim,
                    hidden_dim=128,
                    residual_readout=True,
                )
                mode = cfg["controllers"][key]["mode"]
                policy = CounterfactualPolicy(wm, controller=build_actor(cfg, wm, key, mode), readout_mode=mode)
                policy.load_state_dict(saved["weights"][key])
                rollouts[key] = _smooth_mujoco_rollout(
                    env, policy.eval(), plan, spec, cfg["eval"]["horizon"], render_size=256, sub_samples_per_macro=2
                )
        finally:
            env.close()

        l_frames, l_errs, l_cmds, l_final = rollouts["cwm_intact_direct"]
        r_frames, r_errs, r_cmds, r_final = rollouts["unified_hmi_v6"]
        tol_mm = float(spec["tolerance"]) * 1000.0
        n = min(len(l_frames), len(r_frames))

        composed: List[np.ndarray] = []
        # Hold start frame slightly
        start_frame = _compose_dual_3d_frame(
            l_frames[0], r_frames[0], l_errs[0], r_errs[0], 0, cfg["eval"]["horizon"], tol_mm, title, subtitle, False
        )
        composed.extend([start_frame] * 8)

        for idx in range(1, n):
            is_final = idx == n - 1
            fr = _compose_dual_3d_frame(
                l_frames[idx],
                r_frames[idx],
                l_errs[idx],
                r_errs[idx],
                l_cmds[idx],
                cfg["eval"]["horizon"],
                tol_mm,
                title,
                subtitle,
                is_final=is_final,
            )
            composed.append(fr)

        # Hold final comparison frame so viewer clearly reads final mm errors
        composed.extend([composed[-1]] * 18)
        mp4, gif = _encode_video_and_gif(composed, out_dir / stem, fps=12)
        summary[regime] = {
            "mp4": mp4.name,
            "gif": gif.name,
            "cwm_final_mm": round(l_final, 1),
            "v6_final_mm": round(r_final, 1),
            "tol_mm": round(tol_mm, 1),
        }

        # Also produce animated Dynamic Visual Distractors demo from Cube-Contact V6 trajectory
        if regime == "cube_contact":
            rng_d = np.random.default_rng(2026)
            dist_composed: List[np.ndarray] = []
            for idx in range(n):
                clean = r_frames[idx]
                corrupted = apply_dynamic_distractor(clean.copy(), rng_d, strength=0.30)
                dist_composed.append(
                    _compose_distractor_frame(clean, corrupted, r_cmds[idx], cfg["eval"]["horizon"])
                )
            dist_composed.extend([dist_composed[-1]] * 10)
            mp4_d, gif_d = _encode_video_and_gif(dist_composed, out_dir / "demo_04_dynamic_distractors_3d", fps=10)
            summary["distractors"] = {"mp4": mp4_d.name, "gif": gif_d.name}

    return summary


def _compose_distractor_frame(clean: np.ndarray, noisy: np.ndarray, step: int, horizon: int) -> np.ndarray:
    sz = clean.shape[0]
    panel_w = 356
    pad, gap, header_h, footer_h = 24, 28, 82, 56
    width = pad * 2 + panel_w * 2 + gap
    height = header_h + sz + footer_h
    img_off = (panel_w - sz) // 2
    canvas = Image.new("RGB", (width, height), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    f_tag = _load_font(12, bold=True)
    f_title = _load_font(18, bold=True)
    f_sub = _load_font(13)
    f_lbl = _load_font(14, bold=True)

    draw.text((pad, 14), "HMI-JEPA  /  VISUAL REPRESENTATION ROBUSTNESS", fill=ACCENT_TEAL, font=f_tag)
    draw.text((pad, 34), "Dynamic Visual Distractors: Clean vs Corrupted 3D RGB", fill=TEXT_LIGHT, font=f_title)
    draw.text(
        (pad, 59),
        f"Frame-independent texture + brightness jitter · Command {step}/{horizon}",
        fill=TEXT_MUTED,
        font=f_sub,
    )
    lx, rx, y0 = pad, pad + panel_w + gap, header_h
    canvas.paste(_to_pil(clean), (lx + img_off, y0))
    canvas.paste(_to_pil(noisy), (rx + img_off, y0))
    draw.rounded_rectangle([lx + img_off - 2, y0 - 2, lx + img_off + sz + 2, y0 + sz + 2], radius=6, outline=BORDER, width=2)
    draw.rounded_rectangle([rx + img_off - 2, y0 - 2, rx + img_off + sz + 2, y0 + sz + 2], radius=6, outline=ACCENT_AMBER, width=2)
    draw.text((lx + img_off, y0 + sz + 14), "Clean 3D MuJoCo Observation", fill=TEXT_LIGHT, font=f_lbl)
    draw.text((rx + img_off - 16, y0 + sz + 14), "Corrupted Input (Texture + Brightness)", fill=ACCENT_AMBER, font=f_lbl)
    return np.asarray(canvas, dtype=np.uint8)


def _overlay_heatmap(base_rgb: np.ndarray, grid: np.ndarray, cmap, vmin: float, vmax: float, alpha: float) -> np.ndarray:
    sz = base_rgb.shape[0]
    norm = np.clip((grid - vmin) / max(vmax - vmin, 1e-8), 0.0, 1.0)
    up = np.asarray(Image.fromarray((norm * 255).astype(np.uint8)).resize((sz, sz), Image.Resampling.BILINEAR)) / 255.0
    colored = cmap(up)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * base_rgb + alpha * colored
    return np.clip(blended, 0.0, 1.0)


def generate_dinov3_heatmap_animation(root: Path, out_dir: Path) -> dict:
    """Animate Frozen DINOv3 zero-annotation spatial gating for Hit->No vs Hit->Hit."""
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    rows = ResultStore(root / "metrics.jsonl").load_all()
    examples = {r.meta["label"]: r.metrics for r in rows if r.meta.get("group") == "example"}
    cases = torch.load(root / "heatmap_cases.pt", map_location="cpu", weights_only=True)

    spec = cfg["regimes"]["cube_contact"]
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    energy = LinearSegmentedColormap.from_list("innovation", ["#142441", "#352773", "#a02f72", "#fc7e34", "#ffee8d"])
    retention = LinearSegmentedColormap.from_list("retention", ["#101f34", "#164970", "#008685", "#68d9ab", "#f1ff99"])
    vmax = max(float(c["changes"].max()) for c in cases)

    case_frames = []
    try:
        commands = original_commands(env, cases, cfg["seeds"][0])
        for i, (case, key) in enumerate(zip(cases, ["hit_to_no", "hit_to_hit"])):
            snap = StateSnapshot(case["state"].numpy(), {"integration": case["integration"].numpy()})
            env.restore_snapshot(snap)
            start_img = env.render(size=256)
            cmd_a, cmd_b = commands[case["index"]]
            env.restore_snapshot(snap)
            env.step_with_disturbance(cmd_a, case["eps"].numpy())
            fact_img = env.render(size=256)
            env.restore_snapshot(snap)
            env.step_with_disturbance(cmd_b, case["eps"].numpy())
            alt_img = env.render(size=256)

            case_frames.append(
                {
                    "key": key,
                    "title": "Hit -> No (Ghost-Collision Suppression)" if i == 0 else "Hit -> Hit (Real Contact Preserved)",
                    "start": start_img,
                    "fact": fact_img,
                    "alt": alt_img,
                    "changes": case["changes"].numpy(),
                    "ratio": case["ratio"].numpy(),
                    "kept": case["kept"].numpy(),
                    "metrics": examples[key],
                }
            )
    finally:
        env.close()

    sz = 256
    panel_w = 372
    pad, gap, header_h, footer_h = 24, 24, 86, 86
    width = pad * 2 + panel_w * 2 + gap
    height = header_h + sz + footer_h
    img_off = (panel_w - sz) // 2
    f_tag = _load_font(12, bold=True)
    f_title = _load_font(19, bold=True)
    f_sub = _load_font(12)
    f_lbl = _load_font(14, bold=True)
    f_big = _load_font(17, bold=True)

    stages = [
        ("Stage 1 / 5: Shared Parent State", "parent"),
        ("Stage 2 / 5: Observed Factual Hit (Action a)", "fact"),
        ("Stage 3 / 5: Frozen DINOv3 10x10 Patch Innovation", "changes"),
        ("Stage 4 / 5: Zero-Fork Spatial Retention Gate (0 boxes)", "ratio"),
        ("Stage 5 / 5: Gated Residual vs Actual Alternative (a')", "kept_and_alt"),
    ]

    out_frames: List[np.ndarray] = []
    for stage_label, mode in stages:
        reps = 14 if mode != "kept_and_alt" else 22
        for step_k in range(reps):
            blend = min(1.0, (step_k + 1) / 5.0)
            canvas = Image.new("RGB", (width, height), BG_DARK)
            draw = ImageDraw.Draw(canvas)
            draw.text((pad, 14), "FROZEN DINOV3 ViT-S/16  /  ZERO-ANNOTATION CAUSAL SPATIAL GATE", fill=ACCENT_TEAL, font=f_tag)
            draw.text((pad, 32), stage_label, fill=TEXT_LIGHT, font=f_title)
            draw.text(
                (pad, 60),
                "Left: Hit -> No (alternative misses cube)   |   Right: Hit -> Hit (alternative still hits cube)",
                fill=TEXT_MUTED,
                font=f_sub,
            )

            for col_idx, cf in enumerate(case_frames):
                x = pad + col_idx * (panel_w + gap)
                y = header_h
                if mode == "parent":
                    img = cf["start"]
                elif mode == "fact":
                    img = (1.0 - blend) * cf["start"] + blend * cf["fact"]
                elif mode == "changes":
                    img = _overlay_heatmap(cf["fact"], cf["changes"], energy, 0.0, vmax, 0.72 * blend)
                elif mode == "ratio":
                    img = _overlay_heatmap(cf["fact"], cf["ratio"], retention, 0.0, 1.0, 0.72 * blend)
                else:
                    # Smooth cross-fade from gated residual map to actual alternative outcome
                    if step_k < 10:
                        img = _overlay_heatmap(cf["fact"], cf["kept"], energy, 0.0, vmax, 0.72)
                    else:
                        t_mix = min(1.0, (step_k - 9) / 5.0)
                        kept_im = _overlay_heatmap(cf["fact"], cf["kept"], energy, 0.0, vmax, 0.72)
                        img = (1.0 - t_mix) * kept_im + t_mix * cf["alt"]

                canvas.paste(_to_pil(img), (x + img_off, y))
                b_col = ACCENT_TEAL if col_idx == 0 else ACCENT_AMBER
                draw.rounded_rectangle([x + img_off - 2, y - 2, x + img_off + sz + 2, y + sz + 2], radius=8, outline=b_col, width=2)

                fy = y + sz + 10
                draw.rounded_rectangle([x, fy, x + panel_w, fy + 64], radius=8, fill=CARD_DARK, outline=BORDER, width=1)
                draw.text((x + 10, fy + 8), cf["title"], fill=TEXT_LIGHT, font=f_lbl)
                m = cf["metrics"]
                ret_pct = 100.0 * m["retained_fraction"]
                draw.text(
                    (x + 10, fy + 33),
                    f"Retained: {ret_pct:.1f}%  |  CWM {m['rigid_cwm_error_mm']:.2f}mm -> Gate {m['hmi_0_denoised_error_mm']:.2f}mm",
                    fill=ACCENT_GREEN if col_idx == 0 else ACCENT_AMBER,
                    font=f_sub,
                )
            out_frames.append(np.asarray(canvas, dtype=np.uint8))

    mp4, gif = _encode_video_and_gif(out_frames, out_dir / "demo_03_dinov3_ghost_suppression", fps=10)
    return {"mp4": mp4.name, "gif": gif.name}


def generate_2d_leapbench_animation(out_dir: Path) -> dict:
    """2x2 animated showcase of all four 2D CF-LeapBench paired counterfactual forks."""
    specs = [
        ("drift_boat", {"eddy_length": 2.5}, "DriftBoat (Spatial Eddy L=2.5)"),
        ("gain_reach", {"gain_lambda": 1.0}, "GainReach (Gain Fault lambda=1)"),
        ("contact_push", {"disturbance_mode": "actuator_offset"}, "ContactPush (Hit -> No Switch)"),
        ("wall_bounce", {"eta_policy": 0.15}, "WallBounce (Slotted Reflection)"),
    ]
    rng = np.random.default_rng(7)
    panels = []
    for name, kwargs, title in specs:
        env = ENV_REGISTRY.build(name, image_size=224, **kwargs)
        # Pick an illustrative fork (for contact_push pick Hit->No; for wall_bounce pick a wall hit)
        chosen = None
        for _ in range(80):
            fk = env.sample_coupled_fork(rng)
            if name == "contact_push":
                if fk.outcome_a.info.get("contact") and not fk.outcome_b.info.get("contact"):
                    chosen = fk
                    break
            elif name == "wall_bounce":
                if fk.outcome_a.info.get("hit_wall") and not fk.outcome_b.info.get("hit_wall"):
                    chosen = fk
                    break
            elif name == "gain_reach":
                if float(np.dot(fk.action_a, fk.action_b)) < -0.5:
                    chosen = fk
                    break
            else:
                if float(np.linalg.norm(fk.outcome_a.next_state - fk.outcome_b.next_state)) > 0.35:
                    chosen = fk
                    break
        if chosen is None:
            chosen = env.sample_coupled_fork(rng)

        # Interpolate smooth motion frames from parent -> factual a and parent -> counterfactual a'
        s0 = chosen.parent_state
        sa = chosen.outcome_a.next_state
        sb = chosen.outcome_b.next_state
        seq_a, seq_b = [], []
        for alpha in np.linspace(0.0, 1.0, 12):
            seq_a.append(env.render(state=(1.0 - alpha) * s0 + alpha * sa, size=224))
            seq_b.append(env.render(state=(1.0 - alpha) * s0 + alpha * sb, size=224))
        panels.append((title, seq_a, seq_b))

    sz = 224
    pad, gap, header_h, tile_hdr = 20, 20, 74, 28
    col_w = sz * 2 + 8
    row_h = sz + tile_hdr
    width = pad * 2 + col_w * 2 + gap
    height = header_h + row_h * 2 + gap + pad
    f_tag = _load_font(12, bold=True)
    f_title = _load_font(21, bold=True)
    f_lbl = _load_font(14, bold=True)
    f_sub = _load_font(12)

    frames_out: List[np.ndarray] = []
    n_t = len(panels[0][1])
    timeline = [0] * 6 + list(range(n_t)) + [n_t - 1] * 12
    for t_idx in timeline:
        canvas = Image.new("RGB", (width, height), BG_DARK)
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 12), "CF-LEAPBENCH (2D)  /  EXACT SAME-STATE, SAME-DISTURBANCE FORKS", fill=ACCENT_TEAL, font=f_tag)
        draw.text((pad, 30), "Four Physical Failure Boundaries: Factual (a) vs Counterfactual (a')", fill=TEXT_LIGHT, font=f_title)
        for p_idx, (title, seq_a, seq_b) in enumerate(panels):
            r, c = divmod(p_idx, 2)
            x = pad + c * (col_w + gap)
            y = header_h + r * (row_h + gap)
            draw.text((x, y + 4), title, fill=TEXT_LIGHT, font=f_lbl)
            draw.text((x + col_w - 135, y + 6), "Left: a   |   Right: a'", fill=TEXT_MUTED, font=f_sub)
            canvas.paste(_to_pil(seq_a[t_idx]), (x, y + tile_hdr))
            canvas.paste(_to_pil(seq_b[t_idx]), (x + sz + 8, y + tile_hdr))
            draw.rectangle([x, y + tile_hdr, x + sz, y + tile_hdr + sz], outline=ACCENT_BLUE, width=2)
            draw.rectangle([x + sz + 8, y + tile_hdr, x + sz * 2 + 8, y + tile_hdr + sz], outline=ACCENT_TEAL, width=2)
        frames_out.append(np.asarray(canvas, dtype=np.uint8))

    mp4, gif = _encode_video_and_gif(frames_out, out_dir / "demo_05_cf_leapbench_2d_gallery", fps=12)
    return {"mp4": mp4.name, "gif": gif.name}


def build_html_showcase(root: Path, v5_root: Path, out_dir: Path, meta: dict) -> Path:
    # Copy key static PNGs into out_dir/figures so showcase.html is 100% self-contained
    fig_out = out_dir / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)
    copied_figs = []
    for src_dir, fname, label in [
        (root / "figures", "dinov3_causal_heatmaps.png", "Frozen DINOv3 Zero-Annotation Causal Spatial Gate Heatmaps"),
        (root / "figures", "dinov3_foundation_benchmark.png", "Compact 64×64 vs Frozen DINOv3-ViT-S/16 3-Seed Benchmark"),
        (root / "figures", "unified_v6_control.png", "V6 Unified Label-Free Controller: 5-Env SR, Latency Pareto & Horizon"),
        (root / "figures", "cube_dual_rollout.png", "Dual 3D MuJoCo Replay Strip: Cube-Contact & Cube-Gain"),
        (v5_root / "figures", "comparison.png", "V3 -> V5 Complete 3-Seed Counterfactual Displacement Heatmap"),
        (v5_root / "figures", "fork_scaling.png", "Fork Budget Scaling: Zero-Reset Pseudo-Forks vs Exact Forks"),
    ]:
        src = src_dir / fname
        if src.exists():
            dst = fig_out / fname
            copyfile(src, dst)
            copied_figs.append((f"figures/{fname}", label))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HMI-JEPA V6 — Project Presentation Visual Showcase</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --teal: #14b8a6;
    --blue: #3b82f6;
    --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px 24px 64px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #132a3e 100%);
    border: 1px solid var(--border); border-radius: 16px; padding: 28px 32px; margin-bottom: 28px;
  }}
  .tag {{ color: var(--teal); font-weight: 700; font-size: 12px; letter-spacing: 0.1em; text-transform: uppercase; }}
  h1 {{ margin: 8px 0 8px; font-size: 30px; }}
  .sub {{ color: var(--muted); margin: 0 0 20px; font-size: 15px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }}
  .kpi {{
    background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px;
  }}
  .kpi .val {{ font-size: 24px; font-weight: 800; color: var(--teal); }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  h2 {{
    margin: 34px 0 14px; font-size: 20px; border-left: 4px solid var(--teal); padding-left: 12px;
  }}
  .video-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); gap: 20px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    overflow: hidden; display: flex; flex-direction: column;
  }}
  .card video, .card img {{ width: 100%; height: auto; display: block; background: #0f172a; }}
  .card-body {{ padding: 14px 18px 16px; }}
  .card-title {{ font-weight: 700; font-size: 16px; margin: 0 0 6px; }}
  .card-desc {{ font-size: 13px; color: var(--muted); margin: 0 0 10px; }}
  .links a {{
    display: inline-block; margin-right: 10px; padding: 4px 10px; border-radius: 6px;
    background: var(--card); color: var(--teal); text-decoration: none; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border);
  }}
  .links a:hover {{ border-color: var(--teal); }}
  .fig-grid {{ display: grid; grid-template-columns: 1fr; gap: 20px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div class="tag">HMI-JEPA V6  ·  CV Project Presentation Visual Showcase</div>
    <h1>Breaking the Reset &amp; State-Probe Barriers of Counterfactual Visual World Models</h1>
    <p class="sub">Real 3D MuJoCo OGBench Cube (UR5e) + 2D CF-LeapBench · 3-Seed Paired Benchmarks · Frozen DINOv3 ViT-S/16 Plug-In · 98/98 Tests Passing</p>
    <div class="kpi-grid">
      <div class="kpi"><div class="val">-74%</div><div class="lbl">Frozen DINOv3 3D Ghost Collision RMSE (41.2 → 10.7 mm, 0 Forks, 0.18 ms head)</div></div>
      <div class="kpi"><div class="val">83.1% SR</div><div class="lbl">V6 Unified Label-Free RGB Control (#1 Macro across 5 envs, 3 seeds)</div></div>
      <div class="kpi"><div class="val">0.56 ms</div><div class="lbl">End-to-End RGB B1 Inference (CUDA Graph, p95 0.59 ms, ~1,800 Hz)</div></div>
      <div class="kpi"><div class="val">0 Resets</div><div class="lbl">Persistent-Disturbance Pseudo-Forks beat Random Exact Forks (39.5% vs 34.2%)</div></div>
    </div>
  </div>

  <h2>1. Animated 3D MuJoCo &amp; 2D Counterfactual Demos (MP4 / GIF — Ready for Slides)</h2>
  <div class="video-grid">
    <div class="card">
      <video autoplay loop muted playsinline controls src="{meta['cube_contact']['mp4']}"></video>
      <div class="card-body">
        <div class="card-title">Demo 1 · Real 3D MuJoCo Cube-Contact: CWM ({meta['cube_contact']['cwm_final_mm']} mm) vs V6 Unified ({meta['cube_contact']['v6_final_mm']} mm)</div>
        <div class="card-desc">Unbiased first eligible seed-0 episode under identical unobserved 3D actuator offset (20 mm goal ring).</div>
        <div class="links"><a href="{meta['cube_contact']['mp4']}">MP4</a><a href="{meta['cube_contact']['gif']}">GIF</a></div>
      </div>
    </div>

    <div class="card">
      <video autoplay loop muted playsinline controls src="{meta['cube_gain']['mp4']}"></video>
      <div class="card-body">
        <div class="card-title">Demo 2 · Real 3D MuJoCo Cube-Gain: CWM ({meta['cube_gain']['cwm_final_mm']} mm) vs V6 Unified ({meta['cube_gain']['v6_final_mm']} mm)</div>
        <div class="card-desc">Multiplicative gain fault adaptation across 4 commands using label-free 16D subspace + precision belief (30 mm ring).</div>
        <div class="links"><a href="{meta['cube_gain']['mp4']}">MP4</a><a href="{meta['cube_gain']['gif']}">GIF</a></div>
      </div>
    </div>

    <div class="card">
      <video autoplay loop muted playsinline controls src="{meta['dinov3_heatmap']['mp4']}"></video>
      <div class="card-body">
        <div class="card-title">Demo 3 · Frozen DINOv3 Zero-Annotation Causal Spatial Gate (Hit→No vs Hit→Hit)</div>
        <div class="card-desc">Step-by-step emergence on 10×10 Gram-anchored DINOv3 patch tokens with zero bounding boxes or contact labels.</div>
        <div class="links"><a href="{meta['dinov3_heatmap']['mp4']}">MP4</a><a href="{meta['dinov3_heatmap']['gif']}">GIF</a></div>
      </div>
    </div>

    <div class="card">
      <video autoplay loop muted playsinline controls src="{meta['distractors']['mp4']}"></video>
      <div class="card-body">
        <div class="card-title">Demo 4 · Dynamic Visual Distractors (Clean vs Frame-Independent Texture + Brightness Noise)</div>
        <div class="card-desc">Visualizes why pixel reconstruction (Pixel-AE) collapses while latent JEPA prediction stays robust.</div>
        <div class="links"><a href="{meta['distractors']['mp4']}">MP4</a><a href="{meta['distractors']['gif']}">GIF</a></div>
      </div>
    </div>

    <div class="card" style="grid-column: 1 / -1;">
      <video autoplay loop muted playsinline controls src="{meta['leapbench_2d']['mp4']}"></video>
      <div class="card-body">
        <div class="card-title">Demo 5 · 2D CF-LeapBench: All Four Physical Failure Boundaries (Factual a vs Counterfactual a')</div>
        <div class="card-desc">Exact same-state, same-disturbance paired rollouts across DriftBoat, GainReach (λ=1), ContactPush (Hit→No), and WallBounce.</div>
        <div class="links"><a href="{meta['leapbench_2d']['mp4']}">MP4</a><a href="{meta['leapbench_2d']['gif']}">GIF</a></div>
      </div>
    </div>
  </div>

  <h2>2. High-Resolution Quantitative &amp; Qualitative Presentation Figures</h2>
  <div class="fig-grid">
"""
    for rel_path, label in copied_figs:
        html += f"""    <div class="card">
      <img src="{rel_path}" alt="{label}" />
      <div class="card-body">
        <div class="card-title">{label}</div>
        <div class="links"><a href="{rel_path}">Open Full-Res PNG</a></div>
      </div>
    </div>
"""
    html += """  </div>
</div>
</body>
</html>
"""
    html_path = out_dir / "showcase.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6-root", default="runs/v6_benchmark")
    parser.add_argument("--v5-root", default="runs/v5_benchmark")
    parser.add_argument("--out-dir", default="runs/v6_benchmark/visual_demos")
    args = parser.parse_args()

    v6_root = Path(args.v6_root)
    v5_root = Path(args.v5_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = generate_3d_rollout_demos(v6_root, out_dir)
    meta["dinov3_heatmap"] = generate_dinov3_heatmap_animation(v6_root, out_dir)
    meta["leapbench_2d"] = generate_2d_leapbench_animation(out_dir)
    html_path = build_html_showcase(v6_root, v5_root, out_dir, meta)
    print(f"Generated visual demos and HTML showcase at {html_path}")
    for k, v in meta.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

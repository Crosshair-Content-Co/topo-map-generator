#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
A module for generating a topo-style looping video with benchmarking.
------------------------------------------------------------------------
Author(s): Patrick Long
Organization: Omega Outdoors
Contact: Patrick.Long@crosshaircontent.com
Creation Date: 09/21/2025
------------------------------------------------------------------------
"""

################################ Imports #################################
import os
import shutil
import time
import numpy as np
import matplotlib.pyplot as plt
from moviepy import ImageSequenceClip
from noise import pnoise3

############################### Constants ################################
TMP_DIR = "frames"
OCTAVES = 3
PERSISTENCE = 0.6
LACUNARITY = 1.8
REPEAT_X = 1024
REPEAT_Y = 1024

############################## Functions #################################
def setup_grid(size: int, spacing: float):
    """Create a meshgrid for the noise function."""
    x = np.linspace(0, spacing, size)
    y = np.linspace(0, spacing, size)
    return np.meshgrid(x, y)

def perlin_grid(
        t: int,
        frames: int,
        X,
        Y,
        cycle_length: float,
        speed: float
    ):

    """
    Generate a 2D grid of Perlin noise values with ping-pong progression.
    Vectorized version (faster than explicit loops).
    """

    # Triangle wave progression for first half of ping-pong
    z_val = (t / frames) * 2 * cycle_length * speed
    # progress = (t / frames) * 2
    # if progress <= 1:
    #     z_val = progress * cycle_length * speed
    # else:
    #     z_val = (2 - progress) * cycle_length * speed

    # Vectorized pnoise3 across the whole meshgrid
    pnoise3_vec = np.vectorize(
        lambda x, y: pnoise3(
            x, y, z_val,
            octaves=OCTAVES,
            persistence=PERSISTENCE,
            lacunarity=LACUNARITY,
            repeatx=REPEAT_X,
            repeaty=REPEAT_Y,
            repeatz=cycle_length
        )
    )

    Z = pnoise3_vec(X, Y)

    return Z

def render_frame(
        Z,
        X,
        Y,
        t: int,
        tmp_dir: str,
        contour_levels: int,
        contour_color: str,
        bg_color: str,
        frames:int,
        fig,
        ax
    ):

    """Render a single frame and save as PNG."""

    base = np.linspace(-1.0, 1.0, contour_levels)
    shift = 0.01 * np.sin(2 * np.pi * t / frames)  # animate thresholds
    levels = base + shift

    ax.clear()
    # ax.contourf(X, Y, Z, levels=levels, cmap="Greys", alpha=0.2)
    ax.contour(
        X, Y, Z,
        levels=levels,
        colors=contour_color,
        linewidths=1.0,
        linestyles="solid"
    )

    ax.set_facecolor(bg_color)
    fig.patch.set_facecolor(bg_color)
    ax.axis("off")

    frame_path = os.path.join(tmp_dir, f"frame_{t:06d}.jpeg")
    fig.savefig(frame_path, bbox_inches="tight", pad_inches=0)

def assemble_video(frame_paths, fps: int, out_file: str):
    """Assemble saved frames into a video."""
    start = time.time()
    clip = ImageSequenceClip(frame_paths, fps=fps)
    clip.write_videofile(out_file, codec="libvpx-vp9")
    print(f"⏱ Video assembly took {time.time() - start:.2f} sec")

def generate_topo_video(
        fps: int = 60,
        seconds: int = 5,
        size: int = 300,
        contour_levels: int = 4,
        speed: float = 0.25,
        cycle_length: float = 1,
        noise_spacing: float = 3,
        output_file_name: str = "topo_loop.webm",
        contour_color: str = "#ffffff",
        bg_color: str = "#252525"
    ) -> None:

    """Main generator function for topo-style looping video (with half-frame optimization)."""

    total_start = time.time()
    frames = fps * seconds
    half_frames = frames // 2

    # Setup temporary frame directory
    if os.path.exists(TMP_DIR):
        shutil.rmtree(TMP_DIR)
    os.makedirs(TMP_DIR)

    # Create grid and figure
    X, Y = setup_grid(size, noise_spacing)
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=200) # 1080P

    # Generate only first half of frames
    for t in range(half_frames):
        Z = perlin_grid(t, frames, X, Y, cycle_length, speed)
        render_frame(
            Z,
            X,
            Y,
            t,
            TMP_DIR,
            contour_levels,
            contour_color,
            bg_color,
            frames,
            fig,
            ax
        )

        if t % 10 == 0:
            print(f"Frame {t}/{half_frames}")

    print(f"Generated {half_frames} frames in {time.time() - total_start:.2f} sec")

    # Collect first half
    first_half_paths = [
        os.path.join(TMP_DIR, f)
        for f in sorted(os.listdir(TMP_DIR))
    ]

    # Mirror to create the second half (reversed order, excluding duplicate middle frame)
    full_frame_paths = first_half_paths + list(reversed(first_half_paths[1:-1]))

    # Assemble video
    assemble_video(full_frame_paths, fps, output_file_name)

    # Cleanup
    shutil.rmtree(TMP_DIR)
    print(
        f"Done! Saved topo map loop to {output_file_name} "
        f"(total time: {time.time() - total_start:.2f} sec)"
    )

if __name__ == "__main__":
    generate_topo_video(
        seconds = 10, 
        fps = 30, 
        size = 300,
        speed = 0.28,
        contour_levels = 12
    )

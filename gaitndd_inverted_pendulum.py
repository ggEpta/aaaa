#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Approximate inverted-pendulum gait model for GaitNDD.

PyCharm use:
    1. Edit USER SETTINGS below.
    2. Press Run. No command-line arguments are needed.

Model:
    * During each support phase, the body's centre of mass (COM) is represented
      by a point mass at the end of an equivalent massless support leg.
    * The support foot is a fixed pivot during that phase.
    * At the support transition, the pivot changes to the other foot. A simple
      step-to-step reset is applied, inspired by the inverted-pendulum / dynamic
      walking interpretation discussed by Kuo (2007).
    * GaitNDD .ts timing provides stride and stance durations. Bilateral FSR
      signals weakly refine the estimated support transition.
    * The COM angle is NOT measured in GaitNDD. It is prescribed as a smooth
      template from -amplitude to +amplitude during each support phase.
      Required support moment is calculated from inverse dynamics.

Important:
    This is an explanatory research model, not measured inverse dynamics or a
    validated clinical reconstruction. FSR signals are not force-plate forces.

Dependencies:
    python -m pip install numpy pandas matplotlib pillow

Expected folder layout (or choose it in the folder dialog):
    gait-data/
        control1.ts
        control1.hea
        control1.let
        control1.rit
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd


# =============================================================================
# USER SETTINGS — edit these values, then press Run in PyCharm.
# =============================================================================
DATASET_ROOT = Path(__file__).resolve().parent / "gait-data"

SUBJECT_ID = "control1"       # Examples: control1, park1, hunt1, als1
LEG_TO_START_WITH = "left"    # "left" or "right"
BODY_MASS_KG = 70.0            # Replace with participant's mass, kg
BODY_HEIGHT_M = 1.70           # Replace with participant's height, m
MAX_CYCLES = 30                # 0 = all usable cycles
SKIP_EDGE_CYCLES = 5           # Skip first/last cycles with transition artefacts
SAMPLES_PER_SUPPORT_PHASE = 60

# Approximate inverted-pendulum parameters.
COM_HEIGHT_AS_FRACTION_OF_HEIGHT = 0.53
PENDULUM_ANGLE_AMPLITUDE_DEG = 8.0
SUPPORT_DAMPING_NMS_RAD = 0.8

# FSR only provides a relative contact cue; it is NOT calibrated force.
FSR_TRANSITION_WEIGHT = 0.25

# Animation settings.
ANIMATION_CYCLE_NUMBER = 1
ANIMATION_FRAME_LIMIT = 100
ANIMATION_FPS = 20

# None = save to DATASET_ROOT / "inverted_pendulum_<subject>_<side>"
OUTPUT_DIRECTORY = None
# =============================================================================


TS_COLUMNS = [
    "elapsed_time_s",
    "left_stride_s",
    "right_stride_s",
    "left_swing_s",
    "right_swing_s",
    "left_swing_pct",
    "right_swing_pct",
    "left_stance_s",
    "right_stance_s",
    "left_stance_pct",
    "right_stance_pct",
    "double_support_s",
    "double_support_pct",
]


@dataclass
class PendulumParameters:
    body_mass_kg: float
    body_height_m: float
    com_height_m: float
    inertia_about_support_kg_m2: float
    angle_amplitude_rad: float
    gravity_m_s2: float = 9.81
    support_damping_nms_rad: float = 0.8
    fsr_transition_weight: float = 0.25


def make_parameters() -> PendulumParameters:
    if BODY_MASS_KG <= 0 or BODY_HEIGHT_M <= 0:
        raise ValueError("BODY_MASS_KG и BODY_HEIGHT_M должны быть положительными.")
    if COM_HEIGHT_AS_FRACTION_OF_HEIGHT <= 0:
        raise ValueError("COM_HEIGHT_AS_FRACTION_OF_HEIGHT должен быть положительным.")
    com_height = COM_HEIGHT_AS_FRACTION_OF_HEIGHT * BODY_HEIGHT_M
    # Point-mass inverted pendulum: I about the support pivot = m * l^2.
    return PendulumParameters(
        body_mass_kg=BODY_MASS_KG,
        body_height_m=BODY_HEIGHT_M,
        com_height_m=com_height,
        inertia_about_support_kg_m2=BODY_MASS_KG * com_height**2,
        angle_amplitude_rad=np.deg2rad(PENDULUM_ANGLE_AMPLITUDE_DEG),
        support_damping_nms_rad=SUPPORT_DAMPING_NMS_RAD,
        fsr_transition_weight=float(np.clip(FSR_TRANSITION_WEIGHT, 0.0, 1.0)),
    )


def decode_wfdb_212(path: Path, n_samples: int) -> np.ndarray:
    """Decode one WFDB format-212 file (two signed 12-bit samples / 3 bytes)."""
    packed = np.fromfile(path, dtype=np.uint8)
    expected_bytes = (n_samples // 2) * 3 + (2 if n_samples % 2 else 0)
    if packed.size != expected_bytes:
        raise ValueError(
            f"{path.name}: размер {packed.size} байт, ожидалось {expected_bytes} "
            f"для {n_samples} отсчётов WFDB-212."
        )

    n_pairs = n_samples // 2
    triples = packed[: n_pairs * 3].reshape(-1, 3).astype(np.int32)
    first = triples[:, 0] | ((triples[:, 1] & 0x0F) << 8)
    second = ((triples[:, 1] & 0xF0) << 4) | triples[:, 2]

    def sign_extend_12(values: np.ndarray) -> np.ndarray:
        return np.where(values & 0x800, values - 0x1000, values).astype(np.int16)

    decoded = np.empty(n_samples, dtype=np.int16)
    if n_pairs:
        decoded[0 : 2 * n_pairs : 2] = sign_extend_12(first)
        decoded[1 : 2 * n_pairs : 2] = sign_extend_12(second)
    if n_samples % 2:
        last = int(packed[-2]) | ((int(packed[-1]) & 0x0F) << 8)
        decoded[-1] = sign_extend_12(np.array([last], dtype=np.int32))[0]
    return decoded


def read_fsr_record(header_path: Path) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    """Read bilateral FSR channels described in a WFDB .hea header."""
    lines = [
        line.strip()
        for line in header_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) < 3:
        raise ValueError(f"{header_path.name}: неполный WFDB header.")

    head = lines[0].split()
    if len(head) < 4:
        raise ValueError(f"{header_path.name}: неверная первая строка header.")
    n_channels = int(head[1])
    fs = float(head[2].split("/")[0])
    n_samples = int(head[3])
    if n_channels != 2:
        raise ValueError(f"{header_path.name}: ожидалось 2 канала, получено {n_channels}.")

    channels: dict[str, np.ndarray] = {}
    audit: list[dict[str, Any]] = []
    for channel_index, line in enumerate(lines[1 : 1 + n_channels]):
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"{header_path.name}: неполное описание канала: {line}")
        filename = fields[0]
        fmt_match = re.match(r"\d+", fields[1])
        fmt = int(fmt_match.group(0)) if fmt_match else -1
        if fmt != 212:
            raise ValueError(f"{filename}: ожидался формат 212, найден {fields[1]}.")
        gain_match = re.match(r"([-+]?\d+(?:\.\d+)?)", fields[2])
        if not gain_match:
            raise ValueError(f"{filename}: не удалось прочитать ADC gain.")
        gain = float(gain_match.group(1))
        adc_zero = float(fields[4])
        digital = decode_wfdb_212(header_path.parent / filename, n_samples)
        scaled = (digital.astype(np.float32) - adc_zero) / (gain if gain else 1.0)

        description = " ".join(fields[7:]).lower() if len(fields) > 7 else ""
        low_name = filename.lower()
        if low_name.endswith(".let") or "left" in description:
            side = "left"
        elif low_name.endswith(".rit") or "right" in description:
            side = "right"
        else:
            side = "left" if channel_index == 0 else "right"
        if side in channels:
            raise ValueError(f"{header_path.name}: канал {side} определён дважды.")
        channels[side] = scaled
        audit.append({
            "file": filename,
            "format": fmt,
            "gain": gain,
            "adc_zero": adc_zero,
            "samples": int(digital.size),
            "channel": side,
        })

    if set(channels) != {"left", "right"}:
        raise ValueError(f"{header_path.name}: не удалось определить оба канала .let/.rit.")
    return np.column_stack([channels["left"], channels["right"]]), fs, audit


def read_ts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] != len(TS_COLUMNS):
        raise ValueError(f"{path.name}: ожидалось 13 столбцов .ts, найдено {df.shape[1]}.")
    df.columns = TS_COLUMNS
    for column in TS_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def smooth_signal(values: np.ndarray, window: int = 9) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < 3:
        return values
    window = min(window, len(values) if len(values) % 2 else len(values) - 1)
    kernel = np.ones(window, dtype=float) / window
    pad = window // 2
    return np.convolve(np.pad(values, (pad, pad), mode="edge"), kernel, mode="valid")


def normalize_fsr(signals: np.ndarray) -> np.ndarray:
    """Robustly scale each FSR channel independently to [0, 1]. Not Newtons."""
    result = np.zeros_like(signals, dtype=float)
    for channel in range(signals.shape[1]):
        filtered = smooth_signal(signals[:, channel], 9)
        low, high = np.nanpercentile(filtered, [5, 99])
        if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-8:
            result[:, channel] = 0.0
        else:
            result[:, channel] = np.clip((filtered - low) / (high - low), 0.0, 1.0)
    return result


def make_cycles(ts: pd.DataFrame, starting_side: str, max_cycles: int, skip_edges: int) -> list[dict[str, Any]]:
    elapsed = ts["elapsed_time_s"].to_numpy(dtype=float)
    stride_column = f"{starting_side}_stride_s"
    stance_column = f"{starting_side}_stance_s"
    swing_column = f"{starting_side}_swing_s"
    cycles: list[dict[str, Any]] = []

    for row_index in range(1, len(ts)):
        t0, t1 = elapsed[row_index - 1], elapsed[row_index]
        duration = t1 - t0
        row = ts.iloc[row_index]
        expected_stride = float(row[stride_column])
        stance = float(row[stance_column])
        swing = float(row[swing_column])
        if not all(np.isfinite(value) for value in (t0, t1, duration, expected_stride)):
            continue
        if duration <= 0 or expected_stride <= 0:
            continue
        if abs(duration - expected_stride) > max(0.15, 0.15 * expected_stride):
            continue
        if not np.isfinite(stance) or stance <= 0:
            continue
        if not np.isfinite(swing) or swing <= 0:
            swing = duration - stance
        if swing <= 0:
            continue
        total_phase = stance + swing
        stance = duration * stance / total_phase
        swing = duration - stance
        double_support = float(row["double_support_s"])
        if not np.isfinite(double_support) or double_support < 0:
            double_support = 0.0
        cycles.append({
            "source_row": row_index,
            "t0": float(t0),
            "t1": float(t1),
            "duration": float(duration),
            "stance_s": float(stance),
            "swing_s": float(swing),
            "double_support_s": float(double_support),
        })

    if skip_edges > 0 and len(cycles) > 2 * skip_edges:
        cycles = cycles[skip_edges:-skip_edges]
    elif skip_edges > 0:
        cycles = []
    if max_cycles > 0:
        cycles = cycles[:max_cycles]
    return cycles


def find_fsr_transition(
    t0: float,
    t1: float,
    expected_switch: float,
    fsr_time: np.ndarray,
    fsr_norm: np.ndarray,
    starting_side: str,
) -> float | None:
    """Find dominance crossover from the starting foot to the opposite foot."""
    start_index = 0 if starting_side == "left" else 1
    other_index = 1 - start_index
    duration = t1 - t0
    search_lo = max(t0 + 0.20 * duration, expected_switch - 0.18 * duration)
    search_hi = min(t1 - 0.10 * duration, expected_switch + 0.18 * duration)
    if search_hi <= search_lo:
        return None

    sample_times = np.linspace(search_lo, search_hi, 181)
    start_signal = np.interp(sample_times, fsr_time, fsr_norm[:, start_index])
    other_signal = np.interp(sample_times, fsr_time, fsr_norm[:, other_index])
    difference = smooth_signal(start_signal - other_signal, window=7)
    candidates: list[float] = []
    for index in range(len(difference) - 1):
        if difference[index] >= 0.0 and difference[index + 1] < 0.0:
            fraction = difference[index] / (difference[index] - difference[index + 1] + 1e-12)
            candidates.append(float(sample_times[index] + fraction * (sample_times[index + 1] - sample_times[index])))
    if not candidates:
        return None
    return min(candidates, key=lambda value: abs(value - expected_switch))


def angle_template(local_time: np.ndarray, duration: float, amplitude: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth pendulum sweep from -amplitude to +amplitude during one support phase."""
    safe_duration = max(duration, 1e-8)
    phase = np.clip(local_time / safe_duration, 0.0, 1.0)
    # theta = -A*cos(pi*u), so the COM moves from behind the support pivot,
    # passes above it, and moves ahead of it. Derivatives are analytic.
    theta = -amplitude * np.cos(np.pi * phase)
    theta_dot = amplitude * np.pi / safe_duration * np.sin(np.pi * phase)
    theta_ddot = amplitude * np.pi**2 / safe_duration**2 * np.cos(np.pi * phase)
    return theta, theta_dot, theta_ddot


def calculate_pendulum_phase(
    t_start: float,
    duration: float,
    support_side: str,
    support_foot_x: float,
    cycle_number: int,
    phase_name: str,
    fsr_time: np.ndarray,
    fsr_norm: np.ndarray,
    p: PendulumParameters,
    samples: int,
) -> tuple[list[dict[str, Any]], float]:
    count = max(15, samples)
    local_time = np.linspace(0.0, duration, count)
    theta, theta_dot, theta_ddot = angle_template(local_time, duration, p.angle_amplitude_rad)

    com_x = support_foot_x + p.com_height_m * np.sin(theta)
    com_y = p.com_height_m * np.cos(theta)
    inertia = p.inertia_about_support_kg_m2
    mass = p.body_mass_kg
    g = p.gravity_m_s2
    # Inverted-pendulum equation about the support pivot:
    # I*theta_ddot - m*g*l*sin(theta) + B*theta_dot = M_support.
    support_moment = (
        inertia * theta_ddot
        - mass * g * p.com_height_m * np.sin(theta)
        + p.support_damping_nms_rad * theta_dot
    )
    kinetic = 0.5 * inertia * theta_dot**2
    # COM is above the support pivot: gravitational potential = m*g*y = m*g*l*cos(theta).
    potential = mass * g * p.com_height_m * np.cos(theta)
    mechanical = kinetic + potential

    support_index = 0 if support_side == "left" else 1
    other_index = 1 - support_index
    absolute_time = t_start + local_time
    fsr_left = np.interp(absolute_time, fsr_time, fsr_norm[:, 0])
    fsr_right = np.interp(absolute_time, fsr_time, fsr_norm[:, 1])
    support_fsr = fsr_left if support_index == 0 else fsr_right
    other_fsr = fsr_right if support_index == 0 else fsr_left

    rows: list[dict[str, Any]] = []
    for index in range(count):
        rows.append({
            "time_s": float(absolute_time[index]),
            "cycle_number": int(cycle_number),
            "phase": phase_name,
            "support_leg": support_side,
            "pendulum_angle_rad": float(theta[index]),
            "pendulum_angle_deg": float(np.degrees(theta[index])),
            "angular_velocity_rad_s": float(theta_dot[index]),
            "angular_acceleration_rad_s2": float(theta_ddot[index]),
            "com_x_m": float(com_x[index]),
            "com_y_m": float(com_y[index]),
            "support_foot_x_m": float(support_foot_x),
            "support_moment_model_Nm": float(support_moment[index]),
            "kinetic_energy_J": float(kinetic[index]),
            "potential_energy_J": float(potential[index]),
            "mechanical_energy_J": float(mechanical[index]),
            "fsr_left_norm": float(fsr_left[index]),
            "fsr_right_norm": float(fsr_right[index]),
            "fsr_support_norm": float(support_fsr[index]),
            "fsr_other_norm": float(other_fsr[index]),
        })

    # Idealized step length that preserves COM horizontal position when the
    # pivot changes from theta=+A to theta=-A.
    step_length = 2.0 * p.com_height_m * np.sin(p.angle_amplitude_rad)
    next_support_foot_x = support_foot_x + step_length
    return rows, float(next_support_foot_x)


def simulate(
    cycles: list[dict[str, Any]],
    starting_side: str,
    fsr_time: np.ndarray,
    fsr_norm: np.ndarray,
    p: PendulumParameters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not cycles:
        raise ValueError("Не найдено пригодных stride-окон в .ts.")

    current_foot_x = 0.0
    records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    other_side = "right" if starting_side == "left" else "left"

    for cycle_number, cycle in enumerate(cycles, start=1):
        t0, t1 = cycle["t0"], cycle["t1"]
        duration = cycle["duration"]
        # Approximate transfer during terminal double support: the .ts total
        # double-support interval is split into two approximately equal parts.
        expected_support_duration = cycle["stance_s"] - 0.5 * cycle["double_support_s"]
        expected_support_duration = float(np.clip(expected_support_duration, 0.20 * duration, 0.80 * duration))
        expected_switch = t0 + expected_support_duration

        fsr_switch = find_fsr_transition(
            t0, t1, expected_switch, fsr_time, fsr_norm, starting_side
        )
        switch_time = expected_switch
        switch_source = "ts_only"
        if fsr_switch is not None:
            fsr_weight = p.fsr_transition_weight
            switch_time = (1.0 - fsr_weight) * expected_switch + fsr_weight * fsr_switch
            switch_source = "ts+fsr_blend"
        switch_time = float(np.clip(switch_time, t0 + 0.20 * duration, t1 - 0.20 * duration))

        first_duration = switch_time - t0
        second_duration = t1 - switch_time

        first_rows, next_foot_x = calculate_pendulum_phase(
            t_start=t0,
            duration=first_duration,
            support_side=starting_side,
            support_foot_x=current_foot_x,
            cycle_number=cycle_number,
            phase_name=f"{starting_side}_support",
            fsr_time=fsr_time,
            fsr_norm=fsr_norm,
            p=p,
            samples=SAMPLES_PER_SUPPORT_PHASE,
        )
        records.extend(first_rows)

        second_rows, next_next_foot_x = calculate_pendulum_phase(
            t_start=switch_time,
            duration=second_duration,
            support_side=other_side,
            support_foot_x=next_foot_x,
            cycle_number=cycle_number,
            phase_name=f"{other_side}_support",
            fsr_time=fsr_time,
            fsr_norm=fsr_norm,
            p=p,
            samples=SAMPLES_PER_SUPPORT_PHASE,
        )
        records.extend(second_rows)

        cycle_rows = first_rows + second_rows
        summaries.append({
            "cycle_number": cycle_number,
            "source_row_in_ts": cycle["source_row"],
            "start_time_s": t0,
            "end_time_s": t1,
            "stride_duration_s": duration,
            "initial_leg_stance_from_ts_s": cycle["stance_s"],
            "double_support_from_ts_s": cycle["double_support_s"],
            "support_transition_time_s": switch_time,
            "support_transition_source": switch_source,
            "support_transition_ts_estimate_s": expected_switch,
            "support_transition_fsr_estimate_s": fsr_switch,
            "first_support_duration_s": first_duration,
            "second_support_duration_s": second_duration,
            "idealized_step_length_m": 2.0 * p.com_height_m * np.sin(p.angle_amplitude_rad),
            "max_abs_support_moment_Nm": float(max(abs(row["support_moment_model_Nm"]) for row in cycle_rows)),
            "mechanical_energy_start_J": float(cycle_rows[0]["mechanical_energy_J"]),
            "mechanical_energy_end_J": float(cycle_rows[-1]["mechanical_energy_J"]),
        })
        # The next same-side stride starts at the same left/right support
        # location advanced by two idealized steps.
        current_foot_x = next_next_foot_x

    return pd.DataFrame(records), pd.DataFrame(summaries)


def save_plots(data: pd.DataFrame, out_dir: Path, subject: str) -> None:
    time = data["time_s"].to_numpy(dtype=float)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(time, data["pendulum_angle_deg"], label="Угол обратного маятника")
    axes[0].set_ylabel("Угол, град")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(time, data["com_x_m"], label="COM x")
    axes[1].plot(time, data["com_y_m"], label="COM y")
    axes[1].set_ylabel("Координата COM, м")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].plot(time, data["fsr_support_norm"], label="FSR опорной стопы")
    axes[2].plot(time, data["fsr_other_norm"], label="FSR другой стопы")
    axes[2].set_ylabel("FSR, относит. ед.")
    axes[2].set_xlabel("Время, с")
    axes[2].grid(alpha=0.25)
    axes[2].legend()
    fig.suptitle(f"Обратный маятник — GaitNDD, {subject}")
    fig.tight_layout()
    fig.savefig(out_dir / "01_pendulum_angle_com_fsr.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(time, data["support_moment_model_Nm"], label="Требуемый момент в опоре (модель)")
    axes[0].set_ylabel("Момент, Н·м")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(time, data["kinetic_energy_J"], label="Кинетическая")
    axes[1].plot(time, data["potential_energy_J"], label="Потенциальная")
    axes[1].plot(time, data["mechanical_energy_J"], label="Полная механическая")
    axes[1].set_ylabel("Энергия, Дж")
    axes[1].set_xlabel("Время, с")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle(f"Момент и энергия обратного маятника — {subject}")
    fig.tight_layout()
    fig.savefig(out_dir / "02_pendulum_moment_energy.png", dpi=170)
    plt.close(fig)


def save_animation(data: pd.DataFrame, p: PendulumParameters, out_dir: Path, subject: str) -> Path:
    """Create a GIF showing the COM pendulum and alternating support foot."""
    if data.empty:
        raise ValueError("Нельзя создать GIF: данные модели пусты.")
    cycle_ids = sorted(data["cycle_number"].dropna().astype(int).unique().tolist())
    chosen_cycle = ANIMATION_CYCLE_NUMBER if ANIMATION_CYCLE_NUMBER in cycle_ids else cycle_ids[0]
    animation_data = data.loc[data["cycle_number"] == chosen_cycle].copy().reset_index(drop=True)
    if len(animation_data) > max(2, ANIMATION_FRAME_LIMIT):
        indices = np.linspace(0, len(animation_data) - 1, max(2, ANIMATION_FRAME_LIMIT)).round().astype(int)
        animation_data = animation_data.iloc[indices].reset_index(drop=True)

    time = animation_data["time_s"].to_numpy(dtype=float)
    theta = animation_data["pendulum_angle_rad"].to_numpy(dtype=float)
    support_x = animation_data["support_foot_x_m"].to_numpy(dtype=float)
    com_x = animation_data["com_x_m"].to_numpy(dtype=float)
    com_y = animation_data["com_y_m"].to_numpy(dtype=float)
    fsr_left = animation_data["fsr_left_norm"].to_numpy(dtype=float)
    fsr_right = animation_data["fsr_right_norm"].to_numpy(dtype=float)
    support_labels = animation_data["support_leg"].astype(str).to_numpy()

    total_length = 1.5 * p.com_height_m
    x_min = float(np.min(support_x) - 0.65 * total_length)
    x_max = float(np.max(support_x) + 0.65 * total_length)
    if x_max - x_min < 0.8:
        x_min, x_max = -0.5, 0.5

    fig = plt.figure(figsize=(12, 6.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.25)
    ax_model = fig.add_subplot(grid[0, 0])
    ax_fsr = fig.add_subplot(grid[0, 1])

    ax_model.set_xlim(x_min, x_max)
    ax_model.set_ylim(-0.10 * p.body_height_m, 1.35 * p.body_height_m)
    ax_model.set_aspect("equal", adjustable="box")
    ax_model.axhline(0.0, color="0.35", linewidth=1.2)
    ax_model.set_xlabel("Горизонтальная координата, м")
    ax_model.set_ylabel("Высота, м")
    ax_model.set_title("Обратный маятник: опорная нога и центр масс")
    ax_model.grid(alpha=0.2)

    pivot_point, = ax_model.plot([], [], marker="s", markersize=9, linestyle="None", label="Опорная стопа")
    pendulum_line, = ax_model.plot([], [], linewidth=6, solid_capstyle="round", label="Эквивалентный маятник")
    com_point, = ax_model.plot([], [], marker="o", markersize=11, linestyle="None", label="Центр масс")
    torso_line, = ax_model.plot([], [], linewidth=4, solid_capstyle="round", label="Условное положение туловища")
    head_point, = ax_model.plot([], [], marker="o", markersize=10, linestyle="None")
    time_label = ax_model.text(0.03, 0.97, "", transform=ax_model.transAxes, va="top", ha="left",
                               bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "0.8"})
    ax_model.legend(loc="lower right", fontsize=8)

    ax_fsr.plot(time, fsr_left, label="FSR левая стопа")
    ax_fsr.plot(time, fsr_right, label="FSR правая стопа")
    ax_fsr.set_xlim(float(time[0]), float(time[-1]) if time[-1] > time[0] else float(time[0] + 1e-3))
    ax_fsr.set_ylim(-0.05, 1.08)
    ax_fsr.set_xlabel("Время, с")
    ax_fsr.set_ylabel("Нормированный сигнал")
    ax_fsr.set_title("Сигналы FSR")
    ax_fsr.grid(alpha=0.25)
    ax_fsr.legend(loc="upper right", fontsize=8)
    cursor = ax_fsr.axvline(float(time[0]), color="black", linestyle="--", linewidth=1.2)
    left_support_dot, = ax_fsr.plot([], [], marker="o", markersize=8, linestyle="None",
                                    label="Текущая опора: левая")
    right_support_dot, = ax_fsr.plot([], [], marker="s", markersize=7, linestyle="None",
                                     label="Текущая опора: правая")

    fig.suptitle(
        f"GaitNDD — обратный маятник, {subject}, цикл {chosen_cycle}\n"
        "Угол COM задан модельным шаблоном, FSR используется для фаз опоры",
        fontsize=11,
    )

    def init() -> tuple[Any, ...]:
        for artist in (pivot_point, pendulum_line, com_point, torso_line, head_point):
            artist.set_data([], [])
        cursor.set_xdata([time[0], time[0]])
        left_support_dot.set_data([], [])
        right_support_dot.set_data([], [])
        time_label.set_text("")
        return (pivot_point, pendulum_line, com_point, torso_line, head_point,
                cursor, left_support_dot, right_support_dot, time_label)

    def update(frame: int) -> tuple[Any, ...]:
        px = float(support_x[frame])
        cx = float(com_x[frame])
        cy = float(com_y[frame])
        # The COM is the endpoint of the equivalent inverted pendulum. The
        # short vertical torso/head sketch is for visual orientation only.
        torso_height = 0.25 * p.body_height_m
        pivot_point.set_data([px], [0.0])
        pendulum_line.set_data([px, cx], [0.0, cy])
        com_point.set_data([cx], [cy])
        torso_line.set_data([cx, cx], [cy, cy + torso_height])
        head_point.set_data([cx], [cy + torso_height + 0.035 * p.body_height_m])
        cursor.set_xdata([time[frame], time[frame]])
        if support_labels[frame] == "left":
            left_support_dot.set_data([time[frame]], [fsr_left[frame]])
            right_support_dot.set_data([], [])
        else:
            left_support_dot.set_data([], [])
            right_support_dot.set_data([time[frame]], [fsr_right[frame]])
        time_label.set_text(
            f"t = {time[frame]:.2f} с\n"
            f"Опора: {support_labels[frame]}\n"
            f"Угол = {np.degrees(theta[frame]):.1f}°"
        )
        return (pivot_point, pendulum_line, com_point, torso_line, head_point,
                cursor, left_support_dot, right_support_dot, time_label)

    animation = FuncAnimation(
        fig,
        update,
        frames=len(animation_data),
        init_func=init,
        interval=1000.0 / max(1, int(ANIMATION_FPS)),
        blit=True,
    )
    gif_path = out_dir / "03_inverted_pendulum_animation.gif"
    try:
        animation.save(gif_path, writer=PillowWriter(fps=max(1, int(ANIMATION_FPS))), dpi=100)
    except Exception as exc:
        plt.close(fig)
        raise RuntimeError(
            "Не удалось сохранить GIF. Установи Pillow: python -m pip install pillow"
        ) from exc
    plt.close(fig)
    return gif_path


def choose_dataset_folder(default_folder: Path) -> Path:
    """Use configured folder; otherwise show a folder picker."""
    if default_folder.exists():
        return default_folder.expanduser().resolve()
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            title="Выберите распакованную папку GaitNDD (внутри должны быть .ts и .hea)",
            initialdir=str(Path.home()),
        )
        root.destroy()
        if selected:
            return Path(selected).expanduser().resolve()
    except Exception as exc:
        raise RuntimeError(
            "Не удалось открыть окно выбора папки. Укажи путь в DATASET_ROOT в начале файла."
        ) from exc
    raise FileNotFoundError(
        f"Папка датасета не найдена: {default_folder}\n"
        "Выбор папки отменён. Укажи путь в DATASET_ROOT или выбери её при следующем запуске."
    )


def main() -> int:
    root = choose_dataset_folder(DATASET_ROOT)
    subject = SUBJECT_ID.strip().lower()
    starting_side = LEG_TO_START_WITH.strip().lower()
    if starting_side not in {"left", "right"}:
        raise ValueError('LEG_TO_START_WITH должен быть "left" или "right".')
    if not subject:
        raise ValueError("SUBJECT_ID не должен быть пустым.")
    if subject == "hunt20":
        raise ValueError(
            "hunt20 исключён из стандартного анализа из-за документированного отказа правого FSR. "
            "Не рекомендуется использовать эту запись для двустороннего анализа опоры."
        )

    ts_candidates = sorted(root.rglob(f"{subject}.ts"))
    if not ts_candidates:
        raise FileNotFoundError(f"Не найден {subject}.ts внутри папки:\n{root}")
    ts_path = ts_candidates[0]
    header_path = ts_path.with_suffix(".hea")
    if not header_path.exists():
        raise FileNotFoundError(f"Не найден соответствующий header: {header_path}")

    print("=" * 68)
    print("GaitNDD — приближённая модель обратного маятника")
    print("=" * 68)
    print(f"Датасет: {root}")
    print(f"Участник: {subject}; первая опорная нога: {starting_side}")
    print("[1/5] Читаю временные характеристики .ts...")
    ts = read_ts(ts_path)
    print(f"      Строк в .ts: {len(ts)}")

    print("[2/5] Читаю сигналы FSR...")
    raw_fsr, sample_rate, channel_audit = read_fsr_record(header_path)
    fsr_norm = normalize_fsr(raw_fsr)
    fsr_time = np.arange(len(raw_fsr), dtype=float) / sample_rate
    print(f"      Частота: {sample_rate:g} Гц; отсчётов: {len(raw_fsr)}")

    cycles = make_cycles(ts, starting_side, MAX_CYCLES, SKIP_EDGE_CYCLES)
    if not cycles:
        raise RuntimeError(
            "После проверки .ts не осталось пригодных циклов. Уменьши SKIP_EDGE_CYCLES, "
            "например до 0, или проверь запись."
        )

    params = make_parameters()
    output_dir = (
        Path(OUTPUT_DIRECTORY).expanduser().resolve()
        if OUTPUT_DIRECTORY is not None
        else root / f"inverted_pendulum_{subject}_{starting_side}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[3/5] Рассчитываю {len(cycles)} циклов...")
    timeseries, summary = simulate(cycles, starting_side, fsr_time, fsr_norm, params)
    if timeseries.empty:
        raise RuntimeError("Модель не сформировала временной ряд.")

    timeseries.to_csv(output_dir / "inverted_pendulum_timeseries.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "inverted_pendulum_cycle_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(channel_audit).to_csv(output_dir / "fsr_header_audit.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "subject_id": subject,
        "starting_support_leg": starting_side,
        "input_ts": str(ts_path),
        "input_header": str(header_path),
        "fsr_sampling_frequency_hz": sample_rate,
        "number_of_cycles_simulated": int(len(cycles)),
        "number_of_output_rows": int(len(timeseries)),
        "model": "single-link inverted pendulum with alternating fixed support pivots",
        "parameters": asdict(params),
        "assumptions_and_limits": [
            "The body is represented by a point mass at the COM connected to the support foot by an equivalent massless leg.",
            "COM height and body mass are approximate; GaitNDD does not provide subject-specific COM measurements.",
            "Pendulum angle is not measured in GaitNDD. A smooth prescribed trajectory from -A to +A is used during each support phase.",
            "The support transition is primarily estimated from .ts stance/double-support timing, weakly blended with normalized FSR dominance crossover.",
            "FSR channels are scaled independently to [0,1]; they are not forces in Newtons and are not used as ground-reaction forces.",
            "At each step-to-step transition, the support pivot advances by 2*l*sin(A) to keep the idealized COM position continuous.",
            "The reported support moment is inverse dynamics for the prescribed angle trajectory, not a measured ankle or hip joint moment.",
            "The model is inspired by the inverted-pendulum and step-to-step transition concepts; it is not a full reproduction of Kuo (2007).",
            "No clinical interpretation is intended; validate and calibrate before quantitative biomechanical conclusions.",
        ],
    }
    (output_dir / "model_assumptions.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("[4/5] Сохраняю графики...")
    save_plots(timeseries, output_dir, subject)
    print("[5/5] Создаю GIF-анимацию...")
    gif_path = save_animation(timeseries, params, output_dir, subject)

    print("\nГотово! Результаты сохранены в:")
    print(output_dir)
    print("Файлы:")
    for filename in [
        "inverted_pendulum_timeseries.csv",
        "inverted_pendulum_cycle_summary.csv",
        "fsr_header_audit.csv",
        "01_pendulum_angle_com_fsr.png",
        "02_pendulum_moment_energy.png",
        gif_path.name,
        "model_assumptions.json",
    ]:
        print(f"  - {filename}")
    print("\nВАЖНО: угол COM задан приближённым шаблоном; FSR не измеряет углы или суставные моменты.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"\nОШИБКА: {error}", file=sys.stderr)
        raise

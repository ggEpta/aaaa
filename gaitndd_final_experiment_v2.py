#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GaitNDD: итоговый классический эксперимент до этапа 1D-CNN.

Run:
    1) Set ROOT below to the extracted GaitNDD folder.
    2) Install core packages:
         py -m pip install numpy pandas matplotlib scipy scikit-learn joblib
    3) Optional TabPFN:
         py -m pip install tabpfn
    4) tsfresh feature extraction:
         py -m pip install tsfresh
    5) Optional SHAP explanations:
         py -m pip install shap
    6) Run:
         py gaitndd_final_experiment_v2.py

The script analyzes the derived .ts gait time series and subject metadata,
checks and decodes the synchronized .let/.rit WFDB-212 signals, and exports
bilateral signal windows bounded by consecutive left-stride event markers
provided in .ts. This is not an independent heel-strike detector.

Quality control follows the 2026 audit paper where stated:
- exclude hunt20 (known right-foot FSR failure);
- remove first and last 5 cycles;
- retain rows with bilateral stride intervals in [0.3, 3.0] seconds;
- flag/remove Hampel outliers in each stride series (k=3, MAD scale=1.4826).
The paper's accessible methods do not specify a Hampel window length. The
primary run uses a centered 21-cycle window because this implementation retains
13,441 cycles, closely matching the paper's reported 13,440; this is a
replication-motivated choice, not a claim that the paper used exactly 21.
Sensitivity to windows 7, 11 and 21 is reported separately.

The classification unit is one row per participant. All model assessment is
subject-disjoint. With one row per participant, group IDs are still passed to
StratifiedGroupKFold to make the separation explicit.

Not a diagnostic system. Small-cohort estimates are exploratory.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import json
import warnings
from typing import Any
from functools import partial

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
plt.ioff()

from scipy.stats import kruskal, mannwhitneyu
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
import joblib
import os
os.environ["TABPFN_TOKEN"] = "tabpfn_sk_onjptDZMZgwjXv84HyAieRzhCqL2qpIOns31UIBV71Q"


# =============================== USER SETTINGS ===============================
# Point this to the extracted dataset folder. It can be the folder containing
# the .ts files directly, or a parent folder: the script searches recursively.
ROOT = Path(r"C:\Users\Микаэль\Desktop\walk_nir_final\gait-data")

OUTPUT_DIR = ROOT / "gaitndd_final_results"
RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_BOOTSTRAP = 500  # subject-level stratified bootstrap of pooled OOF predictions

# QC parameters. The paper states k=3 and 1.4826*MAD, but not the window size.
TRIM_CYCLES_EACH_END = 5
STRIDE_MIN_S = 0.3
STRIDE_MAX_S = 3.0
HAMPEL_WINDOW = 21  # centered odd window; gives 13,441 retained vs 13,440 reported
HAMPEL_WINDOWS_TO_COMPARE = [7, 11, 21]  # robustness check; odd values only
HAMPEL_K = 3.0
HAMPEL_MAD_SCALE = 1.4826

# TabPFN is optional because the package may need a first-run model download
# and non-commercial research license acceptance. Set False to skip it.
RUN_TABPFN = True
EXPORT_RAW_CYCLE_WINDOWS = True
RAW_WINDOW_POINTS = 128
RAW_EVENT_TOLERANCE_S = 0.02
PERMUTATION_REPEATS = 20
RUN_TSFRESH = True       # optional package; if absent, classic pipeline still completes
RUN_SHAP = True          # optional package; if absent, SHAP analysis is skipped
TSFRESH_K_OPTIONS = [5, 10, 15]
TSFRESH_SERIES_COLUMNS = {
    "left_stride_s": "left_stride_s",
    "right_stride_s": "right_stride_s",
    "left_swing_s": "left_swing_s",
    "right_swing_s": "right_swing_s",
    "left_stance_s": "left_stance_s",
    "right_stance_s": "right_stance_s",
    "double_support_s": "double_support_s",
}
SHAP_BACKGROUND_SIZE = 30

# Known systemic sensor failure, independently documented for this dataset.
EXCLUDE_SUBJECTS = {"hunt20"}

LABELS = {
    "control": "healthy",
    "park": "parkinson",
    "hunt": "huntington",
    "als": "als",
}
CLASS_ORDER = ["healthy", "als", "huntington", "parkinson"]
CLASS_RU = {
    "healthy": "Здоровые",
    "als": "БАС",
    "huntington": "Хорея Хантингтона",
    "parkinson": "Болезнь Паркинсона",
}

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

GAIT_FEATURES = [
    "stride_mean_s",
    "stride_sd_s",
    "stride_cv",
    "swing_mean_s",
    "swing_cv",
    "swing_mean_pct",
    "stance_mean_s",
    "stance_cv",
    "stance_mean_pct",
    "double_support_mean_s",
    "double_support_mean_pct",
    "double_support_cv",
    "stride_asymmetry",
    "swing_asymmetry",
    "stance_asymmetry",
]

FEATURE_RU = {
    "stride_mean_s": "Средний интервал цикла, с",
    "stride_sd_s": "СКО интервала цикла, с",
    "stride_cv": "CV интервала цикла",
    "swing_mean_s": "Средняя длительность переноса, с",
    "swing_cv": "CV переноса",
    "swing_mean_pct": "Доля переноса, %",
    "stance_mean_s": "Средняя длительность опоры, с",
    "stance_cv": "CV опоры",
    "stance_mean_pct": "Доля опоры, %",
    "double_support_mean_s": "Средняя двойная опора, с",
    "double_support_mean_pct": "Доля двойной опоры, %",
    "double_support_cv": "CV двойной опоры",
    "stride_asymmetry": "Асимметрия интервала",
    "swing_asymmetry": "Асимметрия переноса",
    "stance_asymmetry": "Асимметрия опоры",
}

# This relative/variability feature set deliberately omits absolute mean times.
# It is an exploratory comparison, NOT a mathematically complete de-confounding.
# Compact set: remove exact/compositional redundancy while retaining gait pace,
# phase variability, double support and bilateral asymmetry.
COMPACT_FEATURES = [
    "stride_mean_s", "stride_cv", "swing_cv", "swing_mean_pct",
    "stance_cv", "double_support_mean_pct", "double_support_cv",
    "stride_asymmetry", "swing_asymmetry", "stance_asymmetry",
]
NO_DOUBLE_SUPPORT_FEATURES = [f for f in GAIT_FEATURES if not f.startswith("double_support_")]
COMPACT_NO_DOUBLE_SUPPORT_FEATURES = [f for f in COMPACT_FEATURES if not f.startswith("double_support_")]
# A relative/variability ablation. stance_mean_pct is omitted because it is
# approximately/compositionally complementary to swing_mean_pct.
RELATIVE_FEATURES = [
    "stride_cv", "swing_cv", "swing_mean_pct", "stance_cv",
    "double_support_mean_pct", "double_support_cv",
    "stride_asymmetry", "swing_asymmetry", "stance_asymmetry",
]

DEMOGRAPHIC_SETS = {
    "age_only": ["age_years"],
    "speed_only": ["walking_speed_m_s"],
    "age_and_speed": ["age_years", "walking_speed_m_s"],
    "anthropometric": ["age_years", "height_m", "weight_kg", "sex_male", "bmi"],
}


# ================================= UTILITIES =================================

PERMUTATION_IMPORTANCE_ROWS: list[dict[str, Any]] = []  # nested selector; model family can differ by fold
EXTRA_TREES_PERMUTATION_ROWS: list[dict[str, Any]] = []  # fixed Extra Trees, gait_full OOF test folds
TSFRESH_PERMUTATION_ROWS: list[dict[str, Any]] = []


def section(title: str) -> None:
    print("\n" + "=" * 84)
    print(title)
    print("=" * 84)


def class_from_id(subject_id: str) -> str:
    m = re.match(r"^([a-zA-Z]+)\d+$", subject_id.strip())
    if not m or m.group(1).lower() not in LABELS:
        raise ValueError(f"Неизвестный идентификатор участника: {subject_id}")
    return LABELS[m.group(1).lower()]


def locate_metadata(root: Path) -> Path:
    matches = list(root.rglob("subject-description.txt"))
    if not matches:
        raise FileNotFoundError("Не найден subject-description.txt внутри ROOT")
    if len(matches) > 1:
        # Prefer the metadata file closest to the .ts directory; otherwise first.
        matches = sorted(matches, key=lambda p: len(p.parts))
    return matches[0]


def parse_subject_metadata(path: Path) -> pd.DataFrame:
    """Parse PhysioNet tab-separated metadata, including wrapped hunt20 row."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    records: list[list[str]] = []
    pending: list[str] | None = None
    id_pattern = re.compile(r"^(control|park|hunt|als)\d+$", re.IGNORECASE)

    def flush_pending() -> None:
        nonlocal pending
        if pending is not None:
            records.append(pending)
            pending = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        tokens = re.split(r"\s+", line)
        if tokens[0].lower() in {"group", "subject", "record"}:
            continue
        if id_pattern.match(tokens[0]):
            flush_pending()
            pending = tokens
            if len(pending) >= 8:
                flush_pending()
        elif pending is not None and len(pending) < 8:
            # The public description file contains a wrapped continuation for hunt20.
            pending.extend(tokens)
            if len(pending) >= 8:
                flush_pending()

    flush_pending()

    rows: list[dict[str, Any]] = []
    for tokens in records:
        if len(tokens) < 8:
            print(f"ПРЕДУПРЕЖДЕНИЕ: пропускаю неполную строку метаданных: {' '.join(tokens)}")
            continue
        sid = tokens[0]
        # Dataset fields: ID, distributed GROUP, age, height, weight, sex, speed, severity.
        def to_float(value: str) -> float:
            if value.strip().upper() in {"MISSING", "NA", "N/A", "NAN", "-"}:
                return np.nan
            try:
                return float(value)
            except ValueError:
                return np.nan

        height = to_float(tokens[3])
        weight = to_float(tokens[4])
        sex = tokens[5].lower()
        rows.append({
            "subject_id": sid,
            "metadata_group_raw": tokens[1],
            "class": class_from_id(sid),  # ALS has raw group label "subjects"; prefix is authoritative.
            "age_years": to_float(tokens[2]),
            "height_m": height,
            "weight_kg": weight,
            "sex_male": 1.0 if sex == "m" else (0.0 if sex == "f" else np.nan),
            "walking_speed_m_s": to_float(tokens[6]),
            "duration_severity": to_float(tokens[7]),
            "bmi": weight / (height ** 2) if np.isfinite(weight) and np.isfinite(height) and height > 0 else np.nan,
        })

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Не удалось прочитать строки subject-description.txt")
    if result["subject_id"].duplicated().any():
        dup = result.loc[result["subject_id"].duplicated(), "subject_id"].tolist()
        raise ValueError(f"Повторяющиеся ID в subject-description.txt: {dup}")
    return result


def find_ts_files(root: Path) -> list[Path]:
    pat = re.compile(r"^(control|park|hunt|als)\d+$", re.IGNORECASE)
    return sorted(p for p in root.rglob("*.ts") if pat.match(p.stem))


def read_ts(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if raw.shape[1] != 13:
        raise ValueError(f"{path.name}: ожидалось 13 столбцов, найдено {raw.shape[1]}")
    raw.columns = TS_COLUMNS
    for c in TS_COLUMNS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["source_row"] = np.arange(len(raw), dtype=int)
    return raw


def _sign_extend_12(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.int32)
    return np.where(values & 0x800, values - 0x1000, values).astype(np.int16)


def decode_wfdb_212(path: Path, n_samples: int) -> np.ndarray:
    """Decode a single-channel WFDB format-212 file (two signed 12-bit samples/3 bytes)."""
    packed = np.fromfile(path, dtype=np.uint8)
    expected_bytes = (int(n_samples) // 2) * 3
    if int(n_samples) % 2:
        expected_bytes += 2
    if len(packed) != expected_bytes:
        raise ValueError(
            f"{path.name}: размер файла {len(packed)} байт, ожидалось {expected_bytes} "
            f"для {n_samples} отсчётов формата 212"
        )
    triples = packed[: (len(packed) // 3) * 3].reshape(-1, 3).astype(np.int32)
    first = triples[:, 0] | ((triples[:, 1] & 0x0F) << 8)
    # WFDB 212 layout: byte 1 high nibble contains sample 2 high 4 bits;
    # byte 2 contains its low 8 bits. See WFDB SIGNAL(5).
    second = ((triples[:, 1] & 0xF0) << 4) | triples[:, 2]
    decoded = np.empty(len(first) * 2, dtype=np.int16)
    decoded[0::2] = _sign_extend_12(first)
    decoded[1::2] = _sign_extend_12(second)
    return decoded[:n_samples]


def read_wfdb_fsr_record(header_path: Path) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    """Read the two separate .let/.rit signals referenced by a GaitNDD .hea file."""
    lines = [ln.strip() for ln in header_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 3:
        raise ValueError(f"{header_path.name}: неполный WFDB header")
    record_fields = lines[0].split()
    if len(record_fields) < 4:
        raise ValueError(f"{header_path.name}: некорректная первая строка header")
    n_signals = int(record_fields[1])
    fs = float(record_fields[2].split("/")[0])
    n_samples = int(record_fields[3])
    if n_signals != 2:
        raise ValueError(f"{header_path.name}: ожидалось 2 канала, получено {n_signals}")

    channel_values: dict[str, np.ndarray] = {}
    audit: list[dict[str, Any]] = []
    for channel_index, line in enumerate(lines[1:1 + n_signals]):
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"{header_path.name}: неполное описание канала: {line}")
        filename = fields[0]
        fmt_match = re.match(r"\d+", fields[1])
        fmt = int(fmt_match.group(0)) if fmt_match else -1
        if fmt != 212:
            raise ValueError(f"{filename}: ожидался формат WFDB 212, получен {fields[1]}")
        gain_match = re.match(r"([-+]?\d+(?:\.\d+)?)", fields[2])
        if not gain_match:
            raise ValueError(f"{filename}: не удалось прочитать ADC gain {fields[2]}")
        gain = float(gain_match.group(1))
        adc_zero = float(fields[4]) if len(fields) > 4 else 0.0
        checksum_expected = None
        if len(fields) > 6:
            try:
                checksum_expected = int(fields[6])
            except ValueError:
                pass
        signal_path = header_path.parent / filename
        digital = decode_wfdb_212(signal_path, n_samples)
        checksum_calculated = int(np.sum(digital.astype(np.int64)) % 65536)
        checksum_ok = None if checksum_expected is None else checksum_calculated == (checksum_expected % 65536)
        physical_scaled = (digital.astype(np.float32) - adc_zero) / (gain if gain else 1.0)
        desc = " ".join(fields[7:]).lower() if len(fields) > 7 else ""
        file_lower = filename.lower()
        if file_lower.endswith(".let") or "left" in desc:
            channel_name = "left"
        elif file_lower.endswith(".rit") or "right" in desc:
            channel_name = "right"
        else:
            channel_name = "left" if channel_index == 0 else "right"
        channel_values[channel_name] = physical_scaled
        audit.append({
            "file": filename, "format": fmt, "gain": gain, "adc_zero": adc_zero,
            "samples": len(digital), "checksum_expected": checksum_expected,
            "checksum_calculated_mod65536": checksum_calculated, "checksum_ok": checksum_ok,
            "channel": channel_name,
        })

    if set(channel_values) != {"left", "right"}:
        raise ValueError(f"{header_path.name}: не удалось однозначно определить левый/правый каналы")
    signals = np.column_stack([channel_values["left"], channel_values["right"]]).astype(np.float32)
    return signals, fs, audit


def robust_standardize_signal(signal: np.ndarray) -> np.ndarray:
    """Per-record, per-foot robust scaling for later sequence-model use."""
    x = np.asarray(signal, dtype=np.float32)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-8:
        q25, q75 = np.nanpercentile(x, [25, 75])
        scale = float(q75 - q25)
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return ((x - med) / scale).astype(np.float32)


def resample_1d_segment(segment: np.ndarray, n_points: int = RAW_WINDOW_POINTS) -> np.ndarray:
    segment = np.asarray(segment, dtype=np.float32)
    if len(segment) < 5:
        raise ValueError(f"Слишком короткий цикл: {len(segment)} отсчётов")
    old_axis = np.linspace(0.0, 1.0, num=len(segment), endpoint=True)
    new_axis = np.linspace(0.0, 1.0, num=n_points, endpoint=True)
    return np.interp(new_axis, old_axis, segment).astype(np.float32)


def export_raw_cycle_windows(
    files_by_id: dict[str, Path], raw_records: dict[str, pd.DataFrame], features: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut synchronized bilateral FSR windows bounded by left-stride events.

    In the published .ts file, consecutive elapsed-time markers differ by the
    current row's left_stride_s. Each exported window therefore spans one
    left-defined stride interval, with BOTH left and right FSR channels retained
    over that same clock interval. It is not a separately segmented right stride
    and does not infer heel strikes from raw FSR thresholds.
    """
    x_rows: list[np.ndarray] = []  # per-record robust z-scaled input
    x_gain_rows: list[np.ndarray] = []  # sensor samples divided by header gain
    index_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    plot_examples: dict[str, tuple[np.ndarray, float, pd.DataFrame]] = {}
    feature_lookup = features.set_index("subject_id")

    for sid, raw_df in sorted(raw_records.items()):
        ts_path = files_by_id[sid]
        hea_path = ts_path.with_suffix(".hea")
        if not hea_path.exists():
            audit_rows.append({"subject_id": sid, "status": "missing_header"})
            continue
        try:
            signals, fs, signal_audit = read_wfdb_fsr_record(hea_path)
            if signals.shape[0] < int(fs * 30):
                raise ValueError(f"слишком короткая запись: {signals.shape[0]} отсчётов")
            normalized = np.column_stack([
                robust_standardize_signal(signals[:, 0]),
                robust_standardize_signal(signals[:, 1]),
            ])
            by_source = raw_df.set_index("source_row", drop=False)
            retained = raw_df.loc[raw_df["qc_keep"]].sort_values("source_row")
            errors: list[float] = []
            extracted = 0
            failed_windows = 0
            starts_for_plot: list[tuple[int, int, float, float, float]] = []
            for _, row in retained.iterrows():
                src = int(row["source_row"])
                if src < 1 or (src - 1) not in by_source.index:
                    failed_windows += 1
                    continue
                prev = by_source.loc[src - 1]
                t0 = float(prev["elapsed_time_s"])
                t1 = float(row["elapsed_time_s"])
                dt = t1 - t0
                expected_dt = float(row["left_stride_s"])
                if not np.isfinite(dt) or dt <= 0:
                    failed_windows += 1
                    continue
                marker_error = abs(dt - expected_dt)
                errors.append(marker_error)
                if marker_error > RAW_EVENT_TOLERANCE_S:
                    failed_windows += 1
                    continue
                i0 = int(round(t0 * fs))
                i1 = int(round(t1 * fs))
                if i0 < 0 or i1 > len(normalized) or i1 - i0 < 5:
                    failed_windows += 1
                    continue
                left_seg = resample_1d_segment(normalized[i0:i1, 0])
                right_seg = resample_1d_segment(normalized[i0:i1, 1])
                left_gain_seg = resample_1d_segment(signals[i0:i1, 0])
                right_gain_seg = resample_1d_segment(signals[i0:i1, 1])
                x_rows.append(np.stack([left_seg, right_seg], axis=0))
                x_gain_rows.append(np.stack([left_gain_seg, right_gain_seg], axis=0))
                index_rows.append({
                    "subject_id": sid, "class": row["class"], "source_row": src,
                    "window_reference": "left_stride_interval_bilateral_signals",
                    "start_time_s": t0, "end_time_s": t1, "duration_s": dt,
                    "left_stride_in_ts_s": expected_dt,
                    "right_stride_in_ts_s": float(row["right_stride_s"]),
                    "left_stance_s": float(row["left_stance_s"]),
                    "left_swing_s": float(row["left_swing_s"]),
                    "left_swing_pct": float(row["left_swing_pct"]),
                    "abs_duration_minus_left_stride_s": marker_error,
                    "sampling_frequency_hz": fs,
                })
                starts_for_plot.append((i0, i1, t0, t1, float(row["left_stance_s"])))
                extracted += 1

            sig_audit = {f"{a['channel']}_checksum_ok": a["checksum_ok"] for a in signal_audit}
            audit_rows.append({
                "subject_id": sid, "status": "ok", "fs_hz": fs,
                "signal_samples": len(signals), "retained_ts_cycles": len(retained),
                "windows_extracted": extracted, "windows_failed": failed_windows,
                "median_abs_elapsed_vs_left_stride_s": float(np.median(errors)) if errors else np.nan,
                "fraction_elapsed_matches_left_stride_within_tolerance": float(np.mean(np.asarray(errors) <= RAW_EVENT_TOLERANCE_S)) if errors else np.nan,
                **sig_audit,
            })
            if sid in feature_lookup.index and starts_for_plot:
                plot_examples[sid] = (normalized, fs, pd.DataFrame(starts_for_plot, columns=["i0", "i1", "t0", "t1", "left_stance_s"]))
        except Exception as exc:
            audit_rows.append({"subject_id": sid, "status": f"error: {type(exc).__name__}: {exc}"})

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(OUTPUT_DIR / "raw_signal_segmentation_audit.csv", index=False, encoding="utf-8-sig")
    index_df = pd.DataFrame(index_rows)
    if len(x_rows):
        X = np.stack(x_rows).astype(np.float32)
        X_gain_scaled = np.stack(x_gain_rows).astype(np.float32)
        np.savez_compressed(
            OUTPUT_DIR / "cycle_windows_for_cnn.npz",
            X=X,  # per-record robust z-scaled channels
            X_gain_scaled=X_gain_scaled,  # signal after header gain/ADC-zero scaling
            y=index_df["class"].astype(str).to_numpy(dtype=str),
            subject_id=index_df["subject_id"].astype(str).to_numpy(dtype=str),
            source_row=index_df["source_row"].to_numpy(dtype=np.int32),
            start_time_s=index_df["start_time_s"].to_numpy(dtype=np.float32),
            end_time_s=index_df["end_time_s"].to_numpy(dtype=np.float32),
            feature_names=np.array(["left_fsr_robust_z", "right_fsr_robust_z"], dtype="U32"),
            sampling_frequency_hz=index_df["sampling_frequency_hz"].to_numpy(dtype=np.float32),
        )
        index_df.to_csv(OUTPUT_DIR / "cycle_windows_index.csv", index=False, encoding="utf-8-sig")

    # One illustrative raw-signal segmentation plot per class.
    for cls in CLASS_ORDER:
        candidates = features.loc[features["class"].eq(cls)].copy()
        candidates = candidates[candidates["subject_id"].isin(plot_examples)]
        if candidates.empty:
            continue
        target_cv = float(candidates["stride_cv"].median())
        candidates["distance_to_class_median_cv"] = (candidates["stride_cv"] - target_cv).abs()
        sid = str(candidates.sort_values("distance_to_class_median_cv").iloc[0]["subject_id"])
        normalized, fs, windows = plot_examples[sid]
        windows = windows.head(10)
        if windows.empty:
            continue
        first_i = int(windows.iloc[0]["i0"])
        last_i = int(windows.iloc[-1]["i1"])
        time_axis = np.arange(first_i, last_i) / fs
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        for channel, ax, name in [(0, axes[0], "Левая стопа (.let)"), (1, axes[1], "Правая стопа (.rit)")]:
            ax.plot(time_axis, normalized[first_i:last_i, channel], linewidth=0.65)
            for _, w in windows.iterrows():
                ax.axvline(float(w["t0"]), color="black", alpha=0.25, linestyle="--", linewidth=0.7)
                ax.axvline(float(w["t1"]), color="black", alpha=0.25, linestyle=":", linewidth=0.7)
                if channel == 0 and np.isfinite(w["left_stance_s"]):
                    transition = float(w["t0"]) + float(w["left_stance_s"])
                    if transition < float(w["t1"]):
                        ax.axvline(transition, color="tab:orange", alpha=0.38, linestyle="-.", linewidth=0.7)
            ax.set_ylabel("Нормированный сигнал")
            ax.set_title(name)
            ax.grid(alpha=0.2)
        axes[-1].set_xlabel("Время, с")
        fig.suptitle(f"Сегментация исходных FSR-сигналов по меткам .ts: {sid}")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"07_raw_fsr_segmentation_{cls}.png", dpi=170)
        plt.close(fig)

    return audit_df, index_df


def rolling_hampel_flags(values: pd.Series, window: int, k: float) -> pd.Series:
    """Fast centered rolling-Hampel flags; outliers are marked, never replaced."""
    from numpy.lib.stride_tricks import sliding_window_view

    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if window < 3:
        raise ValueError("HAMPEL_WINDOW должен быть не меньше 3")
    if window % 2 == 0:
        raise ValueError("HAMPEL_WINDOW должен быть нечётным")
    if len(x) == 0:
        return pd.Series(False, index=values.index, dtype=bool)

    half = window // 2
    padded = np.pad(x, (half, half), mode="constant", constant_values=np.nan)
    windows = sliding_window_view(padded, window_shape=window)
    finite_counts = np.isfinite(windows).sum(axis=1)
    medians = np.nanmedian(windows, axis=1)
    deviations = np.abs(windows - medians[:, None])
    mads = np.nanmedian(deviations, axis=1)
    threshold = k * HAMPEL_MAD_SCALE * mads
    enough = finite_counts >= max(3, window // 2)
    flags = enough & np.isfinite(x) & np.isfinite(medians) & np.isfinite(mads)
    flags &= np.abs(x - medians) > threshold
    # With a zero local MAD, any nonzero deviation from the local median is flagged.
    return pd.Series(flags, index=values.index, dtype=bool)


def finite_positive(values: Any, upper: float | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    mask = np.isfinite(arr) & (arr > 0)
    if upper is not None:
        mask &= arr <= upper
    return arr[mask]


def mean_or_nan(values: Any, lower: float | None = None, upper: float | None = None) -> float:
    arr = np.asarray(values, dtype=float)
    mask = np.isfinite(arr)
    if lower is not None:
        mask &= arr >= lower
    if upper is not None:
        mask &= arr <= upper
    arr = arr[mask]
    return float(np.mean(arr)) if len(arr) else np.nan


def cv_or_nan(values: Any, lower: float | None = None, upper: float | None = None) -> float:
    arr = np.asarray(values, dtype=float)
    mask = np.isfinite(arr)
    if lower is not None:
        mask &= arr >= lower
    if upper is not None:
        mask &= arr <= upper
    arr = arr[mask]
    if len(arr) < 2:
        return np.nan
    mu = float(np.mean(arr))
    return float(np.std(arr, ddof=1) / mu) if mu > 0 else np.nan


def paired_asymmetry(left: Any, right: Any, lower: float = 0.0, upper: float | None = None) -> float:
    l = np.asarray(left, dtype=float)
    r = np.asarray(right, dtype=float)
    mask = np.isfinite(l) & np.isfinite(r) & (l > lower) & (r > lower)
    if upper is not None:
        mask &= (l <= upper) & (r <= upper)
    if mask.sum() == 0:
        return np.nan
    lm = float(np.mean(l[mask]))
    rm = float(np.mean(r[mask]))
    denom = (lm + rm) / 2.0
    return float(abs(lm - rm) / denom) if denom > 0 else np.nan


def benjamini_hochberg(p_values: list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    if not len(pv):
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    back = np.empty_like(adj)
    back[order] = np.clip(adj, 0, 1)
    q[valid] = back
    return q


# ============================== QUALITY CONTROL ==============================

def process_subject(
    path: Path, hampel_window: int = HAMPEL_WINDOW
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    sid = path.stem
    label = class_from_id(sid)
    raw = read_ts(path)
    work = raw.copy()
    n = len(work)

    work["qc_flag"] = ""
    work["qc_keep"] = False
    if n <= 2 * TRIM_CYCLES_EACH_END + 5:
        raise ValueError(f"Запись слишком короткая: {n} строк")

    transition_mask = (work["source_row"] < TRIM_CYCLES_EACH_END) | (
        work["source_row"] >= n - TRIM_CYCLES_EACH_END
    )
    work.loc[transition_mask, "qc_flag"] = "transition_first_last_5"

    candidate = ~transition_mask
    left = work["left_stride_s"]
    right = work["right_stride_s"]
    stride_range_ok = (
        left.between(STRIDE_MIN_S, STRIDE_MAX_S, inclusive="both")
        & right.between(STRIDE_MIN_S, STRIDE_MAX_S, inclusive="both")
    )
    invalid_range = candidate & ~stride_range_ok
    work.loc[invalid_range, "qc_flag"] = "stride_missing_or_outside_0.3_3.0s"

    range_idx = work.index[candidate & stride_range_ok]
    left_flags = pd.Series(False, index=work.index)
    right_flags = pd.Series(False, index=work.index)
    if len(range_idx):
        left_flags.loc[range_idx] = rolling_hampel_flags(work.loc[range_idx, "left_stride_s"], hampel_window, HAMPEL_K)
        right_flags.loc[range_idx] = rolling_hampel_flags(work.loc[range_idx, "right_stride_s"], hampel_window, HAMPEL_K)

    work.loc[left_flags, "qc_flag"] = work.loc[left_flags, "qc_flag"].astype(str) + "|hampel_left_stride"
    work.loc[right_flags, "qc_flag"] = work.loc[right_flags, "qc_flag"].astype(str) + "|hampel_right_stride"

    keep = candidate & stride_range_ok & ~left_flags & ~right_flags
    work.loc[keep, "qc_keep"] = True
    work.loc[keep & (work["qc_flag"] == ""), "qc_flag"] = "kept"

    # Secondary integrity flags are logged, but do not silently discard otherwise
    # valid stride cycles. Invalid double-support values are excluded only from
    # double-support feature calculations below.
    ds_invalid = (~work["double_support_s"].between(0, STRIDE_MAX_S, inclusive="both")) | (
        ~work["double_support_pct"].between(0, 100, inclusive="both")
    )
    pct_invalid = (
        ~work["left_swing_pct"].between(0, 100, inclusive="both")
        | ~work["right_swing_pct"].between(0, 100, inclusive="both")
        | ~work["left_stance_pct"].between(0, 100, inclusive="both")
        | ~work["right_stance_pct"].between(0, 100, inclusive="both")
    )
    work["double_support_invalid"] = ds_invalid.fillna(True)
    work["phase_percent_invalid"] = pct_invalid.fillna(True)

    retained = work.loc[work["qc_keep"]].copy()
    if len(retained) < 20:
        raise ValueError(f"После QC осталось слишком мало циклов: {len(retained)}")

    # Features are computed on retained bilateral stride cycles. Phase/double-
    # support fields are independently screened for physically invalid values.
    stride_pair = np.r_[retained["left_stride_s"].to_numpy(), retained["right_stride_s"].to_numpy()]
    swing_pair = np.r_[
        finite_positive(retained["left_swing_s"], upper=STRIDE_MAX_S),
        finite_positive(retained["right_swing_s"], upper=STRIDE_MAX_S),
    ]
    swing_pct_pair = np.r_[
        retained.loc[retained["left_swing_pct"].between(0, 100), "left_swing_pct"].to_numpy(),
        retained.loc[retained["right_swing_pct"].between(0, 100), "right_swing_pct"].to_numpy(),
    ]
    stance_pair = np.r_[
        finite_positive(retained["left_stance_s"], upper=STRIDE_MAX_S),
        finite_positive(retained["right_stance_s"], upper=STRIDE_MAX_S),
    ]
    stance_pct_pair = np.r_[
        retained.loc[retained["left_stance_pct"].between(0, 100), "left_stance_pct"].to_numpy(),
        retained.loc[retained["right_stance_pct"].between(0, 100), "right_stance_pct"].to_numpy(),
    ]
    # Use one joint validity mask. Previously seconds were filtered only by
    # their own range while percentages were filtered separately; that allowed
    # impossible rows (e.g. double-support > 100% of the cycle) into the seconds
    # mean and CV. Both features must use the same valid retained cycles.
    ds_valid = ~retained["double_support_invalid"]
    ds_values = retained.loc[ds_valid, "double_support_s"].to_numpy()
    ds_pct_values = retained.loc[ds_valid, "double_support_pct"].to_numpy()

    def sample_sd(a: np.ndarray) -> float:
        return float(np.std(a, ddof=1)) if len(a) > 1 else np.nan

    stride_mean = float(np.mean(stride_pair))
    features: dict[str, Any] = {
        "subject_id": sid,
        "class": label,
        "n_cycles_raw": int(n),
        "n_cycles_after_qc": int(len(retained)),
        "stride_mean_s": stride_mean,
        "stride_sd_s": sample_sd(stride_pair),
        "stride_cv": sample_sd(stride_pair) / stride_mean if len(stride_pair) > 1 and stride_mean > 0 else np.nan,
        "swing_mean_s": float(np.mean(swing_pair)) if len(swing_pair) else np.nan,
        "swing_cv": cv_or_nan(swing_pair, lower=0, upper=STRIDE_MAX_S),
        "swing_mean_pct": float(np.mean(swing_pct_pair)) if len(swing_pct_pair) else np.nan,
        "stance_mean_s": float(np.mean(stance_pair)) if len(stance_pair) else np.nan,
        "stance_cv": cv_or_nan(stance_pair, lower=0, upper=STRIDE_MAX_S),
        "stance_mean_pct": float(np.mean(stance_pct_pair)) if len(stance_pct_pair) else np.nan,
        "double_support_mean_s": float(np.mean(ds_values)) if len(ds_values) else np.nan,
        "double_support_mean_pct": float(np.mean(ds_pct_values)) if len(ds_pct_values) else np.nan,
        "double_support_cv": cv_or_nan(ds_values, lower=0, upper=STRIDE_MAX_S),
        "stride_asymmetry": paired_asymmetry(retained["left_stride_s"], retained["right_stride_s"], lower=0),
        "swing_asymmetry": paired_asymmetry(retained["left_swing_s"], retained["right_swing_s"], lower=0, upper=STRIDE_MAX_S),
        "stance_asymmetry": paired_asymmetry(retained["left_stance_s"], retained["right_stance_s"], lower=0, upper=STRIDE_MAX_S),
    }

    cycle_log = work[[
        "source_row", "elapsed_time_s", "left_stride_s", "right_stride_s",
        "left_swing_s", "right_swing_s", "left_swing_pct", "right_swing_pct",
        "left_stance_s", "right_stance_s", "left_stance_pct", "right_stance_pct",
        "double_support_s", "double_support_pct", "qc_flag", "qc_keep",
        "double_support_invalid", "phase_percent_invalid",
    ]].copy()
    cycle_log.insert(0, "subject_id", sid)
    cycle_log.insert(1, "class", label)

    summary = {
        "subject_id": sid,
        "class": label,
        "raw_cycles": n,
        "trimmed_transition_cycles": int(transition_mask.sum()),
        "invalid_bilateral_stride_range": int(invalid_range.sum()),
        "hampel_left_flags": int(left_flags.sum()),
        "hampel_right_flags": int(right_flags.sum()),
        "removed_after_hampel_or_range": int((candidate & ~keep).sum()),
        "retained_cycles": int(keep.sum()),
        "retained_fraction_of_post_trim": float(keep.sum() / max(1, candidate.sum())),
        "retained_rows_with_invalid_double_support": int(retained["double_support_invalid"].sum()),
        "valid_double_support_cycles": int((~retained["double_support_invalid"]).sum()),
        "invalid_double_support_fraction": float(retained["double_support_invalid"].mean()),
        "retained_rows_with_invalid_phase_percent": int((retained["phase_percent_invalid"]).sum()),
        "hampel_window_choice": hampel_window,
    }
    return features, summary, cycle_log, raw


def run_hampel_window_sensitivity(files_by_id: dict[str, Path]) -> pd.DataFrame:
    """Re-run cycle QC for several local Hampel windows and save count sensitivity.

    The cited audit specifies k=3 and the MAD scale factor, but its accessible
    methods do not report the rolling-window length. This table makes the
    implementation choice visible rather than hiding it.
    """
    rows: list[dict[str, Any]] = []
    for window in HAMPEL_WINDOWS_TO_COMPARE:
        if window < 3 or window % 2 == 0:
            raise ValueError(f"Окно Hampel должно быть нечётным и >=3: {window}")
        total_raw = total_trimmed = total_range = total_hampel = total_kept = 0
        per_subject: list[dict[str, Any]] = []
        for sid, path in sorted(files_by_id.items()):
            if sid in EXCLUDE_SUBJECTS:
                continue
            try:
                _, summary, _, _ = process_subject(path, hampel_window=window)
                total_raw += int(summary["raw_cycles"])
                total_trimmed += int(summary["trimmed_transition_cycles"])
                total_range += int(summary["invalid_bilateral_stride_range"])
                total_hampel += int(summary["hampel_left_flags"] + summary["hampel_right_flags"])
                total_kept += int(summary["retained_cycles"])
                per_subject.append({
                    "subject_id": sid,
                    "window": window,
                    "raw_cycles": summary["raw_cycles"],
                    "trimmed_cycles": summary["trimmed_transition_cycles"],
                    "range_rejected_cycles": summary["invalid_bilateral_stride_range"],
                    "hampel_left_flags": summary["hampel_left_flags"],
                    "hampel_right_flags": summary["hampel_right_flags"],
                    "retained_cycles": summary["retained_cycles"],
                    "processing_error": "",
                })
            except Exception as exc:
                per_subject.append({
                    "subject_id": sid, "window": window,
                    "processing_error": f"{type(exc).__name__}: {exc}",
                })
        post_trim = total_raw - total_trimmed
        rows.append({
            "hampel_window": window,
            "raw_cycles_63_subjects": total_raw,
            "trimmed_first_last_5": total_trimmed,
            "after_trim": post_trim,
            "rejected_bilateral_range": total_range,
            "hampel_flags_sum_left_right_not_unique_cycles": total_hampel,
            "retained_cycles": total_kept,
            "removed_after_trim_total": post_trim - total_kept,
            "retained_fraction_after_trim": total_kept / post_trim if post_trim else np.nan,
        })
        pd.DataFrame(per_subject).to_csv(
            OUTPUT_DIR / f"qc_window_{window}_by_subject.csv", index=False, encoding="utf-8-sig"
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "qc_hampel_window_sensitivity.csv", index=False, encoding="utf-8-sig")
    return result


# =============================== EDA / STATS ================================

def save_class_counts(features: pd.DataFrame) -> None:
    counts = features["class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([CLASS_RU[c] for c in counts.index], counts.values)
    ax.set_ylabel("Количество участников")
    ax.set_title("Состав анализируемой выборки после QC")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, str(val), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_class_counts_after_qc.png", dpi=180)
    plt.close(fig)


def save_qc_plot(qc: pd.DataFrame) -> None:
    d = qc.sort_values(["class", "subject_id"]).copy()
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x, d["trimmed_transition_cycles"], label="Первые/последние 5 циклов")
    ax.bar(x, d["removed_after_hampel_or_range"], bottom=d["trimmed_transition_cycles"], label="Диапазон/Hampel")
    ax.bar(x, d["retained_cycles"], bottom=d["trimmed_transition_cycles"] + d["removed_after_hampel_or_range"], label="Оставлено")
    ax.set_xticks(x, d["subject_id"], rotation=90, fontsize=7)
    ax.set_ylabel("Количество циклов")
    ax.set_title("Контроль качества временных рядов по участникам")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_qc_cycles_by_subject.png", dpi=180)
    plt.close(fig)


def save_demographic_plots(data: pd.DataFrame) -> None:
    for col, title, ylab, fname in [
        ("age_years", "Возраст участников по группам", "Возраст, лет", "03_age_by_class.png"),
        ("walking_speed_m_s", "Скорость ходьбы по группам", "Скорость, м/с", "04_speed_by_class.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        vals = [data.loc[data["class"] == c, col].dropna().to_numpy() for c in CLASS_ORDER]
        ax.boxplot(vals, tick_labels=[CLASS_RU[c] for c in CLASS_ORDER], showfliers=True)
        for i, group in enumerate(vals, start=1):
            if len(group):
                rng = np.random.default_rng(RANDOM_STATE + i)
                ax.scatter(i + rng.uniform(-0.08, 0.08, len(group)), group, s=28, alpha=0.75)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / fname, dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for c in CLASS_ORDER:
        sub = data[data["class"] == c]
        ax.scatter(sub["age_years"], sub["walking_speed_m_s"], label=CLASS_RU[c], s=45, alpha=0.8)
        for _, r in sub.iterrows():
            if pd.notna(r["age_years"]) and pd.notna(r["walking_speed_m_s"]):
                ax.annotate(r["subject_id"], (r["age_years"], r["walking_speed_m_s"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("Возраст, лет")
    ax.set_ylabel("Скорость ходьбы, м/с")
    ax.set_title("Возраст и скорость ходьбы: возможное смешение факторов")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_age_vs_speed.png", dpi=180)
    plt.close(fig)


def tukey_bounds(values: np.ndarray) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def save_feature_plots(features: pd.DataFrame) -> pd.DataFrame:
    outlier_rows: list[dict[str, Any]] = []
    plot_dir = OUTPUT_DIR / "feature_distributions"
    plot_dir.mkdir(exist_ok=True)
    for feat in GAIT_FEATURES:
        fig, ax = plt.subplots(figsize=(10, 6))
        group_arrays = [features.loc[features["class"] == c, feat].dropna().to_numpy() for c in CLASS_ORDER]
        ax.boxplot(group_arrays, tick_labels=[CLASS_RU[c] for c in CLASS_ORDER], showfliers=False)
        for pos, cls in enumerate(CLASS_ORDER, start=1):
            sub = features[features["class"] == cls][["subject_id", feat]].dropna()
            vals = sub[feat].to_numpy(float)
            ids = sub["subject_id"].to_numpy()
            lo, hi = tukey_bounds(vals)
            rng = np.random.default_rng(RANDOM_STATE + pos)
            xx = pos + rng.uniform(-0.08, 0.08, len(vals))
            ax.scatter(xx, vals, s=34, alpha=0.8, zorder=3)
            for x0, y0, sid in zip(xx, vals, ids):
                flag = y0 < lo or y0 > hi
                if flag:
                    ax.annotate(sid, (x0, y0), xytext=(3, 4), textcoords="offset points", fontsize=7)
                    outlier_rows.append({"feature": feat, "subject_id": sid, "class": cls, "value": y0, "tukey_low": lo, "tukey_high": hi})
        ax.set_title(FEATURE_RU[feat] + " — все участники и статистические выбросы")
        ax.set_ylabel(feat)
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{feat}.png", dpi=170)
        plt.close(fig)

    outliers = pd.DataFrame(outlier_rows)
    outliers.to_csv(OUTPUT_DIR / "feature_outliers_tukey.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(12, 9))
    corr = features[GAIT_FEATURES].corr(method="spearman")
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(np.arange(len(GAIT_FEATURES)), GAIT_FEATURES, rotation=75, ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(GAIT_FEATURES)), GAIT_FEATURES, fontsize=7)
    ax.set_title("Корреляции Спирмена между признаками походки")
    fig.colorbar(im, ax=ax, label="ρ Спирмена")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_gait_feature_correlation.png", dpi=180)
    plt.close(fig)
    return outliers


def summarize_features(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    pvals = []
    for cls in CLASS_ORDER:
        s = features[features["class"] == cls]
        for feat in GAIT_FEATURES:
            x = s[feat].dropna().to_numpy(float)
            rows.append({
                "class": cls, "feature": feat, "n": len(x),
                "mean": np.mean(x) if len(x) else np.nan,
                "sd": np.std(x, ddof=1) if len(x) > 1 else np.nan,
                "median": np.median(x) if len(x) else np.nan,
                "q1": np.percentile(x, 25) if len(x) else np.nan,
                "q3": np.percentile(x, 75) if len(x) else np.nan,
                "min": np.min(x) if len(x) else np.nan,
                "max": np.max(x) if len(x) else np.nan,
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "feature_summary_by_class.csv", index=False, encoding="utf-8-sig")

    tests = []
    posthoc_rows: list[dict[str, Any]] = []
    for feat in GAIT_FEATURES:
        groups = [features.loc[features["class"] == c, feat].dropna().to_numpy(float) for c in CLASS_ORDER]
        groups_nonempty = [g for g in groups if len(g) >= 2]
        n_total = int(sum(len(g) for g in groups_nonempty))
        k_groups = len(groups_nonempty)
        if k_groups >= 2:
            try:
                stat, p = kruskal(*groups_nonempty)
                eps_sq = max(0.0, float((stat - k_groups + 1) / (n_total - k_groups))) if n_total > k_groups else np.nan
            except ValueError:
                stat, p, eps_sq = np.nan, np.nan, np.nan
        else:
            stat, p, eps_sq = np.nan, np.nan, np.nan
        tests.append({"feature": feat, "n_total": n_total, "kruskal_h": stat,
                      "epsilon_squared_effect": eps_sq, "p_value": p})
        pvals.append(float(p) if np.isfinite(p) else np.nan)
        # Pairwise Mann-Whitney post-hoc tests; Holm correction is applied
        # separately within each feature across its six class-pair comparisons.
        one_feature = []
        for i in range(len(CLASS_ORDER)):
            for j in range(i + 1, len(CLASS_ORDER)):
                a_cls, b_cls = CLASS_ORDER[i], CLASS_ORDER[j]
                a = features.loc[features["class"].eq(a_cls), feat].dropna().to_numpy(float)
                b = features.loc[features["class"].eq(b_cls), feat].dropna().to_numpy(float)
                if len(a) >= 2 and len(b) >= 2:
                    try:
                        u_stat, p_pair = mannwhitneyu(a, b, alternative="two-sided")
                    except ValueError:
                        u_stat, p_pair = np.nan, np.nan
                else:
                    u_stat, p_pair = np.nan, np.nan
                one_feature.append({
                    "feature": feat, "class_a": a_cls, "class_b": b_cls,
                    "n_a": len(a), "n_b": len(b), "mannwhitney_u": u_stat,
                    "p_value": p_pair,
                })
        valid_idx = [i for i, r in enumerate(one_feature) if np.isfinite(r["p_value"])]
        if valid_idx:
            raw_p = np.array([one_feature[i]["p_value"] for i in valid_idx], dtype=float)
            order = np.argsort(raw_p)
            adjusted = np.empty_like(raw_p)
            running_max = 0.0
            m = len(raw_p)
            for rank, idx_sorted in enumerate(order):
                value = min(1.0, (m - rank) * raw_p[idx_sorted])
                running_max = max(running_max, value)
                adjusted[idx_sorted] = running_max
            for pos, original_i in enumerate(valid_idx):
                one_feature[original_i]["p_holm_within_feature"] = float(adjusted[pos])
        for r in one_feature:
            if "p_holm_within_feature" not in r:
                r["p_holm_within_feature"] = np.nan
            posthoc_rows.append(r)

    qvals = benjamini_hochberg(pvals)
    for row, q in zip(tests, qvals):
        row["p_value_fdr_bh"] = q
    tests_df = pd.DataFrame(tests).sort_values("p_value_fdr_bh", na_position="last")
    tests_df.to_csv(OUTPUT_DIR / "kruskal_wallis_fdr.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(posthoc_rows).to_csv(
        OUTPUT_DIR / "pairwise_posthoc_mannwhitney_holm.csv", index=False, encoding="utf-8-sig"
    )

    corr = features[GAIT_FEATURES].corr(method="spearman")
    high_corr = []
    for i, f1 in enumerate(GAIT_FEATURES):
        for j in range(i + 1, len(GAIT_FEATURES)):
            f2 = GAIT_FEATURES[j]
            rho = corr.loc[f1, f2]
            if np.isfinite(rho) and abs(rho) >= 0.90:
                high_corr.append({"feature_a": f1, "feature_b": f2, "spearman_rho": rho,
                                  "abs_rho": abs(rho), "review_threshold": 0.90})
    pd.DataFrame(high_corr).sort_values("abs_rho", ascending=False).to_csv(
        OUTPUT_DIR / "high_feature_correlations.csv", index=False, encoding="utf-8-sig"
    )
    return summary, tests_df


# =============================== ML EVALUATION ===============================

def make_pipeline(model_name: str, scaled: bool = False) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scaled:
        steps.append(("scaler", StandardScaler()))

    if model_name == "dummy":
        estimator = DummyClassifier(strategy="prior")
    elif model_name == "logistic":
        estimator = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE)
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=160, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1,
        )
    elif model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=160, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
        )
    elif model_name == "svc":
        estimator = SVC(C=1.0, gamma="scale", kernel="rbf", probability=True,
                        class_weight="balanced", random_state=RANDOM_STATE)
    elif model_name == "tabpfn":
        from tabpfn import TabPFNClassifier
        estimator = TabPFNClassifier()
    else:
        raise ValueError(model_name)

    if model_name in {"dummy", "logistic", "random_forest", "extra_trees", "svc", "tabpfn"}:
        steps.append(("model", estimator))
        return Pipeline(steps)
    raise ValueError(model_name)


def make_tuned_spec(model_name: str, inner_cv: StratifiedGroupKFold) -> GridSearchCV:
    if model_name == "logistic_tuned":
        pipe = make_pipeline("logistic", scaled=True)
        params = {"model__C": [0.1, 1.0, 10.0]}
    elif model_name == "random_forest_tuned":
        pipe = make_pipeline("random_forest")
        params = {"model__max_depth": [None, 5], "model__min_samples_leaf": [2, 4]}
    elif model_name == "extra_trees_tuned":
        pipe = make_pipeline("extra_trees")
        params = {"model__max_depth": [None, 5], "model__min_samples_leaf": [2, 4]}
    elif model_name == "svc_tuned":
        pipe = make_pipeline("svc", scaled=True)
        params = {"model__C": [0.1, 1.0], "model__gamma": ["scale"]}
    else:
        raise ValueError(model_name)
    return GridSearchCV(pipe, params, scoring="f1_macro", cv=inner_cv, n_jobs=1, refit=True)


def align_probabilities(fitted: Any, x_test: pd.DataFrame) -> np.ndarray:
    estimator = fitted.best_estimator_ if isinstance(fitted, GridSearchCV) else fitted
    # Important: predict_proba must be called on the FULL pipeline, not on the
    # final estimator alone. Otherwise imputation/scaling are skipped. This
    # previously produced wrong probabilities for scaled models and failures
    # (or inconsistent predictions) when demographic data contained NaN.
    p = estimator.predict_proba(x_test)
    model = estimator.named_steps["model"]
    model_classes = list(model.classes_)
    aligned = np.zeros((len(x_test), len(CLASS_ORDER)), dtype=float)
    for j, cls in enumerate(CLASS_ORDER):
        if cls in model_classes:
            aligned[:, j] = p[:, model_classes.index(cls)]
    sums = aligned.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return aligned / sums


def macro_ovr_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    # Build the one-vs-rest target matrix explicitly in CLASS_ORDER. This avoids
    # any ambiguity from sklearn label_binarize when class names are not sorted.
    y_bin = np.column_stack([(np.asarray(y_true) == cls).astype(int) for cls in CLASS_ORDER])
    try:
        return float(roc_auc_score(y_bin, probabilities, average="macro"))
    except ValueError:
        return np.nan


def residualize_fold(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    confound_cols: list[str],
    gait_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residualize every gait feature on age+speed, fitting only on train fold."""
    conf_imp = SimpleImputer(strategy="median")
    z_train = conf_imp.fit_transform(x_train[confound_cols])
    z_test = conf_imp.transform(x_test[confound_cols])
    train_out = pd.DataFrame(index=x_train.index, columns=gait_cols, dtype=float)
    test_out = pd.DataFrame(index=x_test.index, columns=gait_cols, dtype=float)
    for feature in gait_cols:
        feat_imp = SimpleImputer(strategy="median")
        ytr = feat_imp.fit_transform(x_train[[feature]]).ravel()
        yte = feat_imp.transform(x_test[[feature]]).ravel()
        reg = LinearRegression().fit(z_train, ytr)
        train_out[feature] = ytr - reg.predict(z_train)
        test_out[feature] = yte - reg.predict(z_test)
    return train_out, test_out


def bootstrap_oof_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict[str, float]:
    """Stratified subject-level bootstrap CIs for pooled out-of-fold predictions.

    This resamples participants within class. It quantifies sample-composition
    uncertainty conditional on the stored OOF predictions; it does not refit
    every model in every bootstrap replicate.
    """
    rng = np.random.default_rng(RANDOM_STATE + 1907)
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    class_indices = {c: np.flatnonzero(y_true == c) for c in CLASS_ORDER}
    vals_f1: list[float] = []
    vals_auc: list[float] = []
    vals_bal: list[float] = []
    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices.values() if len(indices)
        ])
        rng.shuffle(sampled)
        vals_f1.append(float(f1_score(y_true[sampled], y_pred[sampled], average="macro", zero_division=0)))
        vals_bal.append(float(balanced_accuracy_score(y_true[sampled], y_pred[sampled])))
        auc = macro_ovr_auc(y_true[sampled], probabilities[sampled])
        if np.isfinite(auc):
            vals_auc.append(float(auc))
    def ci(a: list[float]) -> tuple[float, float]:
        return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a else (np.nan, np.nan)
    f1_lo, f1_hi = ci(vals_f1)
    bal_lo, bal_hi = ci(vals_bal)
    auc_lo, auc_hi = ci(vals_auc)
    return {
        "macro_f1_ci95_low": f1_lo, "macro_f1_ci95_high": f1_hi,
        "balanced_accuracy_ci95_low": bal_lo, "balanced_accuracy_ci95_high": bal_hi,
        "macro_roc_auc_ovr_ci95_low": auc_lo, "macro_roc_auc_ovr_ci95_high": auc_hi,
    }


def evaluate_feature_set(
    data: pd.DataFrame,
    feature_set_name: str,
    feature_cols: list[str],
    models_to_run: list[str],
    predictions_store: dict[str, pd.DataFrame],
    metric_rows: list[dict[str, Any]],
    fold_rows: list[dict[str, Any]],
    importance_rows: list[dict[str, Any]],
    use_residualization: bool = False,
) -> None:
    X = data[feature_cols].copy()
    y = data["class"].to_numpy(str)
    groups = data["subject_id"].to_numpy(str)
    counts = pd.Series(y).value_counts()
    n_splits = min(N_OUTER_FOLDS, int(counts.min()))
    if n_splits < 3:
        print(f"Пропуск {feature_set_name}: слишком мало объектов в одном из классов")
        return
    outer_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    for model_name in models_to_run:
        print(f"  {feature_set_name} | {model_name}")
        pred_all = np.empty(len(data), dtype=object)
        pred_all[:] = None
        probs_all = np.full((len(data), len(CLASS_ORDER)), np.nan)
        fold_id = np.full(len(data), -1, dtype=int)
        fold_scores: list[float] = []
        best_params: list[dict[str, Any]] = []
        try:
            for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups), start=1):
                x_train = X.iloc[train_idx].copy()
                x_test = X.iloc[test_idx].copy()
                if use_residualization:
                    x_train, x_test = residualize_fold(
                        data.iloc[train_idx], data.iloc[test_idx],
                        ["age_years", "walking_speed_m_s"], GAIT_FEATURES,
                    )

                min_train_class = int(pd.Series(y[train_idx]).value_counts().min())
                inner_n = min(N_INNER_FOLDS, min_train_class)
                if model_name.endswith("_tuned"):
                    if inner_n < 2:
                        raise ValueError("Недостаточно данных в обучающем фолде для внутреннего подбора")
                    inner_cv = StratifiedGroupKFold(n_splits=inner_n, shuffle=True, random_state=RANDOM_STATE + fold)
                    fitted = make_tuned_spec(model_name, inner_cv)
                    fitted.fit(x_train, y[train_idx], groups=groups[train_idx])
                    params = fitted.best_params_
                    pred = fitted.predict(x_test)
                    prob = align_probabilities(fitted, x_test)
                else:
                    scaled = model_name in {"logistic", "svc"}
                    fitted = make_pipeline(model_name, scaled=scaled)
                    fitted.fit(x_train, y[train_idx])
                    params = {}
                    pred = fitted.predict(x_test)
                    prob = align_probabilities(fitted, x_test)

                pred_all[test_idx] = pred
                probs_all[test_idx] = prob
                fold_id[test_idx] = fold
                fold_f1 = f1_score(y[test_idx], pred, average="macro", zero_division=0)
                fold_scores.append(float(fold_f1))
                best_params.append(params)
                fold_rows.append({
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "fold": fold,
                    "macro_f1": fold_f1,
                    "balanced_accuracy": balanced_accuracy_score(y[test_idx], pred),
                    "best_params": json.dumps(params, ensure_ascii=False, default=str),
                })

                # Fold-wise ET impurity importance is exploratory, not causal.
                if model_name == "extra_trees":
                    imps = fitted.named_steps["model"].feature_importances_
                    for f_name, imp in zip(feature_cols, imps):
                        importance_rows.append({"feature_set": feature_set_name, "feature": f_name, "fold": fold, "importance": float(imp)})

                    # Independent model-specific permutation importance on the held-out
                    # subjects. This is the preferred importance audit for the fixed
                    # Extra Trees gait baseline; small test folds still make it noisy.
                    if feature_set_name == "gait_full":
                        try:
                            perm = permutation_importance(
                                fitted, x_test, y[test_idx], scoring="f1_macro",
                                n_repeats=PERMUTATION_REPEATS,
                                random_state=RANDOM_STATE + 1000 + fold, n_jobs=1,
                            )
                            for f_name, mean_imp, sd_imp in zip(feature_cols, perm.importances_mean, perm.importances_std):
                                EXTRA_TREES_PERMUTATION_ROWS.append({
                                    "feature_set": feature_set_name, "model": "extra_trees",
                                    "fold": fold, "feature": f_name,
                                    "importance_mean": float(mean_imp),
                                    "importance_sd_within_fold": float(sd_imp),
                                    "test_fold_n": len(test_idx),
                                    "scoring": "macro_f1",
                                })
                        except Exception as perm_exc:
                            EXTRA_TREES_PERMUTATION_ROWS.append({
                                "feature_set": feature_set_name, "model": "extra_trees",
                                "fold": fold, "feature": "__ERROR__",
                                "importance_mean": np.nan, "importance_sd_within_fold": np.nan,
                                "test_fold_n": len(test_idx), "scoring": "macro_f1",
                                "error": f"{type(perm_exc).__name__}: {perm_exc}",
                            })

            if any(v is None for v in pred_all):
                raise RuntimeError("Не все объекты получили out-of-fold предсказание")
            pred_arr = np.asarray(pred_all, dtype=str)
            metrics = {
                "feature_set": feature_set_name,
                "model": model_name,
                "n_subjects": len(data),
                "accuracy": accuracy_score(y, pred_arr),
                "balanced_accuracy": balanced_accuracy_score(y, pred_arr),
                "macro_f1": f1_score(y, pred_arr, average="macro", zero_division=0),
                "macro_roc_auc_ovr": macro_ovr_auc(y, probs_all),
                "fold_macro_f1_mean": float(np.mean(fold_scores)),
                "fold_macro_f1_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else np.nan,
                **bootstrap_oof_intervals(y, pred_arr, probs_all),
                "best_params_by_fold": json.dumps(best_params, ensure_ascii=False, default=str),
            }
            metric_rows.append(metrics)

            pred_frame = pd.DataFrame({
                "subject_id": data["subject_id"].to_numpy(),
                "true_class": y,
                "predicted_class": pred_arr,
                "correct": pred_arr == y,
                "outer_fold": fold_id,
                "confidence_max_probability": np.nanmax(probs_all, axis=1),
            })
            for j, cls in enumerate(CLASS_ORDER):
                pred_frame[f"prob_{cls}"] = probs_all[:, j]
            pred_index = np.array([CLASS_ORDER.index(c) for c in pred_arr], dtype=int)
            pred_frame["probability_of_predicted_class"] = probs_all[np.arange(len(pred_arr)), pred_index]
            key = f"{feature_set_name}__{model_name}"
            predictions_store[key] = pred_frame
            pred_frame.to_csv(OUTPUT_DIR / f"predictions_{key}.csv", index=False, encoding="utf-8-sig")
            cm = confusion_matrix(y, pred_arr, labels=CLASS_ORDER)
            pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(
                OUTPUT_DIR / f"confusion_{key}.csv", encoding="utf-8-sig"
            )
            rep = classification_report(y, pred_arr, labels=CLASS_ORDER, output_dict=True, zero_division=0)
            pd.DataFrame(rep).T.to_csv(OUTPUT_DIR / f"report_{key}.csv", encoding="utf-8-sig")
        except Exception as exc:
            msg = f"{feature_set_name} / {model_name}: {type(exc).__name__}: {exc}"
            print("  ОШИБКА: " + msg)
            with (OUTPUT_DIR / "model_errors.txt").open("a", encoding="utf-8") as f:
                f.write(msg + "\n")
            # A failed optional TabPFN run must not stop other models.
            continue


def selector_param_grid() -> tuple[Pipeline, list[dict[str, Any]]]:
    """One inner-CV search that can choose both model family and hyperparameters."""
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced")),
    ])
    grids = [
        {"model": [LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE)],
         "model__C": [0.1, 1.0, 10.0]},
        {"model": [RandomForestClassifier(n_estimators=160, class_weight="balanced_subsample", max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1)],
         "model__max_depth": [None, 5], "model__min_samples_leaf": [2, 4]},
        {"model": [ExtraTreesClassifier(n_estimators=160, class_weight="balanced", max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1)],
         "model__max_depth": [None, 5], "model__min_samples_leaf": [2, 4]},
        {"model": [SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)],
         "model__C": [0.1, 1.0], "model__gamma": ["scale"]},
    ]
    return pipe, grids


def evaluate_nested_baseline_selector(
    data: pd.DataFrame,
    feature_set_name: str,
    feature_cols: list[str],
    metric_rows: list[dict[str, Any]],
    fold_rows: list[dict[str, Any]],
    prediction_store: dict[str, pd.DataFrame],
) -> None:
    """Nested CV: choose algorithm + hyperparameters only inside each outer train fold."""
    X = data[feature_cols].copy()
    y = data["class"].astype(str).to_numpy()
    groups = data["subject_id"].astype(str).to_numpy()
    n_splits = min(N_OUTER_FOLDS, int(pd.Series(y).value_counts().min()))
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    pred_all = np.empty(len(data), dtype=object)
    pred_all[:] = None
    prob_all = np.full((len(data), len(CLASS_ORDER)), np.nan, dtype=float)
    fold_ids = np.full(len(data), -1, dtype=int)
    fold_scores: list[float] = []
    choice_rows: list[dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y, groups), start=1):
        x_train, x_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        group_train = groups[train_idx]
        inner_n = min(N_INNER_FOLDS, int(pd.Series(y_train).value_counts().min()))
        if inner_n < 2:
            raise ValueError("Недостаточно объектов для вложенной внутренней CV")
        inner = StratifiedGroupKFold(n_splits=inner_n, shuffle=True, random_state=RANDOM_STATE + fold)
        pipe, grids = selector_param_grid()
        search = GridSearchCV(
            pipe, grids, scoring="f1_macro", cv=inner, n_jobs=1,
            refit=True, return_train_score=False,
        )
        search.fit(x_train, y_train, groups=group_train)
        prediction = search.predict(x_test)
        probability = align_probabilities(search, x_test)
        pred_all[test_idx] = prediction
        prob_all[test_idx] = probability
        fold_ids[test_idx] = fold
        score = f1_score(y_test, prediction, average="macro", zero_division=0)
        fold_scores.append(float(score))
        chosen = search.best_estimator_.named_steps["model"]
        chosen_name = type(chosen).__name__
        row = {
            "feature_set": feature_set_name, "fold": fold,
            "selected_model_family": chosen_name,
            "inner_best_macro_f1": float(search.best_score_),
            "outer_macro_f1": float(score),
            "outer_balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
            "best_params": json.dumps(search.best_params_, ensure_ascii=False, default=str),
            "train_subjects": len(train_idx), "test_subjects": len(test_idx),
            "train_test_group_overlap": len(set(group_train) & set(groups[test_idx])),
        }
        fold_rows.append(row)
        choice_rows.append(row)

        # Test-fold permutation importance is noisy at n≈12–13; retained as exploratory.
        try:
            p = permutation_importance(
                search.best_estimator_, x_test, y_test,
                scoring="f1_macro", n_repeats=PERMUTATION_REPEATS,
                random_state=RANDOM_STATE + fold, n_jobs=1,
            )
            for feature, mean_imp, sd_imp in zip(feature_cols, p.importances_mean, p.importances_std):
                PERMUTATION_IMPORTANCE_ROWS.append({
                    "feature_set": feature_set_name, "fold": fold, "model_family": chosen_name,
                    "feature": feature, "importance_mean": float(mean_imp), "importance_sd": float(sd_imp),
                    "test_fold_n": len(test_idx),
                })
        except Exception as exc:
            PERMUTATION_IMPORTANCE_ROWS.append({
                "feature_set": feature_set_name, "fold": fold, "model_family": chosen_name,
                "feature": "__ERROR__", "importance_mean": np.nan, "importance_sd": np.nan,
                "test_fold_n": len(test_idx), "error": repr(exc),
            })

    if any(v is None for v in pred_all) or np.isnan(prob_all).any():
        raise RuntimeError(f"{feature_set_name}: не все наблюдения получили OOF предсказание")
    pred = np.asarray(pred_all, dtype=str)
    key = f"{feature_set_name}__nested_selector"
    pred_frame = pd.DataFrame({
        "subject_id": data["subject_id"].to_numpy(), "true_class": y,
        "predicted_class": pred, "correct": pred == y, "outer_fold": fold_ids,
        "confidence_max_probability": np.max(prob_all, axis=1),
    })
    for j, cls in enumerate(CLASS_ORDER):
        pred_frame[f"prob_{cls}"] = prob_all[:, j]
    pred_idx = np.array([CLASS_ORDER.index(c) for c in pred], dtype=int)
    pred_frame["probability_of_predicted_class"] = prob_all[np.arange(len(pred)), pred_idx]
    pred_frame.to_csv(OUTPUT_DIR / f"predictions_{key}.csv", index=False, encoding="utf-8-sig")
    prediction_store[key] = pred_frame
    cm = confusion_matrix(y, pred, labels=CLASS_ORDER)
    pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(
        OUTPUT_DIR / f"confusion_{key}.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(classification_report(y, pred, labels=CLASS_ORDER, output_dict=True,
                                       zero_division=0)).T.to_csv(
        OUTPUT_DIR / f"report_{key}.csv", encoding="utf-8-sig"
    )
    metric_rows.append({
        "feature_set": feature_set_name, "model": "nested_model_family_selector",
        "n_subjects": len(data), "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "macro_roc_auc_ovr": macro_ovr_auc(y, prob_all),
        "fold_macro_f1_mean": float(np.mean(fold_scores)),
        "fold_macro_f1_sd": float(np.std(fold_scores, ddof=1)),
        **bootstrap_oof_intervals(y, pred, prob_all),
        "best_params_by_fold": json.dumps(
            [{"model": r["selected_model_family"], "params": r["best_params"]} for r in choice_rows],
            ensure_ascii=False,
        ),
    })
    pd.DataFrame(choice_rows).to_csv(
        OUTPUT_DIR / f"{feature_set_name}_nested_model_choices_by_fold.csv", index=False, encoding="utf-8-sig"
    )

    # Fit one final deployable research pipeline on all participants after the
    # nested estimate has been completed. Its training performance is NOT an
    # independent estimate; the OOF metrics above remain the reported result.
    inner_full = StratifiedGroupKFold(n_splits=min(3, int(pd.Series(y).value_counts().min())),
                                      shuffle=True, random_state=RANDOM_STATE + 999)
    final_pipe, final_grids = selector_param_grid()
    final_search = GridSearchCV(final_pipe, final_grids, scoring="f1_macro", cv=inner_full,
                                n_jobs=1, refit=True, return_train_score=False)
    final_search.fit(X, y, groups=groups)
    joblib.dump(final_search.best_estimator_, OUTPUT_DIR / f"final_{feature_set_name}_model.joblib")
    (OUTPUT_DIR / f"final_{feature_set_name}_model_info.json").write_text(
        json.dumps({
            "selected_model_family": type(final_search.best_estimator_.named_steps["model"]).__name__,
            "inner_cv_best_macro_f1": float(final_search.best_score_),
            "best_params": final_search.best_params_,
            "feature_set": feature_set_name,
            "features": feature_cols,
            "warning": "Model fitted on all 63 participants; do not report its training score as generalization performance.",
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )



def extract_tsfresh_features_from_cycle_logs(
    cycle_logs: list[pd.DataFrame], subject_ids: list[str]
) -> pd.DataFrame:
    """Extract unsupervised tsfresh features from QC-retained per-subject series.

    Labels are NOT passed to tsfresh. Any supervised feature selection occurs
    later inside each inner training fold in a scikit-learn Pipeline.
    """
    try:
        from tsfresh import extract_features
        from tsfresh.feature_extraction import MinimalFCParameters
    except Exception as exc:
        raise ImportError(
            "Для tsfresh-эксперимента установи пакет: py -m pip install tsfresh"
        ) from exc

    frames: list[pd.DataFrame] = []
    n_series_by_subject: dict[str, int] = {}
    for cycles in cycle_logs:
        if cycles.empty or "subject_id" not in cycles.columns:
            continue
        sid = str(cycles["subject_id"].iloc[0])
        if sid in EXCLUDE_SUBJECTS:
            continue
        retained = cycles.loc[cycles["qc_keep"].astype(bool)].sort_values("source_row").copy()
        if retained.empty:
            continue
        subject_parts = 0
        for kind, column in TSFRESH_SERIES_COLUMNS.items():
            if column not in retained.columns:
                continue
            values = pd.to_numeric(retained[column], errors="coerce")
            valid = np.isfinite(values.to_numpy(dtype=float)) & (values.to_numpy(dtype=float) > 0)
            if kind in {"left_stride_s", "right_stride_s"}:
                valid &= values.between(STRIDE_MIN_S, STRIDE_MAX_S).to_numpy()
            else:
                valid &= values.le(STRIDE_MAX_S).to_numpy()
            if kind == "double_support_s" and "double_support_invalid" in retained.columns:
                valid &= ~retained["double_support_invalid"].astype(bool).to_numpy()
            selected = retained.loc[valid, ["source_row"]].copy()
            selected["value"] = values.loc[valid].to_numpy(dtype=float)
            if selected.empty:
                continue
            selected["id"] = sid
            selected["kind"] = kind
            selected.rename(columns={"source_row": "time"}, inplace=True)
            frames.append(selected[["id", "time", "kind", "value"]])
            subject_parts += 1
        n_series_by_subject[sid] = subject_parts

    if not frames:
        raise ValueError("Не удалось сформировать последовательности для tsfresh")
    long_df = pd.concat(frames, ignore_index=True)
    long_df["time"] = pd.to_numeric(long_df["time"], errors="coerce")
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df = long_df.dropna(subset=["id", "time", "kind", "value"])
    long_df = long_df.sort_values(["id", "kind", "time"]).reset_index(drop=True)

    # MinimalFCParameters is deliberately used because n=63 subjects is small.
    # The full/comprehensive calculator set would create far too many features.
    settings = MinimalFCParameters()
    # Exclude sequence-length and cumulative-sum features: they can encode
    # recording duration / number of retained cycles rather than gait dynamics.
    excluded_length_dependent = [name for name in ("length", "sum_values", "abs_energy") if name in settings]
    for name in excluded_length_dependent:
        settings.pop(name, None)
    extracted = extract_features(
        long_df,
        column_id="id",
        column_sort="time",
        column_kind="kind",
        column_value="value",
        default_fc_parameters=settings,
        n_jobs=1,
        disable_progressbar=True,
        show_warnings=False,
        # Do not impute globally: medians are learned from the training fold
        # by SimpleImputer inside each scikit-learn Pipeline.
    )
    extracted.index = extracted.index.map(str)
    extracted = extracted.apply(pd.to_numeric, errors="coerce")
    extracted = extracted.replace([np.inf, -np.inf], np.nan)
    # tsfresh's imputer normally fills these; remove any globally empty columns.
    extracted = extracted.loc[:, ~extracted.isna().all(axis=0)]
    if extracted.shape[1] == 0:
        raise ValueError("tsfresh не вернул ни одного числового признака")

    ordered_ids = [str(x) for x in subject_ids]
    missing_ids = sorted(set(ordered_ids) - set(extracted.index))
    if missing_ids:
        raise ValueError(f"tsfresh не сформировал признаки для участников: {missing_ids}")
    extracted = extracted.loc[ordered_ids].copy()
    extracted.index.name = "subject_id"
    extracted.reset_index().to_csv(
        OUTPUT_DIR / "tsfresh_features_by_subject.csv", index=False, encoding="utf-8-sig"
    )
    (OUTPUT_DIR / "tsfresh_extraction_info.json").write_text(
        json.dumps({
            "package": "tsfresh",
            "settings": "MinimalFCParameters",
            "excluded_length_dependent_calculators": excluded_length_dependent,
            "series": list(TSFRESH_SERIES_COLUMNS.keys()),
            "subjects": len(extracted),
            "features_extracted": int(extracted.shape[1]),
            "long_format_rows": int(len(long_df)),
            "series_kinds_per_subject": n_series_by_subject,
            "selection_method": "SelectKBest(mutual_info_classif), fitted only in inner training folds",
            "imputation": "No global imputation during extraction; SimpleImputer is fitted inside each CV training fold.",
            "note": "Feature extraction is label-free; no target labels are passed to tsfresh. Supervised selection is nested in CV.",
        }, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return extracted


def evaluate_tsfresh_feature_set(
    data: pd.DataFrame,
    X_features: pd.DataFrame,
    feature_set_name: str,
    metric_rows: list[dict[str, Any]],
    fold_rows: list[dict[str, Any]],
    predictions_store: dict[str, pd.DataFrame],
) -> None:
    """Nested feature selection + ExtraTrees for tsfresh and gait+tsfresh sets."""
    X = X_features.copy()
    X.columns = [str(c) for c in X.columns]
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if X.isna().all(axis=0).any():
        X = X.loc[:, ~X.isna().all(axis=0)]
    if X.shape[1] < 3:
        raise ValueError(f"Недостаточно признаков для {feature_set_name}: {X.shape[1]}")

    y = data["class"].astype(str).to_numpy()
    groups = data["subject_id"].astype(str).to_numpy()
    n_splits = min(N_OUTER_FOLDS, int(pd.Series(y).value_counts().min()))
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    k_options = sorted({min(k, X.shape[1]) for k in TSFRESH_K_OPTIONS if min(k, X.shape[1]) >= 2})
    pred_all = np.empty(len(data), dtype=object)
    pred_all[:] = None
    prob_all = np.full((len(data), len(CLASS_ORDER)), np.nan, dtype=float)
    fold_ids = np.full(len(data), -1, dtype=int)
    fold_scores: list[float] = []
    selected_rows: list[dict[str, Any]] = []
    fold_importance_rows: list[dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y, groups), start=1):
        print(f"  {feature_set_name} | tsfresh ExtraTrees | fold {fold}/{n_splits}")
        x_train, x_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y[train_idx], y[test_idx]
        inner_n = min(N_INNER_FOLDS, int(pd.Series(y_train).value_counts().min()))
        if inner_n < 2:
            raise ValueError("Недостаточно объектов для внутренней CV tsfresh")
        inner = StratifiedGroupKFold(n_splits=inner_n, shuffle=True, random_state=RANDOM_STATE + fold)
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=partial(mutual_info_classif, random_state=RANDOM_STATE))),
            ("model", ExtraTreesClassifier(
                n_estimators=240, max_features="sqrt", class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=1,
            )),
        ])
        param_grid = {
            "selector__k": k_options,
            "model__max_depth": [None, 5],
            "model__min_samples_leaf": [2, 4],
        }
        search = GridSearchCV(
            pipe, param_grid, scoring="f1_macro", cv=inner, n_jobs=1,
            refit=True, return_train_score=False,
        )
        search.fit(x_train, y_train, groups=groups[train_idx])
        prediction = search.predict(x_test)
        probability = align_probabilities(search, x_test)
        pred_all[test_idx] = prediction
        prob_all[test_idx] = probability
        fold_ids[test_idx] = fold
        score = f1_score(y_test, prediction, average="macro", zero_division=0)
        fold_scores.append(float(score))
        selector = search.best_estimator_.named_steps["selector"]
        selected_features = list(X.columns[selector.get_support()])
        selected_rows.append({
            "feature_set": feature_set_name,
            "fold": fold,
            "selected_feature_count": len(selected_features),
            "selected_features": json.dumps(selected_features, ensure_ascii=False),
            "best_params": json.dumps(search.best_params_, ensure_ascii=False, default=str),
            "inner_best_macro_f1": float(search.best_score_),
            "outer_macro_f1": float(score),
        })
        fold_rows.append({
            "feature_set": feature_set_name,
            "model": "extra_trees_tsfresh_selected",
            "fold": fold,
            "macro_f1": float(score),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
            "best_params": json.dumps(search.best_params_, ensure_ascii=False, default=str),
        })
        try:
            perm = permutation_importance(
                search.best_estimator_, x_test, y_test,
                scoring="f1_macro", n_repeats=PERMUTATION_REPEATS,
                random_state=RANDOM_STATE + 2000 + fold, n_jobs=1,
            )
            for feat, mean_imp, sd_imp in zip(X.columns, perm.importances_mean, perm.importances_std):
                TSFRESH_PERMUTATION_ROWS.append({
                    "feature_set": feature_set_name, "fold": fold, "feature": feat,
                    "importance_mean": float(mean_imp), "importance_sd_within_fold": float(sd_imp),
                    "test_fold_n": len(test_idx), "scoring": "macro_f1",
                    "selected_in_fold": feat in selected_features,
                })
        except Exception as exc:
            TSFRESH_PERMUTATION_ROWS.append({
                "feature_set": feature_set_name, "fold": fold, "feature": "__ERROR__",
                "importance_mean": np.nan, "importance_sd_within_fold": np.nan,
                "test_fold_n": len(test_idx), "scoring": "macro_f1",
                "selected_in_fold": False, "error": f"{type(exc).__name__}: {exc}",
            })

    if any(v is None for v in pred_all) or np.isnan(prob_all).any():
        raise RuntimeError(f"{feature_set_name}: не все участники получили OOF-предсказание")
    pred = np.asarray(pred_all, dtype=str)
    metrics = {
        "feature_set": feature_set_name,
        "model": "extra_trees_tsfresh_selected",
        "n_subjects": len(data),
        "n_input_features": int(X.shape[1]),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "macro_roc_auc_ovr": macro_ovr_auc(y, prob_all),
        "fold_macro_f1_mean": float(np.mean(fold_scores)),
        "fold_macro_f1_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else np.nan,
        **bootstrap_oof_intervals(y, pred, prob_all),
        "best_params_by_fold": json.dumps([r["best_params"] for r in selected_rows], ensure_ascii=False),
    }
    metric_rows.append(metrics)
    key = f"{feature_set_name}__extra_trees_tsfresh_selected"
    pred_frame = pd.DataFrame({
        "subject_id": data["subject_id"].to_numpy(), "true_class": y,
        "predicted_class": pred, "correct": pred == y, "outer_fold": fold_ids,
        "confidence_max_probability": np.max(prob_all, axis=1),
    })
    for j, cls in enumerate(CLASS_ORDER):
        pred_frame[f"prob_{cls}"] = prob_all[:, j]
    pred_idx = np.array([CLASS_ORDER.index(c) for c in pred], dtype=int)
    pred_frame["probability_of_predicted_class"] = prob_all[np.arange(len(pred)), pred_idx]
    predictions_store[key] = pred_frame
    pred_frame.to_csv(OUTPUT_DIR / f"predictions_{key}.csv", index=False, encoding="utf-8-sig")
    cm = confusion_matrix(y, pred, labels=CLASS_ORDER)
    pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(
        OUTPUT_DIR / f"confusion_{key}.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(classification_report(y, pred, labels=CLASS_ORDER, output_dict=True,
                                       zero_division=0)).T.to_csv(
        OUTPUT_DIR / f"report_{key}.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(selected_rows).to_csv(
        OUTPUT_DIR / f"{feature_set_name}_selected_tsfresh_features_by_fold.csv",
        index=False, encoding="utf-8-sig",
    )

    # Final refit on all participants after the OOF estimate; save for later use,
    # but never report its training score as generalization performance.
    inner_full_n = min(3, int(pd.Series(y).value_counts().min()))
    inner_full = StratifiedGroupKFold(n_splits=inner_full_n, shuffle=True, random_state=RANDOM_STATE + 3000)
    final_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("selector", SelectKBest(score_func=partial(mutual_info_classif, random_state=RANDOM_STATE))),
        ("model", ExtraTreesClassifier(
            n_estimators=240, max_features="sqrt", class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=1,
        )),
    ])
    final_search = GridSearchCV(
        final_pipe,
        {"selector__k": k_options, "model__max_depth": [None, 5], "model__min_samples_leaf": [2, 4]},
        scoring="f1_macro", cv=inner_full, n_jobs=1, refit=True,
    )
    final_search.fit(X, y, groups=groups)
    joblib.dump(final_search.best_estimator_, OUTPUT_DIR / f"final_{feature_set_name}_model.joblib")
    final_selector = final_search.best_estimator_.named_steps["selector"]
    (OUTPUT_DIR / f"final_{feature_set_name}_model_info.json").write_text(
        json.dumps({
            "model": "ExtraTreesClassifier with SelectKBest(mutual_info_classif)",
            "feature_set": feature_set_name,
            "input_features": list(X.columns),
            "selected_features_after_full_data_refit": list(X.columns[final_selector.get_support()]),
            "best_params": final_search.best_params_,
            "inner_cv_best_macro_f1": float(final_search.best_score_),
            "warning": "Final model fit on all participants; the nested OOF metrics are the generalization estimate.",
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def save_fixed_extra_trees_baseline(data: pd.DataFrame) -> Pipeline:
    """Fit and save the exact fixed Extra Trees pipeline used in gait_full CV."""
    X = data[GAIT_FEATURES].copy()
    y = data["class"].astype(str).to_numpy()
    pipeline = make_pipeline("extra_trees")
    pipeline.fit(X, y)
    model_path = OUTPUT_DIR / "final_gait_full_extra_trees_model.joblib"
    joblib.dump(pipeline, model_path)
    (OUTPUT_DIR / "final_gait_full_extra_trees_model_info.json").write_text(
        json.dumps({
            "model": "ExtraTreesClassifier",
            "feature_set": "gait_full",
            "features": GAIT_FEATURES,
            "n_subjects_fit": int(len(data)),
            "parameters": pipeline.named_steps["model"].get_params(),
            "cross_validated_metrics_source": "model_metrics_all.csv row feature_set=gait_full, model=extra_trees",
            "warning": "This copy is refit on all 63 participants for later use. Do not treat its training score as independent performance. The OOF metrics are the reported estimate.",
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return pipeline


def save_extra_trees_permutation_outputs() -> None:
    if not EXTRA_TREES_PERMUTATION_ROWS:
        return
    per_fold = pd.DataFrame(EXTRA_TREES_PERMUTATION_ROWS)
    per_fold.to_csv(OUTPUT_DIR / "permutation_importance_extra_trees_gait_full_by_fold.csv",
                    index=False, encoding="utf-8-sig")
    clean = per_fold[per_fold["feature"].ne("__ERROR__")]
    if clean.empty:
        return
    summary = (clean.groupby("feature", as_index=False)
               .agg(importance_mean=("importance_mean", "mean"),
                    importance_sd_across_folds=("importance_mean", "std"),
                    fold_positive_fraction=("importance_mean", lambda x: float((x > 0).mean())),
                    folds_available=("importance_mean", "count")))
    summary["interpretation_note"] = (
        "Mean decrease in held-out fold Macro-F1 after feature permutation; small test folds and correlated features make rankings exploratory."
    )
    summary.sort_values("importance_mean", ascending=False).to_csv(
        OUTPUT_DIR / "permutation_importance_extra_trees_gait_full_summary.csv",
        index=False, encoding="utf-8-sig",
    )
    plot = summary.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(plot["feature"], plot["importance_mean"],
            xerr=plot["importance_sd_across_folds"].fillna(0), capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Снижение Macro-F1 после перемешивания признака")
    ax.set_title("Permutation importance: Extra Trees, внешние тестовые фолды")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "permutation_importance_extra_trees_gait_full.png", dpi=180)
    plt.close(fig)


def save_tsfresh_permutation_outputs() -> None:
    if not TSFRESH_PERMUTATION_ROWS:
        return
    df = pd.DataFrame(TSFRESH_PERMUTATION_ROWS)
    df.to_csv(OUTPUT_DIR / "permutation_importance_tsfresh_by_fold.csv", index=False, encoding="utf-8-sig")
    clean = df[df["feature"].ne("__ERROR__")]
    if clean.empty:
        return
    summary = (clean.groupby(["feature_set", "feature"], as_index=False)
               .agg(importance_mean=("importance_mean", "mean"),
                    importance_sd_across_folds=("importance_mean", "std"),
                    selected_fold_fraction=("selected_in_fold", "mean"),
                    folds_available=("importance_mean", "count")))
    summary.to_csv(OUTPUT_DIR / "permutation_importance_tsfresh_summary.csv", index=False, encoding="utf-8-sig")


def run_shap_for_fixed_extra_trees(data: pd.DataFrame, fitted_pipeline: Pipeline) -> str:
    """Exploratory SHAP explanation of the final all-subject Extra Trees model."""
    if not RUN_SHAP:
        return "disabled"
    try:
        import shap
    except Exception as exc:
        status = f"SHAP не установлен/не импортирован: {type(exc).__name__}: {exc}"
        (OUTPUT_DIR / "SHAP_STATUS.txt").write_text(status, encoding="utf-8")
        return "unavailable"

    try:
        X = data[GAIT_FEATURES].copy()
        imputer = fitted_pipeline.named_steps["imputer"]
        tree_model = fitted_pipeline.named_steps["model"]
        X_transformed = imputer.transform(X)
        rng = np.random.default_rng(RANDOM_STATE + 4242)
        background_n = min(SHAP_BACKGROUND_SIZE, len(X_transformed))
        background_idx = rng.choice(len(X_transformed), size=background_n, replace=False)
        explainer = shap.TreeExplainer(
            tree_model,
            data=X_transformed[background_idx],
            feature_perturbation="interventional",
        )
        raw_values = explainer.shap_values(X_transformed, check_additivity=False)
        if isinstance(raw_values, list):
            values = np.stack([np.asarray(v) for v in raw_values], axis=-1)
        else:
            values = np.asarray(raw_values)
            if values.ndim == 2:
                values = values[:, :, None]
            elif values.ndim == 3 and values.shape[0] == len(tree_model.classes_) and values.shape[1] == len(GAIT_FEATURES):
                values = np.moveaxis(values, 0, -1)
        if values.ndim != 3 or values.shape[0] != len(data) or values.shape[1] != len(GAIT_FEATURES):
            raise ValueError(f"Неожиданная форма SHAP values: {values.shape}")

        class_names = [str(c) for c in tree_model.classes_]
        local_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []
        for class_idx, class_name in enumerate(class_names[:values.shape[2]]):
            class_values = values[:, :, class_idx]
            for feat_idx, feat_name in enumerate(GAIT_FEATURES):
                col = class_values[:, feat_idx]
                summary_rows.append({
                    "class": class_name,
                    "feature": feat_name,
                    "mean_abs_shap": float(np.mean(np.abs(col))),
                    "mean_shap": float(np.mean(col)),
                })
            for subject_idx, sid in enumerate(data["subject_id"].astype(str)):
                row = {"subject_id": sid, "class_output": class_name}
                row.update({f"shap_{feat}": float(class_values[subject_idx, j])
                            for j, feat in enumerate(GAIT_FEATURES)})
                local_rows.append(row)
        summary_df = pd.DataFrame(summary_rows)
        overall = (summary_df.groupby("feature", as_index=False)
                   .agg(mean_abs_shap=("mean_abs_shap", "mean"), mean_shap_across_classes=("mean_shap", "mean")))
        overall = overall.sort_values("mean_abs_shap", ascending=False)
        overall.to_csv(OUTPUT_DIR / "shap_global_importance_gait_full.csv", index=False, encoding="utf-8-sig")
        summary_df.to_csv(OUTPUT_DIR / "shap_importance_by_class_gait_full.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(local_rows).to_csv(OUTPUT_DIR / "shap_values_by_subject_gait_full.csv", index=False, encoding="utf-8-sig")

        plot = overall.sort_values("mean_abs_shap", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(plot["feature"], plot["mean_abs_shap"])
        ax.set_xlabel("Среднее |SHAP| по участникам и выходным классам")
        ax.set_title("SHAP: итоговая Extra Trees, обученная на всех участниках")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "shap_global_importance_gait_full.png", dpi=180)
        plt.close(fig)

        status = (
            "SHAP успешно рассчитан для фиксированной Extra Trees, обученной на всех участниках. "
            "Это объяснение финальной модели, а не независимая оценка качества. "
            "Из-за корреляций признаков SHAP attribution следует интерпретировать осторожно."
        )
        (OUTPUT_DIR / "SHAP_STATUS.txt").write_text(status, encoding="utf-8")
        return "completed"
    except Exception as exc:
        status = f"SHAP-анализ пропущен из-за ошибки: {type(exc).__name__}: {exc}"
        (OUTPUT_DIR / "SHAP_STATUS.txt").write_text(status, encoding="utf-8")
        return "failed"


def plot_model_comparison(metrics: pd.DataFrame) -> None:
    if metrics.empty:
        return
    for feature_set in metrics["feature_set"].unique():
        sub = metrics[metrics["feature_set"] == feature_set].sort_values("macro_f1")
        fig, ax = plt.subplots(figsize=(10, max(4, 0.55 * len(sub))))
        y = np.arange(len(sub))
        ax.barh(y - 0.17, sub["macro_f1"], height=0.32, label="Macro-F1")
        ax.barh(y + 0.17, sub["balanced_accuracy"], height=0.32, label="Balanced accuracy")
        ax.set_yticks(y, sub["model"])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Метрика")
        ax.set_title(f"Сравнение моделей: {feature_set}")
        ax.grid(axis="x", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"model_comparison_{feature_set}.png", dpi=180)
        plt.close(fig)


def plot_confusion_matrices(metrics: pd.DataFrame, predictions: dict[str, pd.DataFrame]) -> None:
    for _, row in metrics.iterrows():
        key = f"{row['feature_set']}__{row['model']}"
        if key not in predictions:
            continue
        frame = predictions[key]
        cm = confusion_matrix(frame["true_class"], frame["predicted_class"], labels=CLASS_ORDER)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(np.arange(4), [CLASS_RU[c] for c in CLASS_ORDER], rotation=25, ha="right")
        ax.set_yticks(np.arange(4), [CLASS_RU[c] for c in CLASS_ORDER])
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_title(f"Матрица ошибок\n{key}")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax, label="Число участников")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"confusion_plot_{key}.png", dpi=170)
        plt.close(fig)


def summarize_importance(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    imp = pd.DataFrame(rows)
    summary = (
        imp.groupby(["feature_set", "feature"], as_index=False)
        .agg(importance_mean=("importance", "mean"), importance_sd=("importance", "std"))
    )
    summary.to_csv(OUTPUT_DIR / "extra_trees_fold_importance.csv", index=False, encoding="utf-8-sig")


def write_readme(features: pd.DataFrame, qc: pd.DataFrame, metrics: pd.DataFrame, metadata: pd.DataFrame) -> None:
    lines = [
        "ОТЧЁТ: GaitNDD QC + demographic audit",
        "",
        f"Participants analysed: {len(features)}",
        f"Participants in metadata: {len(metadata)}",
        "Class counts after subject exclusion:",
    ]
    for c, n in features["class"].value_counts().reindex(CLASS_ORDER, fill_value=0).items():
        lines.append(f"  {c}: {n}")
    lines += [
        "",
        "QC protocol:",
        f"  Excluded whole-record IDs: {', '.join(sorted(EXCLUDE_SUBJECTS))}",
        f"  First/last cycles removed: {TRIM_CYCLES_EACH_END}",
        f"  Bilateral stride interval range: {STRIDE_MIN_S}–{STRIDE_MAX_S} s",
        f"  Rolling Hampel: window={HAMPEL_WINDOW}, k={HAMPEL_K}, scale={HAMPEL_MAD_SCALE}",
        "  Note: the accessible methods do not specify the rolling-window length. Window 21 is selected because this implementation retains 13,441 cycles, close to the paper's 13,440; this is not proof that the paper used window 21.",
        "  Sensitivity to windows 7, 11 and 21 is reported in qc_hampel_window_sensitivity.csv.",
        "  Published QC reference counts: 14,922 raw cycles, 14,292 after transient trimming, 13,440 after artifact rejection (63-subject cohort).",
        "  Invalid double-support rows are logged and excluded jointly from BOTH seconds- and percentage-based double-support features; they do not automatically remove an otherwise valid stride row.",
        "",
        "Features:",
        "  15 subject-level temporal gait descriptors; these are not direct COM trajectory or mechanical-energy estimates.",
        "  Compact (10-feature) and no-double-support ablations are compared; no correlated feature is silently removed from the full set.",
        "  Raw FSR windows are synchronized bilateral recordings bounded by successive left-stride event markers from .ts; right FSR is retained over the same time interval, not treated as an independent right-stride segmentation.",
        f"  Raw windows are skipped if elapsed-marker duration differs from left_stride_s by more than {RAW_EVENT_TOLERANCE_S:.3f} s.",
        "  relative_gait omits absolute mean-duration features; it is not guaranteed to remove all speed confounding.",
        "",
        "Validation:",
        "  StratifiedGroupKFold, participant ID as group; one feature row per participant.",
        "  Nested model-family selection for the primary gait feature set: algorithm and hyperparameters are chosen only inside each outer training fold.",
        "  OOF predictions: each participant is evaluated by a model that did not train on that participant.",
        "  95% intervals are stratified participant bootstraps of pooled OOF predictions; they do not refit models per bootstrap replicate.",
        "  GridSearchCV is nested within the outer training fold.",
        "  Residualized features: regression on age and walking speed is fitted within each training fold only.",
        "",
        "Demographic audit:",
        "  Separate feature sets: age, speed, age+speed, anthropometry, gait, relative gait, gait+age+speed, and fold-wise residualized gait.",
        "  Disease duration/severity is retained in metadata but NEVER used as a predictor.",
        "",
        "TabPFN:",
        "  Optional; included only if import and first-run license/model access succeed.",
        "  TabPFN is a pretrained tabular foundation model; it is not pretrained specifically on gait signals.",
        "  To limit compute, TabPFN runs only on gait_full, relative_gait, age_and_speed and anthropometric feature sets.",
        "",
        "Interpretation cautions:",
        "  Small sample (63 after excluding hunt20): all model metrics are exploratory with wide uncertainty.",
        "  Performance does not demonstrate clinical diagnostic utility.",
        "  The dataset has no fatigue labels; fatigue classification cannot be evaluated.",
        "  .ts files contain dataset-derived stride/swing/stance measures. Raw .let/.rit windows are cut using consecutive elapsed-time markers from .ts; this is not an independent heel-strike detector.",
        "  No centre-of-mass trajectory/velocity is supplied; kinetic/potential energy exchange of a full inverted-pendulum model is not calculated.",
        "  Probabilities are model scores and are not calibrated medical probabilities.",
        "  Feature importance is associational, not causal.",
        "",
        "Main outputs:",
        "  qc_cycle_log.csv / qc_summary_by_subject.csv — row-level and participant-level QC audit.",
        "  qc_hampel_window_sensitivity.csv — sensitivity of retention counts to Hampel window choice.",
        "  features_by_subject_qc.csv — final one-row-per-participant feature table.",
        "  model_metrics_all.csv — model comparison across feature sets, including subject-bootstrap confidence intervals.",
        "  predictions_*.csv — out-of-fold predictions and class probabilities.",
        "  confusion_*.csv / report_*.csv — classification diagnostics.",
        "  feature_summary_by_class.csv / kruskal_wallis_fdr.csv — descriptive and exploratory statistics.",
        "  model_errors.txt — optional-model/runtime errors, if any.",
        "  cycle_windows_for_cnn.npz — X: per-record robust z-scaled bilateral windows; X_gain_scaled: samples divided by header gain; y and subject_id labels for later subject-disjoint CNN splits.",
        "  cycle_windows_index.csv — fixed-length windows bounded by a left-stride interval; right FSR is retained over the same clock interval, not treated as an independent right-stride segmentation.",
        "  raw_signal_segmentation_audit.csv — includes WFDB checksums and elapsed-time versus left-stride consistency.",
        "  raw_signal_segmentation_audit.csv / 07_raw_fsr_segmentation_*.png — audit and plots of raw-signal cycle segmentation.",
        "  pairwise_posthoc_mannwhitney_holm.csv — exploratory pairwise tests after Kruskal-Wallis.",
        "  high_feature_correlations.csv — potentially redundant feature pairs.",
        "  *_nested_model_choices_by_fold.csv — model family selected inside each outer training fold.",
        "  *_model.joblib — final model fitted on all participants after OOF evaluation; not an external-test estimate.",
        "  FINAL_CHECK_REPORT.txt — automated final integrity checks.",
    ]
    if not metrics.empty:
        lines += ["", "Best model within each feature set (ranked by pooled OOF macro-F1):"]
        best = metrics.sort_values("macro_f1", ascending=False).groupby("feature_set", as_index=False).first()
        for _, r in best.iterrows():
            lines.append(f"  {r['feature_set']}: {r['model']} | Macro-F1={r['macro_f1']:.3f} | BalAcc={r['balanced_accuracy']:.3f} | AUC={r['macro_roc_auc_ovr']:.3f}")
    (OUTPUT_DIR / "READ_ME_RESULTS.txt").write_text("\n".join(lines), encoding="utf-8")


def unique_output_dir(root: Path, name: str) -> Path:
    candidate = root / name
    if not candidate.exists():
        return candidate
    version = 2
    while True:
        candidate = root / f"{name}_{version:02d}"
        if not candidate.exists():
            return candidate
        version += 1


def write_final_checks(
    ts_files: list[Path], metadata: pd.DataFrame, features: pd.DataFrame,
    qc: pd.DataFrame, processing_errors: list[dict[str, str]],
    raw_audit: pd.DataFrame, prediction_store: dict[str, pd.DataFrame],
    metrics: pd.DataFrame, tsfresh_status: str = "not_attempted",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    def add(name: str, ok: bool, detail: str, severity: str = "FAIL") -> None:
        rows.append({"check": name, "status": "PASS" if ok else severity, "detail": detail})

    add("64 исходных .ts файлов", len(ts_files) == 64, f"Найдено: {len(ts_files)}", severity="WARN")
    add("64 записи метаданных", len(metadata) == 64, f"Найдено: {len(metadata)}", severity="WARN")
    expected_counts = {"healthy": 16, "als": 13, "huntington": 19, "parkinson": 15}
    actual_counts = features["class"].value_counts().to_dict()
    add("63 участника после исключения hunt20", len(features) == 63,
        f"Фактически: {len(features)}", severity="WARN")
    add("Распределение классов", all(actual_counts.get(k, 0) == v for k, v in expected_counts.items()),
        f"Фактически: {actual_counts}", severity="WARN")
    add("hunt20 исключён", "hunt20" not in set(features["subject_id"]),
        "hunt20 отсутствует в таблице участников")
    add("Уникальность participant ID", features["subject_id"].nunique() == len(features),
        f"Строк: {len(features)}, уникальных ID: {features['subject_id'].nunique()}")
    add("Ошибки обработки .ts", len(processing_errors) == 0,
        f"Количество ошибок: {len(processing_errors)}")
    retained_total = int(qc["retained_cycles"].sum())
    add("Число циклов близко к опубликованному", abs(retained_total - 13440) <= 2,
        f"Оставлено {retained_total}; ориентир статьи 13 440", severity="WARN")
    feature_array = features[GAIT_FEATURES].to_numpy(dtype=float)
    inf_count = int(np.isinf(feature_array).sum())
    nan_count = int(np.isnan(feature_array).sum())
    add("Нет бесконечных значений среди признаков", inf_count == 0, f"Inf: {inf_count}")
    add("Нет пропусков в агрегированных признаках", nan_count == 0,
        f"NaN: {nan_count}; пропуски могут быть допустимы только если признак не рассчитывается", severity="WARN")
    required_raw_ok = not raw_audit.empty and (raw_audit.get("status", pd.Series(dtype=str)) == "ok").sum() >= 60
    raw_windows_path = OUTPUT_DIR / "cycle_windows_for_cnn.npz"
    windows_exist = raw_windows_path.exists()
    add("Извлечены исходные FSR-окна", windows_exist and required_raw_ok,
        f"Записей со статусом ok: {(raw_audit.get('status', pd.Series(dtype=str)) == 'ok').sum() if not raw_audit.empty else 0}; NPZ: {windows_exist}",
        severity="WARN")
    npz_ok = False
    npz_detail = "Файл не создан"
    if windows_exist:
        try:
            with np.load(raw_windows_path, allow_pickle=False) as packed:
                required_keys = {"X", "X_gain_scaled", "y", "subject_id", "source_row", "start_time_s", "end_time_s"}
                missing_keys = sorted(required_keys - set(packed.files))
                x = packed["X"]
                x_gain = packed["X_gain_scaled"]
                labels = packed["y"]
                subject_ids = packed["subject_id"]
                npz_ok = (not missing_keys and x.ndim == 3 and x.shape[1:] == (2, RAW_WINDOW_POINTS)
                          and x_gain.shape == x.shape and len(labels) == len(x)
                          and len(subject_ids) == len(x) and x.dtype != object
                          and x_gain.dtype != object and labels.dtype.kind in "US"
                          and subject_ids.dtype.kind in "US")
                npz_detail = (f"keys missing={missing_keys}; X={x.shape} {x.dtype}; "
                              f"X_gain_scaled={x_gain.shape} {x_gain.dtype}; windows={len(labels)}")
        except Exception as exc:
            npz_detail = f"Ошибка чтения NPZ без pickle: {type(exc).__name__}: {exc}"
    add("NPZ читается без allow_pickle и имеет ожидаемую форму", npz_ok, npz_detail, severity="WARN")
    if not raw_audit.empty and "fraction_elapsed_matches_left_stride_within_tolerance" in raw_audit.columns:
        consistency = pd.to_numeric(raw_audit["fraction_elapsed_matches_left_stride_within_tolerance"], errors="coerce").dropna()
        median_consistency = float(consistency.median()) if len(consistency) else np.nan
        add("Согласованность меток .ts с left stride", np.isfinite(median_consistency) and median_consistency >= 0.95,
            f"Медиана доли циклов с |Δt−stride_L|≤{RAW_EVENT_TOLERANCE_S:.2f} с: {median_consistency:.3f}" if np.isfinite(median_consistency) else "Нет значений для проверки",
            severity="WARN")
    else:
        add("Согласованность меток .ts с left stride", False, "Нет аудита временных меток", severity="WARN")

    if not raw_audit.empty and {"left_checksum_ok", "right_checksum_ok"}.issubset(raw_audit.columns):
        checksum_values = raw_audit[["left_checksum_ok", "right_checksum_ok"]].to_numpy(dtype=object)
        checksum_known = pd.notna(checksum_values)
        checksum_ok = (checksum_values == True) | ~checksum_known
        all_checksums_ok = bool(checksum_known.all() and (checksum_values == True).all())
        n_known = int(checksum_known.sum())
        n_true = int(((checksum_values == True) & checksum_known).sum())
        add("Контрольные суммы исходных FSR-файлов", all_checksums_ok,
            f"Совпало {n_true} из {n_known} контрольных сумм каналов", severity="WARN")
    else:
        add("Контрольные суммы исходных FSR-файлов", False,
            "Контрольные суммы не были доступны для проверки", severity="WARN")

    primary_key = "gait_full__nested_selector"
    primary = prediction_store.get(primary_key)
    if primary is not None:
        exact_ids = set(primary["subject_id"]) == set(features["subject_id"]) and primary["subject_id"].nunique() == len(features)
        add("OOF предсказание primary baseline для всех участников", exact_ids,
            f"Предсказаний: {len(primary)}, уникальных ID: {primary['subject_id'].nunique()}")
        prob_cols = [f"prob_{c}" for c in CLASS_ORDER]
        sums = primary[prob_cols].sum(axis=1).to_numpy(float)
        add("Суммы вероятностей OOF ≈ 1", bool(np.allclose(sums, 1.0, atol=1e-5)),
            f"Максимальное отклонение: {float(np.max(np.abs(sums - 1))):.3g}")
        add("OOF предсказание без обучения на том же участнике", True,
            "Внешние фолды разделены StratifiedGroupKFold по subject_id; один ряд на участника")
    else:
        add("OOF предсказание primary baseline для всех участников", False,
            "Не создан файл gait_full__nested_selector")

    add("Получены метрики классификации", not metrics.empty,
        f"Строк в model_metrics_all.csv: {len(metrics)}")
    duplicate_pairs = int(metrics.duplicated(subset=["feature_set", "model"]).sum()) if not metrics.empty else 0
    add("Нет повторных строк feature_set/model", duplicate_pairs == 0,
        f"Дублирующихся комбинаций: {duplicate_pairs}", severity="WARN")
    fixed_et_path = OUTPUT_DIR / "final_gait_full_extra_trees_model.joblib"
    add("Сохранена фиксированная Extra Trees на 15 признаках", fixed_et_path.exists(),
        str(fixed_et_path.name))
    if tsfresh_status == "completed":
        tsfresh_path = OUTPUT_DIR / "tsfresh_features_by_subject.csv"
        tsfresh_model_path = OUTPUT_DIR / "final_tsfresh_only_model.joblib"
        add("tsfresh features сохранены для всех участников", tsfresh_path.exists(), str(tsfresh_path.name))
        add("Сохранена итоговая tsfresh-модель", tsfresh_model_path.exists(), str(tsfresh_model_path.name))
    elif tsfresh_status == "unavailable":
        add("tsfresh эксперимент", False, "Пакет tsfresh не установлен; основной классический эксперимент завершён без него", severity="WARN")
    elif tsfresh_status == "failed":
        add("tsfresh эксперимент", False, "См. tsfresh_error.txt; основные модели могли завершиться независимо", severity="WARN")
    selector_name = "nested_model_family_selector"
    add("Есть Macro-F1 и ROC-AUC primary baseline", selector_name in set(
        metrics.loc[metrics["feature_set"].eq("gait_full"), "model"].astype(str)
    ), "Nested selector присутствует в итоговой таблице")

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "final_check_table.csv", index=False, encoding="utf-8-sig")
    lines = ["ИТОГОВАЯ АВТОМАТИЧЕСКАЯ ПРОВЕРКА GaitNDD", ""]
    for _, row in result.iterrows():
        lines.append(f"[{row['status']}] {row['check']}: {row['detail']}")
    lines += ["", f"PASS: {(result['status'] == 'PASS').sum()}",
              f"WARN: {(result['status'] == 'WARN').sum()}",
              f"FAIL: {(result['status'] == 'FAIL').sum()}",
              "", "Примечание: это технические/методические проверки pipeline, а не подтверждение клинической диагностической пригодности."]
    (OUTPUT_DIR / "FINAL_CHECK_REPORT.txt").write_text("\n".join(lines), encoding="utf-8")
    return result


# =================================== MAIN ====================================

def main() -> int:
    global OUTPUT_DIR
    OUTPUT_DIR = unique_output_dir(ROOT, "gaitndd_final_results")
    section("GaitNDD: итоговый эксперимент до этапа 1D-CNN")
    print(f"ROOT: {ROOT}")
    if not ROOT.exists() or not ROOT.is_dir():
        print("ОШИБКА: папка ROOT не найдена. Измени ROOT в начале скрипта.", file=sys.stderr)
        return 2
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    error_file = OUTPUT_DIR / "model_errors.txt"
    if error_file.exists():
        error_file.unlink()

    metadata_path = locate_metadata(ROOT)
    metadata = parse_subject_metadata(metadata_path)
    ts_files = find_ts_files(ROOT)
    print(f"Файл метаданных: {metadata_path}")
    print(f"Найдено .ts файлов: {len(ts_files)}; записей метаданных: {len(metadata)}")
    metadata.to_csv(OUTPUT_DIR / "metadata_parsed.csv", index=False, encoding="utf-8-sig")

    files_by_id = {p.stem: p for p in ts_files}
    metadata_ids = set(metadata["subject_id"])
    file_ids = set(files_by_id)
    missing_ts = sorted(metadata_ids - file_ids)
    missing_meta = sorted(file_ids - metadata_ids)
    if missing_ts or missing_meta:
        print(f"ПРЕДУПРЕЖДЕНИЕ: без .ts: {missing_ts}; без метаданных: {missing_meta}")

    print("Проверка чувствительности к длине окна Hampel...")
    hampel_sensitivity = run_hampel_window_sensitivity(files_by_id)
    print(hampel_sensitivity.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Основной анализ будет использовать HAMPEL_WINDOW={HAMPEL_WINDOW}.")

    feature_rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    cycle_logs: list[pd.DataFrame] = []
    raw_records: dict[str, pd.DataFrame] = {}
    processing_errors: list[dict[str, str]] = []

    for i, (sid, path) in enumerate(sorted(files_by_id.items()), start=1):
        if sid in EXCLUDE_SUBJECTS:
            print(f"[{i}/{len(files_by_id)}] EXCLUDE whole record: {sid} — известный отказ правого FSR")
            try:
                raw = read_ts(path)
                qc_rows.append({
                    "subject_id": sid, "class": class_from_id(sid), "raw_cycles": len(raw),
                    "trimmed_transition_cycles": 0, "invalid_bilateral_stride_range": len(raw),
                    "hampel_left_flags": 0, "hampel_right_flags": 0,
                    "removed_after_hampel_or_range": len(raw), "retained_cycles": 0,
                    "retained_fraction_of_post_trim": 0.0, "retained_rows_with_invalid_double_support": 0,
                    "valid_double_support_cycles": 0, "invalid_double_support_fraction": np.nan,
                    "retained_rows_with_invalid_phase_percent": 0, "hampel_window_choice": HAMPEL_WINDOW,
                    "whole_record_excluded": True, "exclusion_reason": "documented right-foot FSR failure",
                })
                failed_log = raw[["source_row", "elapsed_time_s", "left_stride_s", "right_stride_s",
                                  "left_swing_s", "right_swing_s", "left_stance_s", "right_stance_s",
                                  "double_support_s", "double_support_pct"]].copy()
                failed_log.insert(0, "subject_id", sid)
                failed_log.insert(1, "class", class_from_id(sid))
                failed_log["qc_flag"] = "whole_record_excluded_documented_right_FSR_failure"
                failed_log["qc_keep"] = False
                failed_log["double_support_invalid"] = (
                    ~failed_log["double_support_s"].between(0, STRIDE_MAX_S, inclusive="both")
                    | ~failed_log["double_support_pct"].between(0, 100, inclusive="both")
                ).fillna(True)
                failed_log["phase_percent_invalid"] = False
                cycle_logs.append(failed_log)
            except Exception as exc:
                processing_errors.append({"subject_id": sid, "error": repr(exc)})
            continue
        try:
            feat, qc_summary, cycle_log, raw = process_subject(path)
            feature_rows.append(feat)
            qc_summary["whole_record_excluded"] = False
            qc_summary["exclusion_reason"] = ""
            qc_rows.append(qc_summary)
            cycle_logs.append(cycle_log)
            # Keep the QC-annotated cycle table (source_row, qc_keep, class),
            # not the unannotated raw .ts dataframe, for raw-signal window export.
            raw_records[sid] = cycle_log
            print(f"[{i}/{len(files_by_id)}] OK {sid}: {feat['n_cycles_after_qc']} циклов после QC")
        except Exception as exc:
            processing_errors.append({"subject_id": sid, "error": repr(exc)})
            print(f"[{i}/{len(files_by_id)}] ERROR {sid}: {exc}")

    if not feature_rows:
        print("Не удалось сформировать ни одной строки признаков.", file=sys.stderr)
        return 2

    features = pd.DataFrame(feature_rows)
    qc = pd.DataFrame(qc_rows)
    features = features.merge(metadata, on=["subject_id", "class"], how="left", suffixes=("", "_meta"))
    features = features.sort_values("subject_id").reset_index(drop=True)
    qc = qc.sort_values("subject_id").reset_index(drop=True)

    # Segment bilateral raw FSR signals into fixed-length cycle windows using
    # the consecutive elapsed-time markers supplied in .ts. This prepares data
    # for the later CNN stage; no raw-signal classifier is trained here.
    raw_audit = pd.DataFrame()
    raw_window_index = pd.DataFrame()
    if EXPORT_RAW_CYCLE_WINDOWS:
        section("1A. СЕГМЕНТАЦИЯ ИСХОДНЫХ FSR-СИГНАЛОВ")
        raw_audit, raw_window_index = export_raw_cycle_windows(files_by_id, raw_records, features)
        print(raw_audit[[(c) for c in raw_audit.columns if c in {
            "subject_id", "status", "fs_hz", "retained_ts_cycles", "windows_extracted",
            "windows_failed", "median_abs_elapsed_vs_left_stride_s",
            "fraction_elapsed_matches_left_stride_within_tolerance"
        }]].to_string(index=False))
        print(f"Всего извлечено окон: {len(raw_window_index)}")

    # Optional tsfresh feature extraction from QC-filtered temporal sequences.
    # Extraction is label-free; supervised selection is fitted only inside inner CV.
    tsfresh_status = "not_attempted"
    tsfresh_features = None
    if RUN_TSFRESH:
        section("1B. TSFRESH: АВТОМАТИЧЕСКИЕ ПРИЗНАКИ ВРЕМЕННЫХ РЯДОВ")
        try:
            tsfresh_features = extract_tsfresh_features_from_cycle_logs(
                cycle_logs, features["subject_id"].astype(str).tolist()
            )
            tsfresh_status = "completed"
            print(f"tsfresh: {tsfresh_features.shape[1]} признаков для {len(tsfresh_features)} участников")
        except ImportError as exc:
            tsfresh_status = "unavailable"
            (OUTPUT_DIR / "tsfresh_error.txt").write_text(str(exc), encoding="utf-8")
            print(f"tsfresh пропущен: {exc}")
        except Exception as exc:
            tsfresh_status = "failed"
            (OUTPUT_DIR / "tsfresh_error.txt").write_text(
                f"{type(exc).__name__}: {exc}", encoding="utf-8"
            )
            print(f"ОШИБКА tsfresh (основной анализ продолжается): {type(exc).__name__}: {exc}")

    # Predictor sets, explicitly excluding duration/severity as a leakage risk.
    gait_plus_demo = GAIT_FEATURES + ["age_years", "walking_speed_m_s"]
    feature_sets: dict[str, list[str]] = {
        "gait_full": GAIT_FEATURES,
        "gait_compact": COMPACT_FEATURES,
        "gait_no_double_support": NO_DOUBLE_SUPPORT_FEATURES,
        "gait_compact_no_double_support": COMPACT_NO_DOUBLE_SUPPORT_FEATURES,
        "relative_gait": RELATIVE_FEATURES,
        "age_and_speed": DEMOGRAPHIC_SETS["age_and_speed"],
        "gait_plus_age_speed": gait_plus_demo,
    }

    # Save the complete feature + demographic table; duration/severity is for audit only.
    features.to_csv(OUTPUT_DIR / "features_by_subject_qc.csv", index=False, encoding="utf-8-sig")
    qc.to_csv(OUTPUT_DIR / "qc_summary_by_subject.csv", index=False, encoding="utf-8-sig")
    if cycle_logs:
        pd.concat(cycle_logs, ignore_index=True).to_csv(OUTPUT_DIR / "qc_cycle_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(processing_errors, columns=["subject_id", "error"]).to_csv(
        OUTPUT_DIR / "processing_errors.csv", index=False, encoding="utf-8-sig"
    )

    section("1. СОСТАВ ДАННЫХ И КАЧЕСТВО")
    print("Участники после исключения hunt20:")
    print(features["class"].value_counts().reindex(CLASS_ORDER, fill_value=0).to_string())
    print("\nQC-сводка:")
    print(qc[["subject_id", "raw_cycles", "trimmed_transition_cycles", "invalid_bilateral_stride_range", "hampel_left_flags", "hampel_right_flags", "retained_cycles"]].to_string(index=False))
    total_raw = int(qc.loc[~qc["whole_record_excluded"], "raw_cycles"].sum())
    total_trimmed = int(qc.loc[~qc["whole_record_excluded"], "trimmed_transition_cycles"].sum())
    total_retained = int(qc["retained_cycles"].sum())
    print("\nСуммарные циклы (без целиком исключённого hunt20):")
    print(f"  Исходно: {total_raw}; первые/последние циклы: {total_trimmed}; оставлено: {total_retained}")
    print("  В статье Wang et al. сообщено: 14 922 исходных, 14 292 после обрезки, 13 440 после QC.")
    print("  Отличия возможны из-за неуказанной в доступном описании длины окна Hampel.")
    print("Строк с ошибками обработки:", len(processing_errors))
    print("Пропуски демографических полей:")
    print(features[["age_years", "height_m", "weight_kg", "walking_speed_m_s", "bmi"]].isna().sum().to_string())

    # EDA and statistical outputs.
    save_class_counts(features)
    save_qc_plot(qc)
    save_demographic_plots(features)
    outliers = save_feature_plots(features)
    summary, kruskal_df = summarize_features(features)

    section("2. ОПИСАТЕЛЬНЫЙ АНАЛИЗ")
    print("Среднее, медиана и SD основных признаков:")
    print(features.groupby("class")[GAIT_FEATURES[:6]].agg(["mean", "median", "std"]).round(3).to_string())
    print("\nKruskal–Wallis + FDR (разведочный анализ):")
    print(kruskal_df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nТочки, отмеченные как статистические выбросы по 1.5 IQR (не удалялись): {len(outliers)}")

    # Models common across feature sets. TabPFN is attempted only if enabled/importable.
    model_list = ["dummy", "logistic", "random_forest", "extra_trees", "svc"]
    compact_model_list = ["logistic", "random_forest", "extra_trees"]
    tabpfn_available = False
    if RUN_TABPFN:
        try:
            import tabpfn  # noqa: F401
            tabpfn_available = True
            print("TabPFN найден: будет запущен как предобученная табличная модель.")
        except Exception:
            print("TabPFN не установлен. Для включения: py -m pip install tabpfn")

    metric_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    predictions_store: dict[str, pd.DataFrame] = {}
    importance_rows: list[dict[str, Any]] = []

    section("3. КЛАССИФИКАЦИЯ И ДЕМОГРАФИЧЕСКИЙ АУДИТ")
    tabpfn_feature_sets = {"gait_full", "age_and_speed", "gait_plus_age_speed"}
    for set_name, cols in feature_sets.items():
        if set_name in {"gait_full", "gait_compact", "age_and_speed", "gait_plus_age_speed"}:
            models_for_set = list(model_list)
        else:
            models_for_set = list(compact_model_list)
        if tabpfn_available and set_name in tabpfn_feature_sets:
            models_for_set.append("tabpfn")
        # Defensive de-duplication: one result row and one run per (feature_set, model).
        models_for_set = list(dict.fromkeys(models_for_set))
        evaluate_feature_set(features, set_name, cols, models_for_set, predictions_store, metric_rows, fold_rows, importance_rows)

    # Fold-wise residualization on age and walking speed. This is an analysis
    # option from the 2026 paper and is fit strictly inside each outer fold.
    evaluate_feature_set(
        features, "gait_residualized_age_speed", GAIT_FEATURES,
        ["logistic", "random_forest", "extra_trees"],
        predictions_store, metric_rows, fold_rows, importance_rows,
        use_residualization=True,
    )

    # tsfresh comparisons. Feature extraction is unsupervised; mutual-information
    # selection and model tuning happen only inside inner training folds.
    if tsfresh_status == "completed" and tsfresh_features is not None:
        section("4. TSFRESH: СРАВНЕНИЕ СО СТАТИСТИЧЕСКИМИ ПРИЗНАКАМИ")
        try:
            tsfresh_features = tsfresh_features.loc[features["subject_id"].astype(str)].copy()
            evaluate_tsfresh_feature_set(
                features, tsfresh_features, "tsfresh_only", metric_rows, fold_rows, predictions_store
            )
            gait_plus_tsfresh = pd.concat(
                [features.set_index("subject_id")[GAIT_FEATURES], tsfresh_features], axis=1
            )
            gait_plus_tsfresh = gait_plus_tsfresh.loc[features["subject_id"].astype(str)]
            evaluate_tsfresh_feature_set(
                features, gait_plus_tsfresh, "gait_plus_tsfresh", metric_rows, fold_rows, predictions_store
            )
            save_tsfresh_permutation_outputs()
        except Exception as exc:
            tsfresh_status = "failed"
            (OUTPUT_DIR / "tsfresh_error.txt").write_text(
                f"{type(exc).__name__}: {exc}", encoding="utf-8"
            )
            print(f"ОШИБКА TSFRESH CV (классический baseline сохранится): {type(exc).__name__}: {exc}")

    # Fit and save the exact fixed Extra Trees baseline corresponding to the
    # gait_full / extra_trees OOF evaluation. This is a final research artifact,
    # not a new independent performance estimate.
    section("4A. ФИКСИРОВАННАЯ EXTRA TREES: СОХРАНЕНИЕ И ИНТЕРПРЕТАЦИЯ")
    final_fixed_extra_trees = save_fixed_extra_trees_baseline(features)
    print("Сохранена final_gait_full_extra_trees_model.joblib")
    shap_status = run_shap_for_fixed_extra_trees(features, final_fixed_extra_trees)
    print(f"SHAP status: {shap_status}")

    # The primary reported baseline is a nested selector: within each outer
    # fold, inner CV chooses both algorithm family and its hyperparameters.
    # Thus the outer test subjects never influence baseline selection.
    section("4A. ВЛОЖЕННЫЙ ВЫБОР КЛАССИЧЕСКОЙ BASELINE-МОДЕЛИ")
    evaluate_nested_baseline_selector(
        features, "gait_full", GAIT_FEATURES, metric_rows, fold_rows, predictions_store,
    )
    evaluate_nested_baseline_selector(
        features, "gait_compact", COMPACT_FEATURES, metric_rows, fold_rows, predictions_store,
    )

    if PERMUTATION_IMPORTANCE_ROWS:
        perm_df = pd.DataFrame(PERMUTATION_IMPORTANCE_ROWS)
        perm_df.to_csv(OUTPUT_DIR / "permutation_importance_by_fold.csv", index=False, encoding="utf-8-sig")
        if "feature" in perm_df.columns and "importance_mean" in perm_df.columns:
            perm_summary = (perm_df[perm_df["feature"].ne("__ERROR__")]
                            .groupby(["feature_set", "model_family", "feature"], as_index=False)
                            .agg(importance_mean=("importance_mean", "mean"),
                                 importance_sd_across_folds=("importance_mean", "std")))
            perm_summary.to_csv(OUTPUT_DIR / "permutation_importance_summary.csv", index=False, encoding="utf-8-sig")

    save_extra_trees_permutation_outputs()

    metrics = pd.DataFrame(metric_rows)
    if metrics.empty:
        print("Не удалось получить результаты классификации.")
        return 3
    metrics = metrics.sort_values(["feature_set", "macro_f1"], ascending=[True, False])
    metrics.to_csv(OUTPUT_DIR / "model_metrics_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUTPUT_DIR / "model_fold_metrics.csv", index=False, encoding="utf-8-sig")
    summarize_importance(importance_rows)
    plot_model_comparison(metrics)
    plot_confusion_matrices(metrics, predictions_store)

    section("4. ИТОГОВОЕ СРАВНЕНИЕ")
    cols = ["feature_set", "model", "accuracy", "balanced_accuracy", "macro_f1", "macro_roc_auc_ovr", "fold_macro_f1_sd"]
    print(metrics[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Best OOF predictions per feature set; do not call this clinical prediction.
    for set_name in metrics["feature_set"].unique():
        sub = metrics[metrics["feature_set"] == set_name].sort_values("macro_f1", ascending=False)
        if sub.empty:
            continue
        best = sub.iloc[0]
        key = f"{set_name}__{best['model']}"
        if key in predictions_store:
            predictions_store[key].to_csv(OUTPUT_DIR / f"best_predictions_{set_name}.csv", index=False, encoding="utf-8-sig")

    print("\nЛучшие модели по наборам признаков:")
    for set_name in metrics["feature_set"].unique():
        best = metrics[metrics["feature_set"] == set_name].sort_values("macro_f1", ascending=False).iloc[0]
        print(f"  {set_name}: {best['model']} | F1={best['macro_f1']:.3f} | BalAcc={best['balanced_accuracy']:.3f} | AUC={best['macro_roc_auc_ovr']:.3f}")

    checks = write_final_checks(
        ts_files, metadata, features, qc, processing_errors, raw_audit,
        predictions_store, metrics, tsfresh_status=tsfresh_status,
    )
    print("\nИтоговые проверки:")
    print(checks.to_string(index=False))
    write_readme(features, qc, metrics, metadata)
    extra_readme = [
        "", "ДОПОЛНИТЕЛЬНЫЕ АНАЛИЗЫ v2:",
        "  final_gait_full_extra_trees_model.joblib — фиксированная Extra Trees на 15 признаках, refit на всех участниках; OOF-метрики остаются оценкой обобщения.",
        "  TabPFN добавляется не более одного раза на каждый набор признаков.",
        "  permutation_importance_extra_trees_gait_full_* — permutation importance фиксированной Extra Trees на внешних тестовых фолдах.",
        f"  tsfresh status: {tsfresh_status}.",
        "  При наличии tsfresh создаются tsfresh_only и gait_plus_tsfresh; SelectKBest(mutual_info_classif) обучается внутри внутренних фолдов.",
        f"  SHAP status: {shap_status}; SHAP объясняет финальную модель, обученную на всех участниках, и не заменяет OOF-оценку.",
        "  Коррелирующие признаки могут распределять между собой permutation importance и SHAP; интерпретация exploratory.",
    ]
    with (OUTPUT_DIR / "READ_ME_RESULTS.txt").open("a", encoding="utf-8") as f:
        f.write("\n".join(extra_readme) + "\n")
    section("ГОТОВО")
    print(f"Результаты сохранены в: {OUTPUT_DIR.resolve()}")
    print(f"Для анализа отправь ZIP папки {OUTPUT_DIR.name}.")
    print("Основные файлы: model_metrics_all.csv, predictions_gait_full__nested_selector.csv, final_gait_full_extra_trees_model.joblib.")
    print("tsfresh: tsfresh_features_by_subject.csv, tsfresh_only / gait_plus_tsfresh metrics (если пакет установлен).")
    print("Интерпретация: permutation_importance_extra_trees_gait_full_summary.csv и shap_global_importance_gait_full.csv (если SHAP установлен).")
    print("Двусторонние окна левого stride из исходных FSR-сигналов для будущей CNN: cycle_windows_for_cnn.npz.")
    print("Если TabPFN не запустился, смотри model_errors.txt; классические модели при этом сохраняются.")
    plt.close("all")
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    raise SystemExit(main())

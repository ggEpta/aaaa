#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GaitNDD: интегрированный эксперимент с модельными признаками обратного маятника.

Скрипт работает с локальной распакованной копией GaitNDD и не загружает датасет,
не обращается к GitHub/PhysioNet. При RUN_TABPFN=True библиотека TabPFN может
загрузить свои предобученные веса при первом запуске; это не загрузка данных GaitNDD.

Что делает:
1) читает .ts, .hea, .let/.rit и subject-description.txt;
2) повторяет QC-процедуру исходного gaitndd_final_experiment_v2.py;
3) рассчитывает базовые признаки походки;
4) на тех же QC-циклах строит приближённую модель одноопорной фазы обратного маятника;
5) агрегирует механические характеристики по пациентам;
6) сравнивает gait-only, pendulum-only и gait+pendulum классификаторы;
7) при наличии tsfresh проводит дополнительное сравнение;
8) экспортирует сегментированные FSR-циклы для последующего обучения 1D-CNN.

ВАЖНО О ФИЗИЧЕСКОЙ ИНТЕРПРЕТАЦИИ:
- Угол маятника не измеряется в GaitNDD и задаётся гладким шаблоном от -A до +A.
- FSR используется только как относительная подсказка времени смены опоры; сигналы
  нормируются отдельно и НЕ являются силами в Ньютонах.
- Двойная опора не моделируется как двухконтактная динамическая система. Её суммарная
  длительность делится поровну между границами цикла и учитывается при оценке
  длительностей одноопорных фаз.
- Момент является моментом, необходимым для заданной модельной траектории, а НЕ
  измеренным моментом голеностопного/тазобедренного сустава или силой реакции опоры.
- Энергетические характеристики также являются модельными оценками.

Поэтому корректное название добавляемых характеристик: «модельные механические
признаки походки», а не восстановленные измеренные биомеханические параметры.

Запуск в PyCharm:
1) Установить зависимости из блока INSTALL ниже.
2) Указать DATASET_ROOT.
3) Запустить файл.

INSTALL:
    python -m pip install numpy pandas scipy matplotlib scikit-learn joblib
    python -m pip install tsfresh       # необязательно
    python -m pip install tabpfn        # необязательно, для классификатора TabPFN
    python -m pip install pillow        # необязательно, только для GIF
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any
import json
import re
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
import joblib
import os
os.environ["TABPFN_TOKEN"] = "tabpfn_sk_onjptDZMZgwjXv84HyAieRzhCqL2qpIOns31UIBV71Q"


# =============================================================================
# НАСТРОЙКИ ПОЛЬЗОВАТЕЛЯ
# =============================================================================

# Укажи здесь путь к УЖЕ РАСПАКОВАННОЙ локальной папке GaitNDD.
# Это значение взято из настройки ROOT предыдущего финального эксперимента.
DATASET_ROOT = Path(r"C:\Users\Микаэль\Desktop\walk_nir_final\gait-data")

OUTPUT_DIR = DATASET_ROOT / "gaitndd_final_results_v3_pendulum"
RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3

# QC — согласовано с предыдущим финальным скриптом.
TRIM_CYCLES_EACH_END = 5
STRIDE_MIN_S = 0.3
STRIDE_MAX_S = 3.0
HAMPEL_WINDOW = 21                 # нечётное окно; чувствительность можно проверить отдельно
HAMPEL_K = 3.0
HAMPEL_MAD_SCALE = 1.4826
MIN_RETAINED_CYCLES = 20

# Известный системный отказ правого FSR у hunt20.
EXCLUDE_SUBJECTS = {"hunt20"}

# Параметры приближённой модели.
COM_HEIGHT_AS_FRACTION_OF_HEIGHT = 0.53
PENDULUM_ANGLE_AMPLITUDE_DEG = 8.0
SUPPORT_DAMPING_NMS_RAD = 0.8
FSR_TRANSITION_WEIGHT = 0.25
SAMPLES_PER_SUPPORT_PHASE = 60
RAW_EVENT_TOLERANCE_S = 0.02
GRAVITY_M_S2 = 9.80665

# Экспорт двусторонних циклов FSR для следующего этапа с 1D-CNN.
EXPORT_RAW_CYCLE_WINDOWS = True
RAW_WINDOW_POINTS = 128

# Дополнительные эксперименты.
RUN_TSFRESH = True                # при отсутствии пакета будет пропущен
RUN_TABPFN = True                 # при отсутствии/ошибке импорта TabPFN будет пропущен
RUN_PERMUTATION_IMPORTANCE = True

# TabPFN участвует в выборе модели для основных наборов признаков и контролей.
# Для tsfresh-наборов он намеренно не запускается, чтобы ограничить время вычислений.
TABPFN_FEATURE_SETS = {
    "gait_only",
    "pendulum_only",
    "gait_plus_pendulum",
    "anthropometry_control",
    "gait_plus_anthropometry_control",
}
SAVE_EXAMPLE_PENDULUM_PLOTS = True
SAVE_EXAMPLE_PENDULUM_GIF = True  # требует pillow
ANIMATION_SUBJECT_ID = "control1"  # пример: control1, park1, hunt1, als1
ANIMATION_CYCLE_NUMBER = 1

# Классы в исходном датасете определяются префиксом ID участника.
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
    "stride_mean_s", "stride_sd_s", "stride_cv",
    "swing_mean_s", "swing_cv", "swing_mean_pct",
    "stance_mean_s", "stance_cv", "stance_mean_pct",
    "double_support_mean_s", "double_support_mean_pct", "double_support_cv",
    "stride_asymmetry", "swing_asymmetry", "stance_asymmetry",
]

PENDULUM_FEATURES = [
    "mean_peak_support_moment_Nm",
    "cv_peak_support_moment",
    "mean_peak_angular_velocity_rad_s",
    "cv_peak_angular_velocity",
    "mean_peak_angular_acceleration_rad_s2",
    "cv_peak_angular_acceleration",
    "mean_peak_kinetic_energy_J",
    "cv_peak_kinetic_energy",
    "mean_potential_energy_range_J",
    "mean_mechanical_energy_range_J",
    "mean_abs_mechanical_energy_change_J",
    "support_moment_asymmetry",
    "angular_velocity_asymmetry",
    "support_phase_duration_asymmetry",
]

ANTHROPOMETRY_CONTROL_FEATURES = [
    "age_years", "height_m", "weight_kg", "sex_male", "bmi", "walking_speed_m_s",
]

TSFRESH_SERIES_COLUMNS = {
    "left_stride_s": "left_stride_s",
    "right_stride_s": "right_stride_s",
    "left_swing_s": "left_swing_s",
    "right_swing_s": "right_swing_s",
    "left_stance_s": "left_stance_s",
    "right_stance_s": "right_stance_s",
    "double_support_s": "double_support_s",
}


# =============================================================================
# ОБЩИЕ ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================


def section(title: str) -> None:
    print("\n" + "=" * 82)
    print(title)
    print("=" * 82)


def class_from_id(subject_id: str) -> str:
    match = re.match(r"^([a-zA-Z]+)\d+$", subject_id.strip())
    if not match or match.group(1).lower() not in LABELS:
        raise ValueError(f"Неизвестный идентификатор участника: {subject_id}")
    return LABELS[match.group(1).lower()]


def locate_metadata(root: Path) -> Path:
    matches = list(root.rglob("subject-description.txt"))
    if not matches:
        raise FileNotFoundError("Не найден subject-description.txt внутри DATASET_ROOT")
    return sorted(matches, key=lambda p: len(p.parts))[0]


def parse_subject_metadata(path: Path) -> pd.DataFrame:
    """Читает PhysioNet metadata; учитывает перенесённую строку hunt20."""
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
            pending.extend(tokens)
            if len(pending) >= 8:
                flush_pending()
    flush_pending()

    def to_float(value: str) -> float:
        if value.strip().upper() in {"MISSING", "NA", "N/A", "NAN", "-"}:
            return np.nan
        try:
            return float(value)
        except ValueError:
            return np.nan

    rows: list[dict[str, Any]] = []
    for tokens in records:
        if len(tokens) < 8:
            print(f"ПРЕДУПРЕЖДЕНИЕ: неполная строка metadata: {' '.join(tokens)}")
            continue
        sid = tokens[0].lower()
        height = to_float(tokens[3])
        weight = to_float(tokens[4])
        sex = tokens[5].lower()
        rows.append({
            "subject_id": sid,
            "metadata_group_raw": tokens[1],
            "class": class_from_id(sid),
            "age_years": to_float(tokens[2]),
            "height_m": height,
            "weight_kg": weight,
            "sex_male": 1.0 if sex == "m" else (0.0 if sex == "f" else np.nan),
            "walking_speed_m_s": to_float(tokens[6]),
            "duration_severity": to_float(tokens[7]),
            "bmi": weight / height**2 if np.isfinite(weight) and np.isfinite(height) and height > 0 else np.nan,
        })
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Не удалось прочитать subject-description.txt")
    if result["subject_id"].duplicated().any():
        duplicates = result.loc[result["subject_id"].duplicated(), "subject_id"].tolist()
        raise ValueError(f"Повторяющиеся ID в metadata: {duplicates}")
    return result


def find_ts_files(root: Path) -> list[Path]:
    pattern = re.compile(r"^(control|park|hunt|als)\d+$", re.IGNORECASE)
    return sorted(p for p in root.rglob("*.ts") if pattern.match(p.stem))


def read_ts(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if raw.shape[1] != len(TS_COLUMNS):
        raise ValueError(f"{path.name}: ожидалось 13 столбцов, найдено {raw.shape[1]}")
    raw.columns = TS_COLUMNS
    for column in TS_COLUMNS:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw["source_row"] = np.arange(len(raw), dtype=int)
    return raw


def decode_wfdb_212(path: Path, n_samples: int) -> np.ndarray:
    """Декодирование двух знаковых 12-битных отсчётов WFDB format 212 из 3 байт."""
    packed = np.fromfile(path, dtype=np.uint8)
    expected_bytes = (int(n_samples) // 2) * 3 + (2 if int(n_samples) % 2 else 0)
    if len(packed) != expected_bytes:
        raise ValueError(
            f"{path.name}: размер {len(packed)} байт, ожидалось {expected_bytes} для {n_samples} отсчётов"
        )
    n_pairs = n_samples // 2
    triples = packed[: n_pairs * 3].reshape(-1, 3).astype(np.int32)
    first = triples[:, 0] | ((triples[:, 1] & 0x0F) << 8)
    second = ((triples[:, 1] & 0xF0) << 4) | triples[:, 2]

    def sign_extend(values: np.ndarray) -> np.ndarray:
        return np.where(values & 0x800, values - 0x1000, values).astype(np.int16)

    decoded = np.empty(n_samples, dtype=np.int16)
    if n_pairs:
        decoded[0 : 2 * n_pairs : 2] = sign_extend(first)
        decoded[1 : 2 * n_pairs : 2] = sign_extend(second)
    if n_samples % 2:
        last = int(packed[-2]) | ((int(packed[-1]) & 0x0F) << 8)
        decoded[-1] = sign_extend(np.array([last], dtype=np.int32))[0]
    return decoded


def read_wfdb_fsr_record(header_path: Path) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    """Считывает два FSR-канала из .hea и соответствующих .let/.rit файлов."""
    lines = [
        line.strip()
        for line in header_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) < 3:
        raise ValueError(f"{header_path.name}: неполный WFDB header")
    head = lines[0].split()
    if len(head) < 4:
        raise ValueError(f"{header_path.name}: некорректная первая строка header")
    n_signals = int(head[1])
    fs = float(head[2].split("/")[0])
    n_samples = int(head[3])
    if n_signals != 2:
        raise ValueError(f"{header_path.name}: ожидалось 2 канала, получено {n_signals}")

    channels: dict[str, np.ndarray] = {}
    audit: list[dict[str, Any]] = []
    for channel_index, line in enumerate(lines[1 : 1 + n_signals]):
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"{header_path.name}: неполное описание канала: {line}")
        filename = fields[0]
        fmt_match = re.match(r"\d+", fields[1])
        fmt = int(fmt_match.group(0)) if fmt_match else -1
        if fmt != 212:
            raise ValueError(f"{filename}: ожидался формат 212, найден {fields[1]}")
        gain_match = re.match(r"([-+]?\d+(?:\.\d+)?)", fields[2])
        if not gain_match:
            raise ValueError(f"{filename}: не удалось прочитать ADC gain")
        gain = float(gain_match.group(1))
        adc_zero = float(fields[4])
        checksum_expected = None
        if len(fields) > 6:
            try:
                checksum_expected = int(fields[6])
            except ValueError:
                pass
        digital = decode_wfdb_212(header_path.parent / filename, n_samples)
        checksum_calculated = int(np.sum(digital.astype(np.int64)) % 65536)
        checksum_ok = None if checksum_expected is None else checksum_calculated == checksum_expected % 65536
        physical_scaled = (digital.astype(np.float32) - adc_zero) / (gain if gain else 1.0)
        desc = " ".join(fields[7:]).lower() if len(fields) > 7 else ""
        lower_name = filename.lower()
        if lower_name.endswith(".let") or "left" in desc:
            side = "left"
        elif lower_name.endswith(".rit") or "right" in desc:
            side = "right"
        else:
            side = "left" if channel_index == 0 else "right"
        if side in channels:
            raise ValueError(f"{header_path.name}: канал {side} определён дважды")
        channels[side] = physical_scaled
        audit.append({
            "file": filename, "format": fmt, "gain": gain, "adc_zero": adc_zero,
            "samples": len(digital), "checksum_expected": checksum_expected,
            "checksum_calculated_mod65536": checksum_calculated,
            "checksum_ok": checksum_ok, "channel": side,
        })
    if set(channels) != {"left", "right"}:
        raise ValueError(f"{header_path.name}: не удалось определить левый и правый каналы")
    return np.column_stack([channels["left"], channels["right"]]).astype(np.float32), fs, audit


def smooth_signal(values: np.ndarray, window: int = 9) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < 3:
        return values
    window = min(window, len(values) if len(values) % 2 else len(values) - 1)
    kernel = np.ones(window, dtype=float) / window
    pad = window // 2
    return np.convolve(np.pad(values, (pad, pad), mode="edge"), kernel, mode="valid")


def normalize_fsr(signals: np.ndarray) -> np.ndarray:
    """Независимая нормировка каналов FSR в [0,1]; это НЕ силы в Ньютонах."""
    result = np.zeros_like(signals, dtype=float)
    for channel in range(signals.shape[1]):
        filtered = smooth_signal(signals[:, channel], 9)
        low, high = np.nanpercentile(filtered, [5, 99])
        if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-8:
            result[:, channel] = 0.0
        else:
            result[:, channel] = np.clip((filtered - low) / (high - low), 0.0, 1.0)
    return result


def robust_standardize_signal(signal: np.ndarray) -> np.ndarray:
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
    if len(segment) < 2:
        raise ValueError("Слишком короткий сигнал для интерполяции")
    old_x = np.linspace(0.0, 1.0, len(segment))
    new_x = np.linspace(0.0, 1.0, n_points)
    return np.interp(new_x, old_x, segment).astype(np.float32)


def finite_positive(values: Any, upper: float | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    mask = np.isfinite(arr) & (arr > 0)
    if upper is not None:
        mask &= arr <= upper
    return arr[mask]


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
    mean = float(np.mean(arr))
    return float(np.std(arr, ddof=1) / mean) if mean > 0 else np.nan


def paired_asymmetry(left: Any, right: Any, lower: float = 0.0) -> float:
    l = np.asarray(left, dtype=float)
    r = np.asarray(right, dtype=float)
    mask = np.isfinite(l) & np.isfinite(r) & (l > lower) & (r > lower)
    if not mask.any():
        return np.nan
    lm = float(np.mean(l[mask]))
    rm = float(np.mean(r[mask]))
    denom = (lm + rm) / 2.0
    return float(abs(lm - rm) / denom) if denom > 0 else np.nan


# =============================================================================
# QC И БАЗОВЫЕ ПРИЗНАКИ ПОХОДКИ
# =============================================================================


def rolling_hampel_flags(values: pd.Series, window: int, k: float) -> pd.Series:
    from numpy.lib.stride_tricks import sliding_window_view

    if window < 3 or window % 2 == 0:
        raise ValueError("HAMPEL_WINDOW должен быть нечётным числом не меньше 3")
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if len(x) == 0:
        return pd.Series(False, index=values.index, dtype=bool)
    half = window // 2
    padded = np.pad(x, (half, half), mode="constant", constant_values=np.nan)
    windows = sliding_window_view(padded, window_shape=window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(windows, axis=1)
        mads = np.nanmedian(np.abs(windows - medians[:, None]), axis=1)
    finite_counts = np.isfinite(windows).sum(axis=1)
    threshold = k * HAMPEL_MAD_SCALE * mads
    flags = (finite_counts >= max(3, window // 2)) & np.isfinite(x) & np.isfinite(medians) & np.isfinite(mads)
    flags &= np.abs(x - medians) > threshold
    return pd.Series(flags, index=values.index, dtype=bool)


def process_subject(path: Path) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    sid = path.stem.lower()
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
    stride_range_ok = (
        work["left_stride_s"].between(STRIDE_MIN_S, STRIDE_MAX_S, inclusive="both")
        & work["right_stride_s"].between(STRIDE_MIN_S, STRIDE_MAX_S, inclusive="both")
    )
    invalid_range = candidate & ~stride_range_ok
    work.loc[invalid_range, "qc_flag"] = "stride_missing_or_outside_0.3_3.0s"

    range_idx = work.index[candidate & stride_range_ok]
    left_flags = pd.Series(False, index=work.index)
    right_flags = pd.Series(False, index=work.index)
    if len(range_idx):
        left_flags.loc[range_idx] = rolling_hampel_flags(work.loc[range_idx, "left_stride_s"], HAMPEL_WINDOW, HAMPEL_K)
        right_flags.loc[range_idx] = rolling_hampel_flags(work.loc[range_idx, "right_stride_s"], HAMPEL_WINDOW, HAMPEL_K)
    work.loc[left_flags, "qc_flag"] = work.loc[left_flags, "qc_flag"].astype(str) + "|hampel_left_stride"
    work.loc[right_flags, "qc_flag"] = work.loc[right_flags, "qc_flag"].astype(str) + "|hampel_right_stride"
    keep = candidate & stride_range_ok & ~left_flags & ~right_flags
    work.loc[keep, "qc_keep"] = True
    work.loc[keep & (work["qc_flag"] == ""), "qc_flag"] = "kept"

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
    if len(retained) < MIN_RETAINED_CYCLES:
        raise ValueError(f"После QC осталось слишком мало циклов: {len(retained)}")

    stride_pair = np.r_[retained["left_stride_s"].to_numpy(), retained["right_stride_s"].to_numpy()]
    swing_pair = np.r_[
        finite_positive(retained["left_swing_s"], STRIDE_MAX_S),
        finite_positive(retained["right_swing_s"], STRIDE_MAX_S),
    ]
    swing_pct_pair = np.r_[
        retained.loc[retained["left_swing_pct"].between(0, 100), "left_swing_pct"].to_numpy(),
        retained.loc[retained["right_swing_pct"].between(0, 100), "right_swing_pct"].to_numpy(),
    ]
    stance_pair = np.r_[
        finite_positive(retained["left_stance_s"], STRIDE_MAX_S),
        finite_positive(retained["right_stance_s"], STRIDE_MAX_S),
    ]
    stance_pct_pair = np.r_[
        retained.loc[retained["left_stance_pct"].between(0, 100), "left_stance_pct"].to_numpy(),
        retained.loc[retained["right_stance_pct"].between(0, 100), "right_stance_pct"].to_numpy(),
    ]
    ds_valid = ~retained["double_support_invalid"]
    ds_values = retained.loc[ds_valid, "double_support_s"].to_numpy()
    ds_pct_values = retained.loc[ds_valid, "double_support_pct"].to_numpy()
    stride_mean = float(np.mean(stride_pair))

    features: dict[str, Any] = {
        "subject_id": sid,
        "class": label,
        "n_cycles_raw": int(n),
        "n_cycles_after_qc": int(len(retained)),
        "stride_mean_s": stride_mean,
        "stride_sd_s": float(np.std(stride_pair, ddof=1)) if len(stride_pair) > 1 else np.nan,
        "stride_cv": float(np.std(stride_pair, ddof=1) / stride_mean) if len(stride_pair) > 1 and stride_mean > 0 else np.nan,
        "swing_mean_s": float(np.mean(swing_pair)) if len(swing_pair) else np.nan,
        "swing_cv": cv_or_nan(swing_pair, 0, STRIDE_MAX_S),
        "swing_mean_pct": float(np.mean(swing_pct_pair)) if len(swing_pct_pair) else np.nan,
        "stance_mean_s": float(np.mean(stance_pair)) if len(stance_pair) else np.nan,
        "stance_cv": cv_or_nan(stance_pair, 0, STRIDE_MAX_S),
        "stance_mean_pct": float(np.mean(stance_pct_pair)) if len(stance_pct_pair) else np.nan,
        "double_support_mean_s": float(np.mean(ds_values)) if len(ds_values) else np.nan,
        "double_support_mean_pct": float(np.mean(ds_pct_values)) if len(ds_pct_values) else np.nan,
        "double_support_cv": cv_or_nan(ds_values, 0, STRIDE_MAX_S),
        "stride_asymmetry": paired_asymmetry(retained["left_stride_s"], retained["right_stride_s"]),
        "swing_asymmetry": paired_asymmetry(retained["left_swing_s"], retained["right_swing_s"]),
        "stance_asymmetry": paired_asymmetry(retained["left_stance_s"], retained["right_stance_s"]),
    }

    cycle_columns = [
        "source_row", "elapsed_time_s", "left_stride_s", "right_stride_s",
        "left_swing_s", "right_swing_s", "left_swing_pct", "right_swing_pct",
        "left_stance_s", "right_stance_s", "left_stance_pct", "right_stance_pct",
        "double_support_s", "double_support_pct", "qc_flag", "qc_keep",
        "double_support_invalid", "phase_percent_invalid",
    ]
    cycle_log = work[cycle_columns].copy()
    cycle_log.insert(0, "subject_id", sid)
    cycle_log.insert(1, "class", label)

    qc_summary = {
        "subject_id": sid,
        "class": label,
        "raw_cycles": n,
        "trimmed_transition_cycles": int(transition_mask.sum()),
        "invalid_bilateral_stride_range": int(invalid_range.sum()),
        "hampel_left_flags": int(left_flags.sum()),
        "hampel_right_flags": int(right_flags.sum()),
        "retained_cycles": int(keep.sum()),
        "retained_rows_with_invalid_double_support": int(retained["double_support_invalid"].sum()),
        "invalid_double_support_fraction": float(retained["double_support_invalid"].mean()),
        "hampel_window_choice": HAMPEL_WINDOW,
    }
    return features, qc_summary, cycle_log, raw


# =============================================================================
# МОДЕЛЬ ОБРАТНОГО МАЯТНИКА
# =============================================================================


@dataclass
class PendulumParameters:
    body_mass_kg: float
    body_height_m: float
    com_height_m: float
    inertia_about_support_kg_m2: float
    angle_amplitude_rad: float
    gravity_m_s2: float = GRAVITY_M_S2
    support_damping_nms_rad: float = SUPPORT_DAMPING_NMS_RAD
    fsr_transition_weight: float = FSR_TRANSITION_WEIGHT


def make_pendulum_parameters(height_m: float, weight_kg: float) -> PendulumParameters:
    if not np.isfinite(height_m) or height_m <= 0:
        raise ValueError("Нет корректного индивидуального роста в metadata")
    if not np.isfinite(weight_kg) or weight_kg <= 0:
        raise ValueError("Нет корректной индивидуальной массы в metadata")
    com_height = COM_HEIGHT_AS_FRACTION_OF_HEIGHT * height_m
    # Однозвенный маятник с точечной массой на расстоянии l: I = m*l^2.
    return PendulumParameters(
        body_mass_kg=float(weight_kg),
        body_height_m=float(height_m),
        com_height_m=float(com_height),
        inertia_about_support_kg_m2=float(weight_kg * com_height**2),
        angle_amplitude_rad=float(np.deg2rad(PENDULUM_ANGLE_AMPLITUDE_DEG)),
    )


def angle_template(local_time: np.ndarray, duration: float, amplitude: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Заданный гладкий проход угла от -A до +A за одну одноопорную фазу."""
    safe_duration = max(float(duration), 1e-8)
    phase = np.clip(np.asarray(local_time, dtype=float) / safe_duration, 0.0, 1.0)
    theta = -amplitude * np.cos(np.pi * phase)
    theta_dot = amplitude * np.pi / safe_duration * np.sin(np.pi * phase)
    theta_ddot = amplitude * np.pi**2 / safe_duration**2 * np.cos(np.pi * phase)
    return theta, theta_dot, theta_ddot


def find_fsr_transition(
    t0: float,
    t1: float,
    expected_switch: float,
    fsr_time: np.ndarray,
    fsr_norm: np.ndarray,
    starting_side: str = "left",
) -> float | None:
    """Ищет пересечение нормированных сигналов как слабую подсказку смены опоры."""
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


def simulate_one_support_phase(
    t_start: float,
    duration: float,
    support_side: str,
    support_foot_x: float,
    cycle_number: int,
    source_row: int,
    fsr_time: np.ndarray,
    fsr_norm: np.ndarray,
    params: PendulumParameters,
) -> tuple[pd.DataFrame, dict[str, float]]:
    count = max(15, SAMPLES_PER_SUPPORT_PHASE)
    local_time = np.linspace(0.0, duration, count)
    theta, theta_dot, theta_ddot = angle_template(local_time, duration, params.angle_amplitude_rad)

    com_x = support_foot_x + params.com_height_m * np.sin(theta)
    com_y = params.com_height_m * np.cos(theta)
    inertia = params.inertia_about_support_kg_m2
    mass = params.body_mass_kg
    length = params.com_height_m
    g = params.gravity_m_s2

    # Обратная динамика для ЗАДАННОГО theta(t), не измеренный суставной момент.
    support_moment = (
        inertia * theta_ddot
        - mass * g * length * np.sin(theta)
        + params.support_damping_nms_rad * theta_dot
    )
    kinetic = 0.5 * inertia * theta_dot**2
    potential = mass * g * length * np.cos(theta)
    mechanical = kinetic + potential

    absolute_time = t_start + local_time
    fsr_left = np.interp(absolute_time, fsr_time, fsr_norm[:, 0])
    fsr_right = np.interp(absolute_time, fsr_time, fsr_norm[:, 1])
    support_index = 0 if support_side == "left" else 1
    support_fsr = fsr_left if support_index == 0 else fsr_right
    other_fsr = fsr_right if support_index == 0 else fsr_left

    frame = pd.DataFrame({
        "time_s": absolute_time,
        "cycle_number": cycle_number,
        "source_row": source_row,
        "phase": f"{support_side}_single_support",
        "support_leg": support_side,
        "pendulum_angle_rad": theta,
        "pendulum_angle_deg": np.degrees(theta),
        "angular_velocity_rad_s": theta_dot,
        "angular_acceleration_rad_s2": theta_ddot,
        "com_x_m": com_x,
        "com_y_m": com_y,
        "support_foot_x_m": support_foot_x,
        "support_moment_model_Nm": support_moment,
        "kinetic_energy_J": kinetic,
        "potential_energy_J": potential,
        "mechanical_energy_J": mechanical,
        "fsr_left_norm": fsr_left,
        "fsr_right_norm": fsr_right,
        "fsr_support_norm": support_fsr,
        "fsr_other_norm": other_fsr,
    })
    summary = {
        "peak_abs_support_moment_Nm": float(np.max(np.abs(support_moment))),
        "mean_abs_support_moment_Nm": float(np.mean(np.abs(support_moment))),
        "peak_angular_velocity_rad_s": float(np.max(np.abs(theta_dot))),
        "peak_angular_acceleration_rad_s2": float(np.max(np.abs(theta_ddot))),
        "peak_kinetic_energy_J": float(np.max(kinetic)),
        "potential_energy_range_J": float(np.max(potential) - np.min(potential)),
        "mechanical_energy_range_J": float(np.max(mechanical) - np.min(mechanical)),
        "abs_mechanical_energy_change_J": float(abs(mechanical[-1] - mechanical[0])),
    }
    return frame, summary


def simulate_subject_pendulum(
    subject_id: str,
    cycle_log: pd.DataFrame,
    raw_ts: pd.DataFrame,
    fsr_signals: np.ndarray,
    fs: float,
    params: PendulumParameters,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Запускает маятник по тем же QC-циклам, что использовались в gait baseline."""
    fsr_norm = normalize_fsr(fsr_signals)
    fsr_time = np.arange(len(fsr_signals), dtype=float) / float(fs)
    by_source = raw_ts.set_index("source_row", drop=False)
    retained = cycle_log.loc[cycle_log["qc_keep"].astype(bool)].sort_values("source_row")
    if retained.empty:
        raise ValueError(f"{subject_id}: нет QC-циклов для маятника")

    timeseries_parts: list[pd.DataFrame] = []
    phase_rows: list[dict[str, Any]] = []
    cycle_rows: list[dict[str, Any]] = []
    current_left_foot_x = 0.0
    step_length = 2.0 * params.com_height_m * np.sin(params.angle_amplitude_rad)
    skipped_bad_time = 0

    for cycle_number, (_, row) in enumerate(retained.iterrows(), start=1):
        source_row = int(row["source_row"])
        if source_row < 1 or (source_row - 1) not in by_source.index or source_row not in by_source.index:
            skipped_bad_time += 1
            continue
        previous = by_source.loc[source_row - 1]
        current = by_source.loc[source_row]
        t0 = float(previous["elapsed_time_s"])
        t1 = float(current["elapsed_time_s"])
        duration = t1 - t0
        expected_stride = float(row["left_stride_s"])
        if not np.isfinite(duration) or duration <= 0 or abs(duration - expected_stride) > RAW_EVENT_TOLERANCE_S:
            skipped_bad_time += 1
            continue

        ds = float(row["double_support_s"]) if np.isfinite(row["double_support_s"]) and not bool(row["double_support_invalid"]) else 0.0
        ds = float(np.clip(ds, 0.0, 0.5 * duration))
        left_stance = float(row["left_stance_s"]) if np.isfinite(row["left_stance_s"]) else np.nan
        right_stance = float(row["right_stance_s"]) if np.isfinite(row["right_stance_s"]) else np.nan
        if not np.isfinite(left_stance) or left_stance <= 0:
            left_stance = float(duration - row["left_swing_s"]) if np.isfinite(row["left_swing_s"]) else duration * 0.6
        if not np.isfinite(right_stance) or right_stance <= 0:
            right_stance = float(duration - row["right_swing_s"]) if np.isfinite(row["right_swing_s"]) else duration * 0.6

        # Приближённое вычитание половины суммарной double-support из каждой
        # длительности stance. Эти две одноопорные длительности затем
        # нормируются к длине левого stride-интервала.
        left_single = max(left_stance - 0.5 * ds, 0.20 * duration)
        right_single = max(right_stance - 0.5 * ds, 0.20 * duration)
        total_single = left_single + right_single
        expected_left_support = duration * left_single / total_single
        expected_switch = t0 + expected_left_support

        fsr_switch = find_fsr_transition(t0, t1, expected_switch, fsr_time, fsr_norm, "left")
        switch_time = expected_switch
        switch_source = "ts_only"
        if fsr_switch is not None:
            switch_time = (1.0 - params.fsr_transition_weight) * expected_switch + params.fsr_transition_weight * fsr_switch
            switch_source = "ts+fsr_blend"
        switch_time = float(np.clip(switch_time, t0 + 0.20 * duration, t1 - 0.20 * duration))
        left_phase_duration = switch_time - t0
        right_phase_duration = t1 - switch_time

        left_frame, left_summary = simulate_one_support_phase(
            t0, left_phase_duration, "left", current_left_foot_x,
            cycle_number, source_row, fsr_time, fsr_norm, params,
        )
        right_foot_x = current_left_foot_x + step_length
        right_frame, right_summary = simulate_one_support_phase(
            switch_time, right_phase_duration, "right", right_foot_x,
            cycle_number, source_row, fsr_time, fsr_norm, params,
        )
        timeseries_parts.extend([left_frame, right_frame])
        phase_rows.extend([
            {"subject_id": subject_id, "class": row["class"], "cycle_number": cycle_number,
             "source_row": source_row, "support_leg": "left", "phase_duration_s": left_phase_duration,
             **left_summary},
            {"subject_id": subject_id, "class": row["class"], "cycle_number": cycle_number,
             "source_row": source_row, "support_leg": "right", "phase_duration_s": right_phase_duration,
             **right_summary},
        ])
        cycle_rows.append({
            "subject_id": subject_id,
            "class": row["class"],
            "cycle_number": cycle_number,
            "source_row": source_row,
            "start_time_s": t0,
            "end_time_s": t1,
            "stride_duration_s": duration,
            "left_phase_duration_s": left_phase_duration,
            "right_phase_duration_s": right_phase_duration,
            "expected_switch_time_s": expected_switch,
            "fsr_switch_time_s": fsr_switch,
            "model_switch_time_s": switch_time,
            "switch_source": switch_source,
            "fsr_switch_adjustment_s": switch_time - expected_switch,
            "double_support_s_from_ts": ds,
            "idealized_step_length_m": step_length,
            "left_peak_abs_support_moment_Nm": left_summary["peak_abs_support_moment_Nm"],
            "right_peak_abs_support_moment_Nm": right_summary["peak_abs_support_moment_Nm"],
            "left_peak_angular_velocity_rad_s": left_summary["peak_angular_velocity_rad_s"],
            "right_peak_angular_velocity_rad_s": right_summary["peak_angular_velocity_rad_s"],
            "left_peak_angular_acceleration_rad_s2": left_summary["peak_angular_acceleration_rad_s2"],
            "right_peak_angular_acceleration_rad_s2": right_summary["peak_angular_acceleration_rad_s2"],
            "peak_support_moment_Nm": max(left_summary["peak_abs_support_moment_Nm"], right_summary["peak_abs_support_moment_Nm"]),
            "peak_angular_velocity_rad_s": max(left_summary["peak_angular_velocity_rad_s"], right_summary["peak_angular_velocity_rad_s"]),
            "peak_angular_acceleration_rad_s2": max(left_summary["peak_angular_acceleration_rad_s2"], right_summary["peak_angular_acceleration_rad_s2"]),
            "peak_kinetic_energy_J": max(left_summary["peak_kinetic_energy_J"], right_summary["peak_kinetic_energy_J"]),
            "potential_energy_range_J": 0.5 * (left_summary["potential_energy_range_J"] + right_summary["potential_energy_range_J"]),
            "mechanical_energy_range_J": 0.5 * (left_summary["mechanical_energy_range_J"] + right_summary["mechanical_energy_range_J"]),
            "abs_mechanical_energy_change_J": left_summary["abs_mechanical_energy_change_J"] + right_summary["abs_mechanical_energy_change_J"],
        })
        # Следующий левый stride начинается после двух идеализированных шагов.
        current_left_foot_x += 2.0 * step_length

    if not cycle_rows:
        raise ValueError(f"{subject_id}: после проверки временной привязки не осталось циклов")
    ts_df = pd.concat(timeseries_parts, ignore_index=True)
    # Keep participant identity on every time-series row. The individual phase
    # frames are created inside simulate_one_support_phase(), where this context
    # is not available. Without these columns the plot/animation selectors cannot
    # select a participant from the concatenated multi-subject table.
    ts_df.insert(0, "subject_id", subject_id)
    ts_df.insert(1, "class", str(cycle_log["class"].iloc[0]))
    phase_df = pd.DataFrame(phase_rows)
    cycle_df = pd.DataFrame(cycle_rows)
    if len(cycle_df) < MIN_RETAINED_CYCLES:
        raise ValueError(f"{subject_id}: для механических признаков осталось только {len(cycle_df)} циклов")

    left_moment = phase_df.loc[phase_df["support_leg"] == "left", "peak_abs_support_moment_Nm"]
    right_moment = phase_df.loc[phase_df["support_leg"] == "right", "peak_abs_support_moment_Nm"]
    left_velocity = phase_df.loc[phase_df["support_leg"] == "left", "peak_angular_velocity_rad_s"]
    right_velocity = phase_df.loc[phase_df["support_leg"] == "right", "peak_angular_velocity_rad_s"]
    left_duration = phase_df.loc[phase_df["support_leg"] == "left", "phase_duration_s"]
    right_duration = phase_df.loc[phase_df["support_leg"] == "right", "phase_duration_s"]

    feature_row: dict[str, Any] = {
        "subject_id": subject_id,
        "class": str(cycle_df["class"].iloc[0]),
        "n_pendulum_cycles": int(len(cycle_df)),
        "mean_peak_support_moment_Nm": float(cycle_df["peak_support_moment_Nm"].mean()),
        "cv_peak_support_moment": cv_or_nan(cycle_df["peak_support_moment_Nm"]),
        "mean_peak_angular_velocity_rad_s": float(cycle_df["peak_angular_velocity_rad_s"].mean()),
        "cv_peak_angular_velocity": cv_or_nan(cycle_df["peak_angular_velocity_rad_s"]),
        "mean_peak_angular_acceleration_rad_s2": float(cycle_df["peak_angular_acceleration_rad_s2"].mean()),
        "cv_peak_angular_acceleration": cv_or_nan(cycle_df["peak_angular_acceleration_rad_s2"]),
        "mean_peak_kinetic_energy_J": float(cycle_df["peak_kinetic_energy_J"].mean()),
        "cv_peak_kinetic_energy": cv_or_nan(cycle_df["peak_kinetic_energy_J"]),
        "mean_potential_energy_range_J": float(cycle_df["potential_energy_range_J"].mean()),
        "mean_mechanical_energy_range_J": float(cycle_df["mechanical_energy_range_J"].mean()),
        "mean_abs_mechanical_energy_change_J": float(cycle_df["abs_mechanical_energy_change_J"].mean()),
        "support_moment_asymmetry": paired_asymmetry(left_moment, right_moment),
        "angular_velocity_asymmetry": paired_asymmetry(left_velocity, right_velocity),
        "support_phase_duration_asymmetry": paired_asymmetry(left_duration, right_duration),
    }
    assumptions = {
        "subject_id": subject_id,
        "body_mass_kg": params.body_mass_kg,
        "body_height_m": params.body_height_m,
        "com_height_m": params.com_height_m,
        "inertia_about_support_kg_m2": params.inertia_about_support_kg_m2,
        "angle_amplitude_deg": PENDULUM_ANGLE_AMPLITUDE_DEG,
        "support_damping_nms_rad": params.support_damping_nms_rad,
        "fsr_transition_weight": params.fsr_transition_weight,
        "cycles_used_by_pendulum": int(len(cycle_df)),
        "cycles_skipped_for_time_alignment": int(skipped_bad_time),
        "model": "single-link inverted pendulum with alternating fixed support pivots",
        "assumptions_and_limits": [
            "COM angle is prescribed as a smooth -A to +A template; it is not measured by GaitNDD.",
            "COM height is approximated as 0.53 times participant height.",
            "Body mass and height are taken from participant metadata; inertia is approximated as m*l^2.",
            "FSR channels are independently normalized to [0,1] and are not calibrated ground-reaction forces.",
            "FSR dominance crossover only weakly adjusts the switch time estimated from .ts stance/double-support data.",
            "Double support is not modeled as a two-contact dynamic phase; half its total duration is subtracted from each stance estimate.",
            "The two single-support durations are rescaled to sum to the left-stride interval.",
            "Support pivot progression uses an idealized step length 2*l*sin(A).",
            "Support moment is model inverse dynamics for the prescribed angle, not a measured ankle or hip joint moment.",
            "Mechanical energy is computed from the prescribed model trajectory and is not measured metabolic energy.",
        ],
    }
    return ts_df, phase_df, {**feature_row, "_cycle_df": cycle_df, "_assumptions": assumptions}


def aggregate_pendulum_outputs(
    subject_results: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_rows: list[dict[str, Any]] = []
    ts_parts: list[pd.DataFrame] = []
    phase_parts: list[pd.DataFrame] = []
    cycle_parts: list[pd.DataFrame] = []
    assumptions: list[dict[str, Any]] = []
    for sid, item in subject_results.items():
        feature_rows.append({k: v for k, v in item["features"].items() if not k.startswith("_")})
        ts_parts.append(item["timeseries"])
        phase_parts.append(item["phases"])
        cycle_parts.append(item["features"]["_cycle_df"])
        assumptions.append(item["features"]["_assumptions"])
    return (
        pd.DataFrame(feature_rows),
        pd.concat(ts_parts, ignore_index=True) if ts_parts else pd.DataFrame(),
        pd.concat(phase_parts, ignore_index=True) if phase_parts else pd.DataFrame(),
        pd.concat(cycle_parts, ignore_index=True) if cycle_parts else pd.DataFrame(),
    )


# =============================================================================
# ЭКСПОРТ ЦИКЛОВ ДЛЯ БУДУЩЕЙ 1D-CNN
# =============================================================================


def export_raw_cycle_windows(
    raw_records: dict[str, pd.DataFrame],
    cycle_logs: dict[str, pd.DataFrame],
    fsr_records: dict[str, tuple[np.ndarray, float]],
    subject_labels: dict[str, str],
    out_dir: Path,
) -> pd.DataFrame:
    windows: list[np.ndarray] = []
    index_rows: list[dict[str, Any]] = []
    for sid, raw in raw_records.items():
        if sid not in fsr_records or sid not in cycle_logs:
            continue
        signals, fs = fsr_records[sid]
        normalized = np.column_stack([
            robust_standardize_signal(signals[:, 0]),
            robust_standardize_signal(signals[:, 1]),
        ])
        raw_by_source = raw.set_index("source_row", drop=False)
        retained = cycle_logs[sid].loc[cycle_logs[sid]["qc_keep"].astype(bool)].sort_values("source_row")
        for _, row in retained.iterrows():
            src = int(row["source_row"])
            if src < 1 or src - 1 not in raw_by_source.index:
                continue
            previous = raw_by_source.loc[src - 1]
            current = raw_by_source.loc[src]
            t0 = float(previous["elapsed_time_s"])
            t1 = float(current["elapsed_time_s"])
            duration = t1 - t0
            expected = float(row["left_stride_s"])
            if not np.isfinite(duration) or duration <= 0 or abs(duration - expected) > RAW_EVENT_TOLERANCE_S:
                continue
            i0 = int(round(t0 * fs))
            i1 = int(round(t1 * fs))
            if i0 < 0 or i1 > len(normalized) or i1 - i0 < 5:
                continue
            left = resample_1d_segment(normalized[i0:i1, 0], RAW_WINDOW_POINTS)
            right = resample_1d_segment(normalized[i0:i1, 1], RAW_WINDOW_POINTS)
            windows.append(np.stack([left, right], axis=0))
            index_rows.append({
                "subject_id": sid,
                "class": subject_labels[sid],
                "source_row": src,
                "start_time_s": t0,
                "end_time_s": t1,
                "duration_s": duration,
                "sampling_frequency_hz": fs,
            })
    index_df = pd.DataFrame(index_rows)
    if windows:
        X = np.stack(windows).astype(np.float32)
        np.savez_compressed(
            out_dir / "cycle_windows_for_cnn.npz",
            X=X,
            y=index_df["class"].astype(str).to_numpy(dtype=str),
            subject_id=index_df["subject_id"].astype(str).to_numpy(dtype=str),
            source_row=index_df["source_row"].to_numpy(dtype=np.int32),
            start_time_s=index_df["start_time_s"].to_numpy(dtype=np.float32),
            end_time_s=index_df["end_time_s"].to_numpy(dtype=np.float32),
            feature_names=np.array(["left_fsr_robust_z", "right_fsr_robust_z"], dtype="U32"),
            sampling_frequency_hz=index_df["sampling_frequency_hz"].to_numpy(dtype=np.float32),
        )
        index_df.to_csv(out_dir / "cycle_windows_index.csv", index=False, encoding="utf-8-sig")
    return index_df


# =============================================================================
# OPTIONAL TSFRESH
# =============================================================================


def extract_tsfresh_features(cycle_logs: dict[str, pd.DataFrame], ordered_ids: list[str], out_dir: Path) -> pd.DataFrame:
    try:
        from tsfresh import extract_features
        from tsfresh.feature_extraction import MinimalFCParameters
    except Exception as exc:
        raise ImportError("tsfresh не установлен: python -m pip install tsfresh") from exc

    frames: list[pd.DataFrame] = []
    for sid in ordered_ids:
        if sid not in cycle_logs:
            continue
        retained = cycle_logs[sid].loc[cycle_logs[sid]["qc_keep"].astype(bool)].sort_values("source_row")
        for kind, column in TSFRESH_SERIES_COLUMNS.items():
            values = pd.to_numeric(retained[column], errors="coerce")
            valid = np.isfinite(values.to_numpy(dtype=float)) & (values.to_numpy(dtype=float) > 0)
            if kind in {"left_stride_s", "right_stride_s"}:
                valid &= values.between(STRIDE_MIN_S, STRIDE_MAX_S).to_numpy()
            else:
                valid &= values.le(STRIDE_MAX_S).to_numpy()
            if kind == "double_support_s" and "double_support_invalid" in retained:
                valid &= ~retained["double_support_invalid"].astype(bool).to_numpy()
            part = retained.loc[valid, ["source_row"]].copy()
            part["value"] = values.loc[valid].to_numpy(dtype=float)
            if part.empty:
                continue
            part["id"] = sid
            part["kind"] = kind
            part.rename(columns={"source_row": "time"}, inplace=True)
            frames.append(part[["id", "time", "kind", "value"]])
    if not frames:
        raise ValueError("Не удалось сформировать последовательности для tsfresh")
    long_df = pd.concat(frames, ignore_index=True)
    settings = MinimalFCParameters()
    for name in ("length", "sum_values", "abs_energy"):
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
    )
    extracted.index = extracted.index.map(str)
    extracted = extracted.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    extracted = extracted.loc[:, ~extracted.isna().all(axis=0)]
    missing = sorted(set(ordered_ids) - set(extracted.index))
    if missing:
        raise ValueError(f"tsfresh не сформировал признаки для: {missing}")
    extracted = extracted.loc[ordered_ids].copy()
    extracted.index.name = "subject_id"
    extracted.reset_index().to_csv(out_dir / "tsfresh_features_by_subject.csv", index=False, encoding="utf-8-sig")
    return extracted


# =============================================================================
# ВЛОЖЕННАЯ КРОСС-ВАЛИДАЦИЯ И СРАВНЕНИЕ
# =============================================================================


def make_nested_search(
    inner_cv: StratifiedGroupKFold,
    n_features: int,
    select_features: bool,
    tabpfn_classifier_class: Any | None = None,
) -> GridSearchCV:
    """Build inner-CV search; TabPFN is appended only when it is available and requested."""
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if select_features:
        steps.append(("selector", SelectKBest(score_func=partial(mutual_info_classif, random_state=RANDOM_STATE))))
    steps.append(("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE)))
    pipe = Pipeline(steps)

    selector_k = sorted({min(k, n_features) for k in (5, 10, 15) if min(k, n_features) >= 2})
    selector_grid_prefix = {"selector__k": selector_k} if select_features else {}
    grids: list[dict[str, Any]] = []
    grids.append({
        "model": [LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE)],
        "model__C": [0.1, 1.0, 10.0],
        **selector_grid_prefix,
    })
    grids.append({
        "model": [RandomForestClassifier(n_estimators=160, class_weight="balanced_subsample", max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1)],
        "model__max_depth": [None, 5],
        "model__min_samples_leaf": [2, 4],
        **selector_grid_prefix,
    })
    grids.append({
        "model": [ExtraTreesClassifier(n_estimators=160, class_weight="balanced", max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1)],
        "model__max_depth": [None, 5],
        "model__min_samples_leaf": [2, 4],
        **selector_grid_prefix,
    })
    grids.append({
        "model": [SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)],
        "model__C": [0.1, 1.0],
        "model__gamma": ["scale"],
        **selector_grid_prefix,
    })

    if tabpfn_classifier_class is not None:
        # TabPFN performs its own feature preprocessing. Keep median imputation,
        # but bypass StandardScaler for this candidate (as in the original v2).
        tabpfn_grid = {
            "model": [tabpfn_classifier_class(random_state=RANDOM_STATE)],
            "scaler": ["passthrough"],
            **selector_grid_prefix,
        }
        grids.append(tabpfn_grid)

    return GridSearchCV(
        pipe, grids, scoring="f1_macro", cv=inner_cv, n_jobs=1,
        refit=True, return_train_score=False, error_score=np.nan,
    )


def load_tabpfn_classifier() -> tuple[Any | None, str]:
    """Import TabPFN lazily so the core experiment works without the optional package."""
    if not RUN_TABPFN:
        return None, "disabled (RUN_TABPFN=False)"
    try:
        import tabpfn
        from tabpfn import TabPFNClassifier
        try:
            version = getattr(tabpfn, "__version__", None)
            if not version:
                from importlib.metadata import version as package_version
                version = package_version("tabpfn")
        except Exception:
            version = "unknown"
        return TabPFNClassifier, f"available (version {version})"
    except Exception as exc:
        return None, f"unavailable: {type(exc).__name__}: {exc}"


def aligned_probabilities(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    raw = estimator.predict_proba(X)
    classes = list(estimator.classes_)
    probs = np.zeros((len(X), len(CLASS_ORDER)), dtype=float)
    for index, cls in enumerate(CLASS_ORDER):
        if cls in classes:
            probs[:, index] = raw[:, classes.index(cls)]
    return probs


def evaluate_feature_set(
    data: pd.DataFrame,
    feature_set_name: str,
    feature_columns: list[str],
    out_dir: Path,
    use_selector: bool = False,
    tabpfn_classifier_class: Any | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    X = data[feature_columns].copy().apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, ~X.isna().all(axis=0)]
    if X.shape[1] < 2:
        raise ValueError(f"{feature_set_name}: осталось меньше двух информативных столбцов")
    y = data["class"].astype(str).to_numpy()
    groups = data["subject_id"].astype(str).to_numpy()
    min_class = int(pd.Series(y).value_counts().min())
    n_outer = min(N_OUTER_FOLDS, min_class)
    if n_outer < 3:
        raise ValueError(f"{feature_set_name}: слишком мало пациентов в одном из классов")
    outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=RANDOM_STATE)

    predictions = np.empty(len(data), dtype=object)
    predictions[:] = None
    probabilities = np.full((len(data), len(CLASS_ORDER)), np.nan, dtype=float)
    fold_ids = np.full(len(data), -1, dtype=int)
    fold_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    selected_models: list[str] = []

    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y, groups), start=1):
        x_train, x_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        group_train = groups[train_idx]
        min_train_class = int(pd.Series(y_train).value_counts().min())
        inner_n = min(N_INNER_FOLDS, min_train_class)
        if inner_n < 2:
            raise ValueError(f"{feature_set_name}: недостаточно пациентов для внутренней CV")
        inner = StratifiedGroupKFold(n_splits=inner_n, shuffle=True, random_state=RANDOM_STATE + fold)
        include_tabpfn = (
            tabpfn_classifier_class
            if feature_set_name in TABPFN_FEATURE_SETS
            else None
        )
        search = make_nested_search(
            inner, X.shape[1], use_selector,
            tabpfn_classifier_class=include_tabpfn,
        )
        search.fit(x_train, y_train, groups=group_train)
        pred = search.predict(x_test)
        prob = aligned_probabilities(search, x_test)
        predictions[test_idx] = pred
        probabilities[test_idx] = prob
        fold_ids[test_idx] = fold
        selected = type(search.best_estimator_.named_steps["model"]).__name__
        selected_models.append(selected)
        fold_rows.append({
            "feature_set": feature_set_name,
            "fold": fold,
            "selected_model_family": selected,
            "inner_best_macro_f1": float(search.best_score_),
            "outer_macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "outer_balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "train_subjects": len(train_idx),
            "test_subjects": len(test_idx),
            "train_test_group_overlap": len(set(group_train) & set(groups[test_idx])),
            "best_params": json.dumps(search.best_params_, ensure_ascii=False, default=str),
        })
        if RUN_PERMUTATION_IMPORTANCE:
            try:
                perm = permutation_importance(
                    search.best_estimator_, x_test, y_test,
                    scoring="f1_macro", n_repeats=15,
                    random_state=RANDOM_STATE + fold, n_jobs=1,
                )
                for name, mean_imp, sd_imp in zip(X.columns, perm.importances_mean, perm.importances_std):
                    importance_rows.append({
                        "feature_set": feature_set_name,
                        "fold": fold,
                        "selected_model_family": selected,
                        "feature": str(name),
                        "importance_mean": float(mean_imp),
                        "importance_sd": float(sd_imp),
                        "test_fold_n": len(test_idx),
                    })
            except Exception as exc:
                importance_rows.append({
                    "feature_set": feature_set_name, "fold": fold,
                    "selected_model_family": selected, "feature": "__ERROR__",
                    "importance_mean": np.nan, "importance_sd": np.nan,
                    "test_fold_n": len(test_idx), "error": repr(exc),
                })

    if any(value is None for value in predictions) or np.isnan(probabilities).any():
        raise RuntimeError(f"{feature_set_name}: не все пациенты получили OOF-предсказание")
    pred_array = np.asarray(predictions, dtype=str)
    auc = np.nan
    try:
        auc = float(roc_auc_score(y, probabilities, labels=CLASS_ORDER, multi_class="ovr", average="macro"))
    except Exception:
        pass

    metrics = {
        "feature_set": feature_set_name,
        "model": "nested_model_family_selector",
        "n_subjects": len(data),
        "n_features": X.shape[1],
        "accuracy": float(accuracy_score(y, pred_array)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred_array)),
        "macro_f1": float(f1_score(y, pred_array, average="macro", zero_division=0)),
        "macro_roc_auc_ovr": auc,
        "fold_macro_f1_mean": float(np.mean([r["outer_macro_f1"] for r in fold_rows])),
        "fold_macro_f1_sd": float(np.std([r["outer_macro_f1"] for r in fold_rows], ddof=1)) if len(fold_rows) > 1 else np.nan,
        "selected_model_families": ";".join(selected_models),
    }
    pred_frame = pd.DataFrame({
        "subject_id": data["subject_id"].to_numpy(),
        "true_class": y,
        "predicted_class": pred_array,
        "correct": pred_array == y,
        "outer_fold": fold_ids,
        "confidence_max_probability": np.max(probabilities, axis=1),
    })
    for j, cls in enumerate(CLASS_ORDER):
        pred_frame[f"prob_{cls}"] = probabilities[:, j]

    pred_frame.to_csv(out_dir / f"predictions_{feature_set_name}.csv", index=False, encoding="utf-8-sig")
    cm = confusion_matrix(y, pred_array, labels=CLASS_ORDER)
    pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(
        out_dir / f"confusion_{feature_set_name}.csv", encoding="utf-8-sig"
    )
    report = classification_report(y, pred_array, labels=CLASS_ORDER, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out_dir / f"report_{feature_set_name}.csv", encoding="utf-8-sig")

    # Итоговая модель для исследовательского использования: переобучение на всех
    # участниках. Её train score НЕ является оценкой обобщающей способности.
    full_inner_n = min(N_INNER_FOLDS, min_class)
    full_inner = StratifiedGroupKFold(n_splits=full_inner_n, shuffle=True, random_state=RANDOM_STATE + 999)
    final_search = make_nested_search(full_inner, X.shape[1], use_selector)
    final_search.fit(X, y, groups=groups)
    joblib.dump(final_search.best_estimator_, out_dir / f"final_{feature_set_name}_model.joblib")
    (out_dir / f"final_{feature_set_name}_model_info.json").write_text(
        json.dumps({
            "feature_set": feature_set_name,
            "features": list(X.columns),
            "selected_model_family": type(final_search.best_estimator_.named_steps["model"]).__name__,
            "best_params": final_search.best_params_,
            "inner_cv_best_macro_f1": float(final_search.best_score_),
            "warning": "Модель переобучена на всех участниках; её train score не является независимой оценкой качества.",
        }, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return metrics, pred_frame, fold_rows + importance_rows


def save_model_comparison(metrics: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    plot_data = metrics.sort_values("macro_f1", ascending=True)
    ax.barh(plot_data["feature_set"], plot_data["macro_f1"])
    ax.set_xlabel("Macro F1 (OOF)")
    ax.set_title("Сравнение наборов признаков: nested group CV")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison_macro_f1.png", dpi=170)
    plt.close(fig)


def save_importance_summary(rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "permutation_importance_by_fold.csv", index=False, encoding="utf-8-sig")
    if "feature" not in df or "importance_mean" not in df:
        return
    valid = df[df["feature"].ne("__ERROR__")]
    if valid.empty:
        return
    summary = (
        valid.groupby(["feature_set", "feature"], as_index=False)
        .agg(importance_mean=("importance_mean", "mean"), importance_sd_across_folds=("importance_mean", "std"))
        .sort_values(["feature_set", "importance_mean"], ascending=[True, False])
    )
    summary.to_csv(out_dir / "permutation_importance_summary.csv", index=False, encoding="utf-8-sig")


def save_example_animation(timeseries: pd.DataFrame, subject_id: str, out_dir: Path) -> None:
    if not SAVE_EXAMPLE_PENDULUM_GIF:
        return
    if timeseries.empty or "subject_id" not in timeseries.columns:
        print("GIF не создан: временные ряды маятника пусты или не содержат subject_id")
        return
    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
    except Exception as exc:
        print(f"GIF пропущен: {exc}")
        return
    selected = timeseries.loc[timeseries["subject_id"].eq(subject_id)].copy()
    if selected.empty:
        print(f"GIF не создан: участник {subject_id} отсутствует в расчёте")
        return
    cycle_ids = sorted(selected["cycle_number"].unique())
    chosen = ANIMATION_CYCLE_NUMBER if ANIMATION_CYCLE_NUMBER in cycle_ids else cycle_ids[0]
    selected = selected.loc[selected["cycle_number"].eq(chosen)].reset_index(drop=True)
    if len(selected) > 100:
        indices = np.linspace(0, len(selected) - 1, 100).round().astype(int)
        selected = selected.iloc[indices].reset_index(drop=True)
    t = selected["time_s"].to_numpy()
    pivot = selected["support_foot_x_m"].to_numpy()
    cx = selected["com_x_m"].to_numpy()
    cy = selected["com_y_m"].to_numpy()
    support = selected["support_leg"].astype(str).to_numpy()
    left_fsr = selected["fsr_left_norm"].to_numpy()
    right_fsr = selected["fsr_right_norm"].to_numpy()
    height = float(cy.max())
    x_min, x_max = float(cx.min() - 0.6), float(cx.max() + 0.6)

    fig, (ax, ax_fsr) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.1, max(1.0, height * 1.35))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.set_title("Однозвенный обратный маятник")
    line, = ax.plot([], [], linewidth=5)
    point, = ax.plot([], [], marker="o", markersize=10)
    pivot_point, = ax.plot([], [], marker="s", markersize=8)
    torso, = ax.plot([], [], linewidth=3)
    label = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top")
    ax_fsr.plot(t, left_fsr, label="FSR слева")
    ax_fsr.plot(t, right_fsr, label="FSR справа")
    cursor = ax_fsr.axvline(t[0], linestyle="--", color="black")
    ax_fsr.set_ylim(-0.05, 1.05)
    ax_fsr.set_xlabel("Время, с")
    ax_fsr.set_ylabel("Нормированный сигнал")
    ax_fsr.set_title("FSR и смена опорной ноги")
    ax_fsr.grid(alpha=0.2)
    ax_fsr.legend()

    def init():
        line.set_data([], [])
        point.set_data([], [])
        pivot_point.set_data([], [])
        torso.set_data([], [])
        label.set_text("")
        cursor.set_xdata([t[0], t[0]])
        return line, point, pivot_point, torso, label, cursor

    def update(i: int):
        px, x, y = float(pivot[i]), float(cx[i]), float(cy[i])
        line.set_data([px, x], [0.0, y])
        point.set_data([x], [y])
        pivot_point.set_data([px], [0.0])
        torso.set_data([x, x], [y, y + 0.25 * height])
        cursor.set_xdata([t[i], t[i]])
        label.set_text(f"t={t[i]:.2f} с\nОпора: {support[i]}\nУгол={selected.iloc[i]['pendulum_angle_deg']:.1f}°")
        return line, point, pivot_point, torso, label, cursor

    animation = FuncAnimation(fig, update, frames=len(selected), init_func=init, interval=50, blit=True)
    try:
        animation.save(out_dir / f"pendulum_animation_{subject_id}.gif", writer=PillowWriter(fps=20), dpi=95)
        print(f"GIF сохранён: pendulum_animation_{subject_id}.gif")
    except Exception as exc:
        print(f"GIF не удалось сохранить (проверь Pillow): {exc}")
    finally:
        plt.close(fig)


def save_example_pendulum_plots(timeseries: pd.DataFrame, subject_id: str, out_dir: Path) -> None:
    if not SAVE_EXAMPLE_PENDULUM_PLOTS:
        return
    if timeseries.empty or "subject_id" not in timeseries.columns:
        print("Графики маятника не созданы: временные ряды пусты или не содержат subject_id")
        return
    selected = timeseries.loc[timeseries["subject_id"].eq(subject_id)].copy()
    if selected.empty:
        print(f"Графики маятника не созданы: {subject_id} отсутствует")
        return
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(selected["time_s"], selected["pendulum_angle_deg"])
    axes[0].set_ylabel("Угол, град")
    axes[1].plot(selected["time_s"], selected["com_x_m"], label="COM x")
    axes[1].plot(selected["time_s"], selected["com_y_m"], label="COM y")
    axes[1].set_ylabel("Координата, м")
    axes[1].legend()
    axes[2].plot(selected["time_s"], selected["fsr_left_norm"], label="FSR слева")
    axes[2].plot(selected["time_s"], selected["fsr_right_norm"], label="FSR справа")
    axes[2].set_ylabel("FSR, отн. ед.")
    axes[2].set_xlabel("Время, с")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(f"GaitNDD — модель обратного маятника, {subject_id}")
    fig.tight_layout()
    fig.savefig(out_dir / f"pendulum_timeseries_{subject_id}.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(selected["time_s"], selected["support_moment_model_Nm"])
    axes[0].set_ylabel("Модельный момент, Н·м")
    axes[1].plot(selected["time_s"], selected["kinetic_energy_J"], label="Кинетическая")
    axes[1].plot(selected["time_s"], selected["potential_energy_J"], label="Потенциальная")
    axes[1].plot(selected["time_s"], selected["mechanical_energy_J"], label="Полная механическая")
    axes[1].set_ylabel("Энергия, Дж")
    axes[1].set_xlabel("Время, с")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / f"pendulum_energy_moment_{subject_id}.png", dpi=170)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================


def main() -> int:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Не найдена локальная папка GaitNDD: {DATASET_ROOT}\n"
            "Измени DATASET_ROOT в начале файла на путь к уже распакованному датасету."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tabpfn_classifier_class, tabpfn_status = load_tabpfn_classifier()
    (OUTPUT_DIR / "tabpfn_status.txt").write_text(
        "TabPFN status: " + tabpfn_status + "\n"
        "TabPFN is considered only for the main gait/pendulum and anthropometry-control feature sets.\n"
        "Import availability does not guarantee that model weights/license access are ready; "
        "the first fit may need to download the pretrained weights.\n"
        "For headless authentication, set TABPFN_TOKEN in the OS environment; never put it in source code.\n",
        encoding="utf-8",
    )
    if tabpfn_classifier_class is not None:
        print(f"TabPFN: {tabpfn_status}; добавлен как кандидат во внутренний отбор моделей.")
    else:
        print(f"TabPFN пропущен: {tabpfn_status}")

    section("1. ПОИСК ЛОКАЛЬНЫХ ДАННЫХ И METADATA")
    metadata_path = locate_metadata(DATASET_ROOT)
    metadata = parse_subject_metadata(metadata_path)
    ts_files = [p for p in find_ts_files(DATASET_ROOT) if p.stem.lower() not in EXCLUDE_SUBJECTS]
    if not ts_files:
        raise FileNotFoundError("Не найдено ни одного подходящего .ts файла")
    print(f"DATASET_ROOT: {DATASET_ROOT}")
    print(f"Metadata: {metadata_path}")
    print(f"Найдено записей после исключений: {len(ts_files)}")

    section("2. QC И БАЗОВЫЕ ПРИЗНАКИ ПОХОДКИ")
    feature_rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    raw_records: dict[str, pd.DataFrame] = {}
    cycle_logs: dict[str, pd.DataFrame] = {}
    processing_errors: list[dict[str, str]] = []
    for index, path in enumerate(ts_files, start=1):
        sid = path.stem.lower()
        try:
            features, qc, cycle_log, raw = process_subject(path)
            feature_rows.append(features)
            qc_rows.append(qc)
            raw_records[sid] = raw
            cycle_logs[sid] = cycle_log
            print(f"[{index}/{len(ts_files)}] {sid}: {features['n_cycles_after_qc']} циклов после QC")
        except Exception as exc:
            processing_errors.append({"subject_id": sid, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{index}/{len(ts_files)}] ОШИБКА {sid}: {exc}")
    if not feature_rows:
        raise RuntimeError("Не удалось обработать ни одного участника")

    gait_df = pd.DataFrame(feature_rows)
    qc_df = pd.DataFrame(qc_rows)
    gait_df = gait_df.merge(metadata, on=["subject_id", "class"], how="left")
    gait_df = gait_df.sort_values("subject_id").reset_index(drop=True)

    section("3. МОДЕЛЬ ОБРАТНОГО МАЯТНИКА")
    pendulum_results: dict[str, dict[str, Any]] = {}
    fsr_records: dict[str, tuple[np.ndarray, float]] = {}
    fsr_audit_rows: list[dict[str, Any]] = []
    for index, row in gait_df.iterrows():
        sid = str(row["subject_id"])
        if sid not in raw_records:
            continue
        ts_path = next((p for p in ts_files if p.stem.lower() == sid), None)
        if ts_path is None:
            continue
        header_path = ts_path.with_suffix(".hea")
        try:
            signals, fs, audit = read_wfdb_fsr_record(header_path)
            fsr_records[sid] = (signals, fs)
            for item in audit:
                fsr_audit_rows.append({"subject_id": sid, **item})
            params = make_pendulum_parameters(float(row["height_m"]), float(row["weight_kg"]))
            timeseries, phases, result = simulate_subject_pendulum(
                sid, cycle_logs[sid], raw_records[sid], signals, fs, params
            )
            pendulum_results[sid] = {"timeseries": timeseries, "phases": phases, "features": result}
            print(f"[{index + 1}/{len(gait_df)}] {sid}: модель рассчитала {result['n_pendulum_cycles']} циклов")
        except Exception as exc:
            fsr_audit_rows.append({"subject_id": sid, "status": f"error: {type(exc).__name__}: {exc}"})
            processing_errors.append({"subject_id": sid, "error": f"pendulum: {type(exc).__name__}: {exc}"})
            print(f"[{index + 1}/{len(gait_df)}] МАЯТНИК ПРОПУЩЕН {sid}: {exc}")

    if not pendulum_results:
        raise RuntimeError("Не удалось рассчитать маятниковую модель ни для одного участника")

    pendulum_df, pendulum_ts, pendulum_phases, pendulum_cycles = aggregate_pendulum_outputs(pendulum_results)
    analysis = gait_df.merge(pendulum_df, on=["subject_id", "class"], how="inner", suffixes=("", "_pendulum"))
    # Для честного сравнения gait-only / pendulum-only / combined используем один
    # и тот же набор пациентов с полным набором механических признаков.
    analysis = analysis.replace([np.inf, -np.inf], np.nan)
    valid_mech = analysis[PENDULUM_FEATURES].notna().all(axis=1)
    excluded_for_mechanics = analysis.loc[~valid_mech, "subject_id"].astype(str).tolist()
    analysis = analysis.loc[valid_mech].sort_values("subject_id").reset_index(drop=True)
    if analysis.empty:
        raise RuntimeError("После исключения записей без полного набора механических признаков не осталось пациентов")

    # сохраняем физические параметры и допущения для воспроизводимости
    assumptions = [item["features"]["_assumptions"] for item in pendulum_results.values()]
    (OUTPUT_DIR / "pendulum_model_assumptions.json").write_text(
        json.dumps({
            "model_name": "approximate single-link inverted pendulum",
            "global_parameters": {
                "com_height_fraction_of_body_height": COM_HEIGHT_AS_FRACTION_OF_HEIGHT,
                "angle_amplitude_deg": PENDULUM_ANGLE_AMPLITUDE_DEG,
                "support_damping_nms_rad": SUPPORT_DAMPING_NMS_RAD,
                "fsr_transition_weight": FSR_TRANSITION_WEIGHT,
                "gravity_m_s2": GRAVITY_M_S2,
            },
            "participant_parameters_and_limits": assumptions,
            "excluded_from_common_classification_cohort_due_to_missing_mechanics": excluded_for_mechanics,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    gait_df.to_csv(OUTPUT_DIR / "gait_features_by_subject.csv", index=False, encoding="utf-8-sig")
    pendulum_df.to_csv(OUTPUT_DIR / "pendulum_features_by_subject.csv", index=False, encoding="utf-8-sig")
    analysis.to_csv(OUTPUT_DIR / "gait_plus_pendulum_features_by_subject.csv", index=False, encoding="utf-8-sig")
    qc_df.to_csv(OUTPUT_DIR / "qc_summary_by_subject.csv", index=False, encoding="utf-8-sig")
    if cycle_logs:
        pd.concat(cycle_logs.values(), ignore_index=True).to_csv(
            OUTPUT_DIR / "qc_cycle_log.csv", index=False, encoding="utf-8-sig"
        )
    if not pendulum_ts.empty:
        pendulum_ts.to_csv(OUTPUT_DIR / "pendulum_timeseries_all.csv.gz", index=False, compression="gzip", encoding="utf-8")
    pendulum_phases.to_csv(OUTPUT_DIR / "pendulum_phase_summary.csv", index=False, encoding="utf-8-sig")
    pendulum_cycles.to_csv(OUTPUT_DIR / "pendulum_cycle_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fsr_audit_rows).to_csv(OUTPUT_DIR / "fsr_header_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(processing_errors, columns=["subject_id", "error"]).to_csv(
        OUTPUT_DIR / "processing_errors.csv", index=False, encoding="utf-8-sig"
    )

    section("4. ПОДГОТОВКА ДАННЫХ ДЛЯ 1D-CNN")
    labels_by_id = dict(zip(gait_df["subject_id"].astype(str), gait_df["class"].astype(str)))
    if EXPORT_RAW_CYCLE_WINDOWS:
        index_df = export_raw_cycle_windows(raw_records, cycle_logs, fsr_records, labels_by_id, OUTPUT_DIR)
        print(f"Экспортировано окон: {len(index_df)}")

    section("5. ПРИМЕР МОДЕЛИ И АНИМАЦИЯ")
    save_example_pendulum_plots(pendulum_ts, ANIMATION_SUBJECT_ID, OUTPUT_DIR)
    save_example_animation(pendulum_ts, ANIMATION_SUBJECT_ID, OUTPUT_DIR)

    section("6. СРАВНЕНИЕ КЛАССИФИКАТОРОВ")
    class_counts = analysis["class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    print("Пациентов в общей выборке:")
    print(class_counts.to_string())
    if (class_counts < 3).any():
        raise RuntimeError("В одном из классов меньше трёх пациентов; nested stratified group CV невозможна")

    feature_sets: dict[str, list[str]] = {
        "gait_only": GAIT_FEATURES,
        "pendulum_only": PENDULUM_FEATURES,
        "gait_plus_pendulum": GAIT_FEATURES + PENDULUM_FEATURES,
    }
    available_demo = [c for c in ANTHROPOMETRY_CONTROL_FEATURES if c in analysis.columns]
    if available_demo:
        feature_sets["anthropometry_control"] = available_demo
        feature_sets["gait_plus_anthropometry_control"] = GAIT_FEATURES + available_demo

    metrics_rows: list[dict[str, Any]] = []
    fold_and_importance_rows: list[dict[str, Any]] = []
    analysis_sets_done: set[str] = set()
    for name, columns in feature_sets.items():
        try:
            print(f"Оценка {name} ({len(columns)} признаков)")
            metrics, _, fold_rows = evaluate_feature_set(
                analysis, name, columns, OUTPUT_DIR, use_selector=False,
                tabpfn_classifier_class=tabpfn_classifier_class,
            )
            metrics_rows.append(metrics)
            fold_and_importance_rows.extend(fold_rows)
            analysis_sets_done.add(name)
        except Exception as exc:
            print(f"Ошибка набора {name}: {type(exc).__name__}: {exc}")
            (OUTPUT_DIR / "model_errors.txt").open("a", encoding="utf-8").write(
                f"{name}: {type(exc).__name__}: {exc}\n"
            )

    tsfresh_status = "not_attempted"
    if RUN_TSFRESH:
        section("7. TSFRESH")
        try:
            tsfresh_df = extract_tsfresh_features(cycle_logs, analysis["subject_id"].astype(str).tolist(), OUTPUT_DIR)
            tsfresh_df.index = analysis["subject_id"].astype(str)
            tsfresh_df = tsfresh_df.loc[analysis["subject_id"].astype(str)]
            tsfresh_sets: dict[str, pd.DataFrame] = {
                "tsfresh_only": tsfresh_df.reset_index(drop=True),
                "gait_plus_tsfresh": pd.concat([
                    analysis[GAIT_FEATURES].reset_index(drop=True), tsfresh_df.reset_index(drop=True)
                ], axis=1),
                "gait_pendulum_plus_tsfresh": pd.concat([
                    analysis[GAIT_FEATURES + PENDULUM_FEATURES].reset_index(drop=True), tsfresh_df.reset_index(drop=True)
                ], axis=1),
            }
            for name, matrix in tsfresh_sets.items():
                print(f"Оценка {name} ({matrix.shape[1]} исходных признаков; отбор внутри inner CV)")
                # evaluate_feature_set берет колонки из data, поэтому временно
                # собираем отдельный data-frame с теми же ID/метками и tsfresh.
                temp = analysis[["subject_id", "class"]].reset_index(drop=True).join(matrix.reset_index(drop=True))
                cols = list(matrix.columns)
                metrics, _, fold_rows = evaluate_feature_set(temp, name, cols, OUTPUT_DIR, use_selector=True)
                metrics_rows.append(metrics)
                fold_and_importance_rows.extend(fold_rows)
            tsfresh_status = "completed"
        except ImportError as exc:
            tsfresh_status = "unavailable"
            (OUTPUT_DIR / "tsfresh_error.txt").write_text(str(exc), encoding="utf-8")
            print(f"tsfresh пропущен: {exc}")
        except Exception as exc:
            tsfresh_status = "failed"
            (OUTPUT_DIR / "tsfresh_error.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
            print(f"Ошибка tsfresh: {type(exc).__name__}: {exc}")

    if not metrics_rows:
        raise RuntimeError("Ни один классификационный эксперимент не завершился успешно")
    metrics_df = pd.DataFrame(metrics_rows).sort_values("macro_f1", ascending=False)
    metrics_df.to_csv(OUTPUT_DIR / "model_metrics_all.csv", index=False, encoding="utf-8-sig")
    # В fold_and_importance_rows смешаны два типа записей; сохраняем в одном
    # аудиторском файле, а permutation importance отдельно агрегируем.
    if fold_and_importance_rows:
        pd.DataFrame(fold_and_importance_rows).to_csv(
            OUTPUT_DIR / "fold_metrics_and_importance_raw.csv", index=False, encoding="utf-8-sig"
        )
        importance_only = [r for r in fold_and_importance_rows if "importance_mean" in r]
        save_importance_summary(importance_only, OUTPUT_DIR)
    save_model_comparison(metrics_df, OUTPUT_DIR)

    section("ИТОГОВЫЕ МЕТРИКИ")
    display_columns = [c for c in [
        "feature_set", "n_subjects", "n_features", "accuracy", "balanced_accuracy", "macro_f1",
        "macro_roc_auc_ovr", "fold_macro_f1_sd", "selected_model_families",
    ] if c in metrics_df.columns]
    print(metrics_df[display_columns].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    readme = f"""GaitNDD — integrated experiment with approximate inverted-pendulum features

Input: local dataset directory: {DATASET_ROOT}
The script does not download the GaitNDD dataset. When TabPFN is enabled, the
TabPFN package may download pretrained model weights on its first fit.

Common classification cohort: {len(analysis)} participants.
Class counts:
{class_counts.to_string()}

Completed feature sets:
{metrics_df[['feature_set','n_subjects','n_features','macro_f1','balanced_accuracy']].to_string(index=False)}

TSFRESH status: {tsfresh_status}
TabPFN status: {tabpfn_status}
TabPFN is an optional candidate in the nested inner-CV model-family selector for
{", ".join(sorted(TABPFN_FEATURE_SETS))}. It is not used for tsfresh feature sets.
The classifier receives non-standardized features after median imputation; this
matches the original v2 setup. The first fit may download pretrained weights and
may require acceptance of the model-weight license. For headless environments,
set TABPFN_TOKEN outside the script (for example, in the PyCharm run configuration).
No API token is stored in this script. Check the model-weight license for the
intended use before running TabPFN.

Important physical-model limits:
- pendulum angle is prescribed, not measured;
- COM height is approximated as 0.53 * body height;
- FSR is normalized separately per foot and is not force-calibrated;
- double support is not represented as a two-contact dynamical phase;
- support moment is model inverse dynamics, not a measured joint moment;
- energy values are model-based estimates.

The classification unit is one row per participant. Outer and inner folds use
StratifiedGroupKFold with subject_id groups. OOF metrics are the performance
estimates; final_*.joblib models are refit on all participants and their training
scores must not be reported as independent generalization results.

CNN preparation:
cycle_windows_for_cnn.npz contains windows [N, 2, {RAW_WINDOW_POINTS}] with
record-level robust-z normalized FSR channels. The CNN is not trained in this script.
"""
    (OUTPUT_DIR / "README_RESULTS.txt").write_text(readme, encoding="utf-8")

    section("ГОТОВО")
    print(f"Результаты: {OUTPUT_DIR.resolve()}")
    print("Основные файлы:")
    for filename in [
        "gait_features_by_subject.csv",
        "pendulum_features_by_subject.csv",
        "gait_plus_pendulum_features_by_subject.csv",
        "pendulum_timeseries_all.csv.gz",
        "pendulum_cycle_summary.csv",
        "model_metrics_all.csv",
        "permutation_importance_summary.csv",
        "cycle_windows_for_cnn.npz",
        "README_RESULTS.txt",
        "tabpfn_status.txt",
    ]:
        path = OUTPUT_DIR / filename
        if path.exists():
            print(f"  - {filename}")
    print("\nВажно: модельные признаки не являются измеренными углами, силами или суставными моментами.")
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"\nОШИБКА: {type(error).__name__}: {error}", file=sys.stderr)
        raise

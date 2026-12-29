"""
algo.py – HDX SUPER VIP MERGED AI ENGINE (KHÔNG RÚT GỌN / UNABRIDGED)
=====================================================================
Gộp toàn bộ 100% logic từ:
  1. hdx-ultimate-ai/config.py              (cấu hình trung tâm & biến môi trường)
  2. hdx-ultimate-ai/feature_engineering.py (SessionRecord, normalize, FeatureBuilder, detect_anomalies)
  3. hdx-ultimate-ai/history_manager.py     (SQLite WAL: sessions, predictions, model_versions, meta)
  4. hdx-ultimate-ai/lstm_model.py          (Full NumPy LSTM & GRU + BPTT + Adam + Early Stopping)
  5. hdx-ultimate-ai/evaluation.py          (Accuracy, Precision, Recall, F1, Brier, Log-loss, ROC-AUC, Calibration)
  6. hdx-ultimate-ai/ensemble_model.py      (Logistic, RandomForest, GradientBoosting, XGBoost, LightGBM, CatBoost)
  7. hdx-ultimate-ai/training.py            (Walk-forward validation chống rò rỉ dữ liệu & versioning)
  8. hdx-ultimate-ai/prediction_engine.py   (PredictionEngine, cache, auto-retrain, phân tích tiếng Việt)
  9. LC79 main.py gốc                       (35 Cores AI + 13 phương pháp thống kê gốc)
 10. VIP Theo Cầu + Bẻ Cầu + Anti-Trap      (11 algos THEO CẦU + 15 algos BẺ CẦU/Hazard + Online Logistic
                                             + Regime Detector + Break Hazard + Auto-Flip chống bịp)

Lưu ý kỹ thuật trung thực:
  - Không thuật toán nào có thể đảm bảo chính xác tuyệt đối trên kết quả ngẫu nhiên/công bằng.
  - Hệ thống đo Brier score & accuracy thực tế ngoài mẫu (out-of-sample), cảnh báo khi các nhóm
    mâu thuẫn hoặc Brier >= 0.25.
  - Tự động dùng FULL ML/DL (NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, LSTM, GRU) khi các
    thư viện được cài đặt; tự fallback mượt về pure-Python + Online Logistic + 26 specialists + 35 cores
    khi chạy trên môi trường tối giản.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import math
import os
import pickle
import random
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    joblib = None  # type: ignore[assignment]
    HAS_JOBLIB = False


def _save_joblib_or_pickle(obj: Any, path: str | Path) -> None:
    if HAS_JOBLIB:
        joblib.dump(obj, path, compress=3)
    else:
        with open(str(path), "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def _load_joblib_or_pickle(path: str | Path) -> Any:
    if HAS_JOBLIB:
        return joblib.load(str(path))
    with open(str(path), "rb") as f:
        return pickle.load(f)


# =========================================================================== #
# SECTION 1: CONFIG (hdx-ultimate-ai/config.py)
# =========================================================================== #
"""
HDX ULTIMATE AI – TÀI XỈU PREDICTION ENGINE
config.py – Cấu hình trung tâm (đọc từ biến môi trường, có giá trị mặc định an toàn).

Tất cả tham số có thể đổi qua env:
  HDX_DATA_DIR, HDX_MODEL_DIR, HDX_DB_PATH, HDX_MIN_HISTORY,
  HDX_LSTM_HIDDEN, HDX_SEQ_LEN, HDX_WF_FOLDS, HDX_RETRAIN_EVERY,
  HDX_API_KEY, HDX_RATE_LIMIT_PER_MIN
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Đường dẫn
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("HDX_DATA_DIR", str(BASE_DIR / "data")))
MODEL_DIR = Path(os.environ.get("HDX_MODEL_DIR", str(BASE_DIR / "models")))
DB_PATH = Path(os.environ.get("HDX_DB_PATH", str(DATA_DIR / "hdx_history.db")))

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Luật Tài / Xỉu
# --------------------------------------------------------------------------- #
RESULT_TAI = "TÀI"
RESULT_XIU = "XỈU"
MIN_SUM = 3
MAX_SUM = 18
TAI_THRESHOLD = 11  # tổng >= 11 => TÀI, <= 10 => XỈU

# --------------------------------------------------------------------------- #
# Dữ liệu & đặc trưng
# --------------------------------------------------------------------------- #
# Số phiên lịch sử tối thiểu để được phép dự đoán (dưới ngưỡng => NO_DATA)
MIN_HISTORY_SESSIONS = int(os.environ.get("HDX_MIN_HISTORY", "30"))

# Cửa sổ thống kê cho feature engineering
FEATURE_WINDOWS = (5, 10, 20, 50, 100, 200)

# Số phiên tối đa đọc vào cho một lần dự đoán (đủ cho cửa sổ 200 + chuỗi LSTM)
MAX_LOOKBACK_SESSIONS = int(os.environ.get("HDX_LOOKBACK", "2000"))

# --------------------------------------------------------------------------- #
# Mô hình chuỗi (LSTM / GRU)
# --------------------------------------------------------------------------- #
SEQ_LEN = int(os.environ.get("HDX_SEQ_LEN", "20"))
SEQ_HIDDEN = int(os.environ.get("HDX_LSTM_HIDDEN", "24"))
SEQ_EPOCHS = int(os.environ.get("HDX_SEQ_EPOCHS", "40"))
SEQ_BATCH = int(os.environ.get("HDX_SEQ_BATCH", "64"))
SEQ_LR = float(os.environ.get("HDX_SEQ_LR", "0.004"))

# --------------------------------------------------------------------------- #
# Walk-forward validation / huấn luyện
# --------------------------------------------------------------------------- #
WF_FOLDS = int(os.environ.get("HDX_WF_FOLDS", "4"))
WF_MIN_TRAIN = int(os.environ.get("HDX_WF_MIN_TRAIN", "150"))
WF_STEP = int(os.environ.get("HDX_WF_STEP", "60"))

# Số phiên mới tối thiểu để tự động retrain nền
RETRAIN_EVERY_NEW = int(os.environ.get("HDX_RETRAIN_EVERY", "100"))

# Ngưỡng cải thiện để kích hoạt model mới (brier mới <= brier cũ * (1 + tolerance))
ACTIVATE_BRIER_TOLERANCE = float(os.environ.get("HDX_ACTIVATE_TOLERANCE", "0.02"))

# Model tốt hơn coin-flip (brier 0.25) hay không – dùng để hạ độ tin cậy
COIN_FLIP_BRIER = 0.25

# --------------------------------------------------------------------------- #
# Độ tin cậy
# --------------------------------------------------------------------------- #
CONFIDENCE_HIGH = float(os.environ.get("HDX_CONF_HIGH", "0.65"))
CONFIDENCE_MEDIUM = float(os.environ.get("HDX_CONF_MED", "0.55"))
# Độ lệch tối đa giữa các model (std) trước khi bị coi là bất đồng
ENSEMBLE_DISAGREEMENT_MAX = float(os.environ.get("HDX_DISAGREE_MAX", "0.08"))

# Trọng số tối thiểu cho một model trong ensemble
MIN_MODEL_WEIGHT = 0.02
# Nhiệt độ softmax khi chuyển OOS loss -> trọng số (nhỏ hơn => nhạy hơn)
WEIGHT_TEMPERATURE = 0.03

# --------------------------------------------------------------------------- #
# Cache / rate limit
# --------------------------------------------------------------------------- #
CACHE_TTL_SECONDS = float(os.environ.get("HDX_CACHE_TTL", "5"))
RATE_LIMIT_PER_MIN = int(os.environ.get("HDX_RATE_LIMIT_PER_MIN", "60"))

# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
API_KEY = os.environ.get("HDX_API_KEY", "").strip()  # rỗng => không bắt key
MODEL_NAME = "HDX ENSEMBLE AI"
APP_NAME = "HDX ULTIMATE AI – TÀI XỈU PREDICTION ENGINE"
APP_VERSION = "1.0.0"

# Tên model trong ensemble
TABULAR_MODEL_NAMES = (
    "logistic",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
)
SEQUENCE_MODEL_NAMES = ("lstm", "gru")
ALL_MODEL_NAMES = TABULAR_MODEL_NAMES + SEQUENCE_MODEL_NAMES


# =========================================================================== #
# SECTION 2: FEATURE ENGINEERING (hdx-ultimate-ai/feature_engineering.py)
# =========================================================================== #
"""
feature_engineering.py
Tiền xử lý dữ liệu + tạo feature thống kê từ lịch sử Tài/Xỉu.

Nguyên tắc chống rò rỉ dữ liệu (anti-leakage):
  - Feature cho dự đoán phiên i+1 CHỈ dùng dữ liệu từ phiên 0..i.
  - Không có feature nào đọc dữ liệu tương lai.
  - Chuẩn hoá (scaling) nằm trong pipeline của từng model, fit trên tập train.
"""

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

# [merged] import numpy as np -> handled by HAS_NUMPY header



# --------------------------------------------------------------------------- #
# Parse dữ liệu thô
# --------------------------------------------------------------------------- #
@dataclass
class SessionRecord:
    session_id: int
    result_raw: str
    total: int
    result: str
    dice: Optional[tuple[int, int, int]] = None
    ts: Optional[int] = None
    time_str: Optional[str] = None
    source: str = "manual"


def result_from_total(total: int) -> str:
    """Tổng 3 xúc xắc >= 11 => TÀI, còn lại => XỈU."""
    return RESULT_TAI if total >= TAI_THRESHOLD else RESULT_XIU


def parse_result_raw(raw) -> tuple[Optional[tuple[int, int, int]], Optional[int], Optional[str]]:
    """Chuyển '145' / [1,4,5] -> ((1,4,5), 10, 'XỈU'). Trả (None, None, None) nếu không hợp lệ."""
    if raw is None:
        return None, None, None

    if isinstance(raw, (list, tuple)):
        vals = [int(x) for x in raw if str(x).strip() != ""]
        if len(vals) == 3 and all(1 <= v <= 6 for v in vals):
            total = sum(vals)
            return (vals[0], vals[1], vals[2]), total, result_from_total(total)
        return None, None, None

    s = str(raw).strip()
    digits = [int(ch) for ch in s if ch.isdigit()]
    if len(digits) == 3 and all(1 <= d <= 6 for d in digits):
        total = sum(digits)
        return (digits[0], digits[1], digits[2]), total, result_from_total(total)
    return None, None, None


def normalize_record(obj: dict) -> Optional[SessionRecord]:
    """Chuẩn hoá 1 bản ghi từ nhiều định dạng nguồn (API Sunwin, JSON tự do...).

    Hỗ trợ:
      - sessionId / session_id / id
      - resultRaw / result_raw / raw / dice
      - parsed.dice, parsed.sum, parsed.result
      - total / sum, result ('TÀI'|'XỈU')
      - time / ts (epoch ms), timeStr / time_str
    """
    if not isinstance(obj, dict):
        return None

    sid = obj.get("sessionId", obj.get("session_id", obj.get("id")))
    if sid is None:
        return None
    try:
        sid = int(sid)
    except (TypeError, ValueError):
        return None

    raw = obj.get("resultRaw", obj.get("result_raw", obj.get("raw")))
    parsed = obj.get("parsed") or {}
    dice = None
    total = None
    result = None

    d, t, r = parse_result_raw(raw)
    if d is None and parsed.get("dice") is not None:
        d, t, r = parse_result_raw(parsed.get("dice"))
    if d is None and isinstance(obj.get("dice"), (list, tuple, str)):
        d, t, r = parse_result_raw(obj["dice"])

    if d is not None:
        dice, total, result = d, t, r

    if total is None:
        for key in ("total", "sum", "tong"):
            if obj.get(key) is not None:
                try:
                    total = int(obj[key])
                except (TypeError, ValueError):
                    total = None
                break
    if total is None and parsed.get("sum") is not None:
        try:
            total = int(parsed["sum"])
        except (TypeError, ValueError):
            total = None

    if total is not None and not (MIN_SUM <= total <= MAX_SUM):
        return None

    if result is None:
        for key in ("result", "ket_qua"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                result = val.strip().upper()
                if result in ("TAI", "TÀI"):
                    result = RESULT_TAI
                elif result in ("XIU", "XỈU"):
                    result = RESULT_XIU
                else:
                    result = None
                break
    if result is None and parsed.get("result") is not None:
        val = str(parsed["result"]).strip().upper()
        if val in ("TÀI", "TAI"):
            result = RESULT_TAI
        elif val in ("XỈU", "XIU"):
            result = RESULT_XIU
    if result is None and total is not None:
        result = result_from_total(total)

    if total is None and result is not None:
        # Không có tổng nhưng có kết quả: dùng giá trị đại diện để model vẫn chạy
        total = 12 if result == RESULT_TAI else 9
    if result is None and total is None:
        return None

    ts = obj.get("time", obj.get("ts", obj.get("timestamp")))
    try:
        ts = int(ts) if ts is not None else None
    except (TypeError, ValueError):
        ts = None
    time_str = obj.get("timeStr", obj.get("time_str"))

    raw_str = str(raw) if raw is not None else (
        "".join(str(x) for x in dice) if dice else str(total)
    )

    return SessionRecord(
        session_id=sid,
        result_raw=raw_str,
        total=int(total),
        result=result,
        dice=dice,
        ts=ts,
        time_str=str(time_str) if time_str is not None else None,
        source=obj.get("source", "import"),
    )


# --------------------------------------------------------------------------- #
# Helper toán học
# --------------------------------------------------------------------------- #
def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _binary_entropy(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def _longest_run(bits: np.ndarray) -> int:
    if bits.size == 0:
        return 0
    best = cur = 1
    for k in range(1, bits.size):
        if bits[k] == bits[k - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def _current_streak(bits: np.ndarray) -> int:
    """+N nếu N phiên TÀI liên tiếp gần nhất, -N nếu N phiên XỈU liên tiếp."""
    if bits.size == 0:
        return 0
    last = bits[-1]
    n = 1
    for k in range(bits.size - 2, -1, -1):
        if bits[k] == last:
            n += 1
        else:
            break
    return n if last == 1 else -n


def _switch_rate(bits: np.ndarray) -> float:
    if bits.size < 2:
        return 0.0
    return float(np.mean(bits[1:] != bits[:-1]))


def _transition(bits: np.ndarray, from_val: int) -> float:
    """P(kết quả kế tiếp = 1 | phiên trước = from_val)."""
    if bits.size < 2:
        return 0.5
    prev = bits[:-1]
    nxt = bits[1:]
    mask = prev == from_val
    cnt = int(mask.sum())
    if cnt == 0:
        return 0.5
    return float(nxt[mask].mean())


# --------------------------------------------------------------------------- #
# FeatureBuilder
# --------------------------------------------------------------------------- #
class FeatureBuilder:
    """Tạo feature tabular cho từng phiên (chỉ dùng dữ liệu quá khứ).

    Cách dùng:
        fb = FeatureBuilder()
        X, y, idx = fb.build_training_matrix(results, totals)
        vec = fb.build_one(results, totals, i)   # dự đoán results[i+1]
    """

    def __init__(self, windows: Sequence[int] = FEATURE_WINDOWS, seq_len: int = SEQ_LEN):
        self.windows = tuple(sorted(set(int(w) for w in windows if int(w) > 1)))
        self.seq_len = int(seq_len)
        self._names: Optional[list[str]] = None

    # ------------------------------------------------------------------ #
    # Tên feature (cố định, dùng để lưu vào model bundle)
    # ------------------------------------------------------------------ #
    def feature_names(self) -> list[str]:
        if self._names is not None:
            return list(self._names)
        names: list[str] = [
            "cur_streak_norm",
            "last_result",
            "last_total_norm",
            "last_sum_dev",
            "last_sum_abs_dev",
            "dice_mean_norm",
            "has_dice",
            "tai_rate_all",
            "tail_bits_5",
            "tail_bits_3",
            "pattern_tai_prob_3",
            "pattern_count_3",
            "pattern_tai_prob_2",
            "entropy_20",
            "anomaly_last_sum",
            "is_high_sum_last",
            "is_low_sum_last",
        ]
        for w in self.windows:
            names.extend(
                [
                    f"tai_rate_{w}",
                    f"sum_mean_{w}",
                    f"sum_std_{w}",
                    f"switch_rate_{w}",
                    f"max_run_{w}",
                    f"repeat_pair_rate_{w}",
                    f"trans_t_to_x_{w}",
                    f"trans_x_to_t_{w}",
                    f"extreme_rate_{w}",
                ]
            )
        self._names = names
        return list(names)

    # ------------------------------------------------------------------ #
    # Feature cho một thời điểm i (dự đoán i+1)
    # ------------------------------------------------------------------ #
    def build_one(self, results: np.ndarray, totals: np.ndarray, counts_dice: np.ndarray, i: int) -> np.ndarray:
        """results: mảng 1/0 (TÀI=1), totals: tổng điểm, counts_dice: cờ có dice hay không."""
        hist = results[: i + 1]
        tot_hist = totals[: i + 1]
        n = hist.size
        if n == 0:
            return np.zeros(len(self.feature_names()), dtype=np.float64)

        last_bits = hist[-5:]
        tail5 = float(np.dot(last_bits[::-1], [16, 8, 4, 2, 1]) / 31.0) if last_bits.size == 5 else float(
            np.mean(last_bits)
        )
        last3 = hist[-3:]
        tail3 = float(last3[-1]) if last3.size else 0.0

        streak = _current_streak(hist)
        last_total = float(tot_hist[-1])
        last5_mean = float(tot_hist[-5:].mean()) if n >= 5 else float(tot_hist.mean())
        sum_dev = (last_total - last5_mean) / 6.0

        feats: list[float] = [
            float(np.clip(streak, -20, 20)) / 20.0,
            float(hist[-1]),
            last_total / 18.0,
            sum_dev,
            abs(sum_dev),
            float(np.clip(tot_hist[-1] / 3.0, 1.0, 6.0) / 6.0) if counts_dice[-1] else 0.0,
            float(counts_dice[-1]),
            float(hist.mean()),
            tail5,
            tail3,
        ]

        # Mẫu chuỗi 3 kết quả gần nhất xuất hiện bao nhiêu lần trong 200 phiên, sau đó ra gì
        look = min(n, 200)
        seg = hist[n - look :]
        pat = hist[-3:] if n >= 3 else hist
        plen = pat.size
        p_tai, p_cnt = 0.5, 0
        if seg.size > plen:
            hits = []
            for t in range(0, seg.size - plen):
                if np.array_equal(seg[t : t + plen], pat):
                    hits.append(seg[t + plen])
            p_cnt = len(hits)
            if p_cnt > 0:
                p_tai = float((np.sum(hits) + 1.0) / (p_cnt + 2.0))
        feats.extend([p_tai, min(p_cnt, 50) / 50.0])

        # Mẫu 2 kết quả gần nhất
        p_tai2 = 0.5
        pat2 = hist[-2:] if n >= 2 else hist
        if seg.size > pat2.size and pat2.size == 2:
            hits2 = []
            for t in range(0, seg.size - 2):
                if np.array_equal(seg[t : t + 2], pat2):
                    hits2.append(seg[t + 2])
            if hits2:
                p_tai2 = float((np.sum(hits2) + 1.0) / (len(hits2) + 2.0))
        feats.append(p_tai2)

        tail20 = hist[-20:]
        feats.append(_binary_entropy(float(tail20.mean())) / 1.0)

        # Bất thường: tổng lệch > 2.2 std so với cửa sổ 50
        win50 = tot_hist[-50:]
        sd50 = float(win50.std())
        z = abs(last_total - float(win50.mean())) / (sd50 + 1e-6)
        feats.append(1.0 if z > 2.2 else 0.0)
        feats.append(1.0 if last_total >= 14 else 0.0)
        feats.append(1.0 if last_total <= 7 else 0.0)

        # Feature theo cửa sổ
        for w in self.windows:
            sw = hist[-w:]
            tw = tot_hist[-w:]
            ww = min(w, sw.size)
            tai_rate = float(sw.mean())
            sum_mean = float(tw.mean()) / 18.0
            sum_std = float(tw.std()) / 6.0
            sw_rate = _switch_rate(sw)
            max_run = _longest_run(sw) / float(ww)
            # tỷ lệ cặp trùng nhau (repeat pair)
            if sw.size >= 2:
                rep = float(np.mean(sw[1:] == sw[:-1]))
            else:
                rep = 0.0
            trans_tx = _transition(sw, 1) if ww > 5 else 0.5
            trans_xt = _transition(sw, 0) if ww > 5 else 0.5
            extreme = float(np.mean((tw <= 7) | (tw >= 14)))
            feats.extend(
                [
                    tai_rate,
                    sum_mean,
                    sum_std,
                    sw_rate,
                    max_run,
                    rep,
                    trans_tx,
                    trans_xt,
                    extreme,
                ]
            )

        return np.asarray(feats, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Ma trận train: hàng thứ k dự đoán kết quả tại vị trí idx
    # ------------------------------------------------------------------ #
    def build_training_matrix(
        self,
        results: np.ndarray,
        totals: np.ndarray,
        counts_dice: np.ndarray,
        min_history: int = 30,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trả (X, y, target_indices) với target_indices[k] = vị trí kết quả cần dự đoán."""
        n = results.size
        start = max(1, int(min_history) - 1)
        rows: list[np.ndarray] = []
        ys: list[float] = []
        idxs: list[int] = []
        for i in range(start, n - 1):  # dùng 0..i để dự đoán i+1
            rows.append(self.build_one(results, totals, counts_dice, i))
            ys.append(float(results[i + 1]))
            idxs.append(i + 1)
        if not rows:
            return (
                np.zeros((0, len(self.feature_names())), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.int64),
            )
        return np.vstack(rows), np.asarray(ys, dtype=np.float64), np.asarray(idxs, dtype=np.int64)

    # ------------------------------------------------------------------ #
    # Ma trận feature cho phép dự đoán NGAY SAU phiên cuối cùng
    # ------------------------------------------------------------------ #
    def build_latest(self, results: np.ndarray, totals: np.ndarray, counts_dice: np.ndarray) -> np.ndarray:
        if results.size == 0:
            return np.zeros(len(self.feature_names()), dtype=np.float64)
        return self.build_one(results, totals, counts_dice, results.size - 1)

    # ------------------------------------------------------------------ #
    # Chuỗi thời gian cho LSTM/GRU
    # ------------------------------------------------------------------ #
    @staticmethod
    def sequence_step_features(results: np.ndarray, totals: np.ndarray, counts_dice: np.ndarray) -> np.ndarray:
        """Vector 5 chiều cho từng phiên: [is_tai, total_norm, total_sq, extreme, has_dice]."""
        r = results.astype(np.float64)
        t = (totals.astype(np.float64) - 10.5) / 7.5
        extreme = ((totals <= 6) | (totals >= 15)).astype(np.float64)
        return np.stack([r, t, t * t, extreme, counts_dice.astype(np.float64)], axis=1)

    def build_sequences(
        self,
        results: np.ndarray,
        totals: np.ndarray,
        counts_dice: np.ndarray,
        target_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Trả tensor (N, seq_len, 5). Với mỗi target index t: dùng các bước t-seq_len..t-1."""
        steps = self.sequence_step_features(results, totals, counts_dice)
        n = results.size
        if target_indices is None:
            target_indices = list(range(self.seq_len, n))
        L = self.seq_len
        out = []
        for t in target_indices:
            if t < 1:
                out.append(np.zeros((L, steps.shape[1]), dtype=np.float64))
                continue
            start = t - L
            if start < 0:
                seq = np.zeros((L, steps.shape[1]), dtype=np.float64)
                seq[-t:] = steps[:t]
            else:
                seq = steps[start:t]
            out.append(seq)
        if not out:
            return np.zeros((0, L, steps.shape[1]), dtype=np.float64)
        return np.asarray(out, dtype=np.float64)

    def build_latest_sequence(self, results: np.ndarray, totals: np.ndarray, counts_dice: np.ndarray) -> np.ndarray:
        """Chuỗi cho dự đoán kế tiếp: seq_len phiên gần nhất -> shape (1, seq_len, 5)."""
        steps = self.sequence_step_features(results, totals, counts_dice)
        L = self.seq_len
        n = steps.shape[0]
        seq = np.zeros((L, steps.shape[1]), dtype=np.float64)
        take = min(L, n)
        if take:
            seq[-take:] = steps[-take:]
        return seq[None, :, :]


# --------------------------------------------------------------------------- #
# Phát hiện bất thường trên toàn bộ lịch sử (cho API/analysis)
# --------------------------------------------------------------------------- #
def detect_anomalies(sessions: Iterable[SessionRecord]) -> list[dict]:
    """Trả danh sách cảnh báo dữ liệu bất thường (không sửa dữ liệu)."""
    alerts: list[dict] = []
    seen: set[int] = set()
    prev_total: Optional[int] = None
    totals_buf: list[int] = []
    for s in sessions:
        if s.session_id in seen:
            alerts.append({"type": "duplicate_session", "session_id": s.session_id})
        seen.add(s.session_id)

        if s.total is None or not (MIN_SUM <= int(s.total) <= MAX_SUM):
            alerts.append({"type": "invalid_total", "session_id": s.session_id, "value": s.total})
            continue
        if s.dice:
            if any((not (1 <= d <= 6)) for d in s.dice):
                alerts.append({"type": "invalid_dice", "session_id": s.session_id, "value": list(s.dice)})
            elif sum(s.dice) != s.total:
                alerts.append(
                    {"type": "sum_mismatch", "session_id": s.session_id, "dice_sum": sum(s.dice), "total": s.total}
                )
        if s.result not in (RESULT_TAI, RESULT_XIU):
            alerts.append({"type": "invalid_result", "session_id": s.session_id, "value": s.result})
        elif result_from_total(int(s.total)) != s.result:
            alerts.append(
                {
                    "type": "result_mismatch",
                    "session_id": s.session_id,
                    "total": s.total,
                    "result": s.result,
                }
            )

        totals_buf.append(int(s.total))
        if len(totals_buf) > 200:
            totals_buf.pop(0)
        if len(totals_buf) >= 50:
            arr = np.asarray(totals_buf[-50:], dtype=np.float64)
            z = abs(arr[-1] - arr.mean()) / (arr.std() + 1e-6)
            if z > 2.5:
                alerts.append({"type": "sum_outlier", "session_id": s.session_id, "z": round(float(z), 2)})
        prev_total = s.total
    return alerts




# =========================================================================== #
# SECTION 3: HISTORY MANAGER (hdx-ultimate-ai/history_manager.py)
# =========================================================================== #
"""
history_manager.py
Lưu trữ lịch sử phiên + dự đoán + phiên bản model bằng SQLite.

Bảng:
  sessions        – lịch sử kết quả Tài/Xỉu (khoá chính session_id, chống trùng)
  predictions     – mỗi lần dự đoán được lưu lại để đối chiếu sau
  model_versions  – phiên bản model (metrics, đường dẫn, đang active hay không)
  meta            – khoá/giá trị nội bộ (vd: mốc retrain)
"""

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

# [merged] import numpy as np -> handled by HAS_NUMPY header



class HistoryManager:
    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self.init_schema()

    # ------------------------------------------------------------------ #
    # Schema
    # ------------------------------------------------------------------ #
    def init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id INTEGER PRIMARY KEY,
                    result_raw TEXT,
                    dice1 INTEGER,
                    dice2 INTEGER,
                    dice3 INTEGER,
                    total INTEGER NOT NULL,
                    result TEXT NOT NULL,
                    ts INTEGER,
                    time_str TEXT,
                    source TEXT,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_ts ON sessions(ts);

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    predicted TEXT NOT NULL,
                    prob_tai REAL NOT NULL,
                    prob_xiu REAL NOT NULL,
                    confidence TEXT,
                    status TEXT,
                    model TEXT,
                    model_version TEXT,
                    detail TEXT,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_sid ON predictions(session_id);
                CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);

                CREATE TABLE IF NOT EXISTS model_versions (
                    version TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    metrics TEXT,
                    created_at REAL NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------ #
    # Sessions
    # ------------------------------------------------------------------ #
    def add_session(self, record: SessionRecord) -> bool:
        """Thêm 1 phiên. Trả True nếu là bản ghi mới, False nếu đã có (bỏ qua)."""
        if record is None:
            return False
        dice = record.dice or (None, None, None)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions
                (session_id, result_raw, dice1, dice2, dice3, total, result, ts, time_str, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(record.session_id),
                    record.result_raw,
                    dice[0],
                    dice[1],
                    dice[2],
                    int(record.total),
                    record.result,
                    record.ts,
                    record.time_str,
                    record.source,
                    time.time(),
                ),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def add_raw(self, obj: dict) -> bool:
        rec = normalize_record(obj)
        if rec is None:
            return False
        return self.add_session(rec)

    def add_many(self, records: Iterable) -> int:
        n = 0
        for item in records:
            if isinstance(item, SessionRecord):
                if self.add_session(item):
                    n += 1
            elif isinstance(item, dict):
                rec = normalize_record(item)
                if rec is not None and self.add_session(rec):
                    n += 1
        return n

    def _row_to_record(self, row: sqlite3.Row) -> SessionRecord:
        dice = None
        if row["dice1"] is not None and row["dice2"] is not None and row["dice3"] is not None:
            dice = (int(row["dice1"]), int(row["dice2"]), int(row["dice3"]))
        return SessionRecord(
            session_id=int(row["session_id"]),
            result_raw=row["result_raw"] or "",
            total=int(row["total"]),
            result=row["result"],
            dice=dice,
            ts=row["ts"],
            time_str=row["time_str"],
            source=row["source"] or "",
        )

    def get_sessions(self, limit: Optional[int] = None, ascending: bool = True) -> list[SessionRecord]:
        """Lấy lịch sử theo session_id tăng dần. Nếu limit: lấy N phiên MỚI NHẤT rồi sắp xếp tăng dần."""
        with self._lock:
            if limit is None:
                rows = self._conn.execute("SELECT * FROM sessions ORDER BY session_id ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM sessions ORDER BY session_id DESC LIMIT ?", (int(limit),)
                ).fetchall()
                rows = list(reversed(rows))
            sessions = [self._row_to_record(r) for r in rows]
        if not ascending:
            sessions.reverse()
        return sessions

    def count_sessions(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()
            return int(row["c"])

    def last_session(self) -> Optional[SessionRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions ORDER BY session_id DESC LIMIT 1").fetchone()
        return self._row_to_record(row) if row else None

    def get_session(self, session_id: int) -> Optional[SessionRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (int(session_id),)).fetchone()
        return self._row_to_record(row) if row else None

    @staticmethod
    def to_arrays(sessions: list[SessionRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Đổi list SessionRecord -> (results 1/0, totals, has_dice)."""
        n = len(sessions)
        results = np.zeros(n, dtype=np.float64)
        totals = np.zeros(n, dtype=np.float64)
        has_dice = np.zeros(n, dtype=np.float64)
        for k, s in enumerate(sessions):
            results[k] = 1.0 if s.result == RESULT_TAI else 0.0
            totals[k] = float(s.total)
            has_dice[k] = 1.0 if s.dice else 0.0
        return results, totals, has_dice

    def export_sessions(self) -> list[dict]:
        out = []
        for s in self.get_sessions():
            out.append(
                {
                    "sessionId": s.session_id,
                    "resultRaw": s.result_raw,
                    "dice": list(s.dice) if s.dice else None,
                    "sum": s.total,
                    "result": s.result,
                    "time": s.ts,
                    "timeStr": s.time_str,
                    "source": s.source,
                }
            )
        return out

    # ------------------------------------------------------------------ #
    # Predictions
    # ------------------------------------------------------------------ #
    def record_prediction(
        self,
        session_id: int,
        predicted: str,
        prob_tai: float,
        prob_xiu: float,
        confidence: str,
        status: str,
        model: str,
        model_version: str,
        detail: Optional[dict] = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO predictions
                (session_id, predicted, prob_tai, prob_xiu, confidence, status, model, model_version, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(session_id),
                    predicted,
                    float(prob_tai),
                    float(prob_xiu),
                    confidence,
                    status,
                    model,
                    model_version,
                    json.dumps(detail or {}, ensure_ascii=False),
                    time.time(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_prediction_for_session(self, session_id: int) -> Optional[dict]:
        """Dự đoán MỚI NHẤT đã lưu cho session_id (nếu có)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM predictions WHERE session_id = ? ORDER BY id DESC LIMIT 1", (int(session_id),)
            ).fetchone()
        if not row:
            return None
        return self._row_to_prediction(row)

    @staticmethod
    def _row_to_prediction(row: sqlite3.Row) -> dict:
        d = dict(row)
        try:
            d["detail"] = json.loads(d.get("detail") or "{}")
        except (TypeError, ValueError):
            d["detail"] = {}
        return d

    def list_predictions(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [self._row_to_prediction(r) for r in rows]

    def evaluated_predictions(self) -> list[dict]:
        """Tất cả dự đoán đã có kết quả thực tế (join sessions), cũ -> mới."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.id, p.session_id, p.predicted, p.prob_tai, p.prob_xiu,
                       p.confidence, p.status, p.model, p.model_version, p.created_at,
                       s.result AS actual, s.total AS actual_total
                FROM predictions p
                JOIN sessions s ON s.session_id = p.session_id
                WHERE p.status != 'NO_DATA'
                ORDER BY p.id ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Model versions
    # ------------------------------------------------------------------ #
    def save_model_version(self, version: str, path: str, metrics: dict, activate: bool = False) -> None:
        with self._lock:
            if activate:
                self._conn.execute("UPDATE model_versions SET is_active = 0")
            self._conn.execute(
                """
                INSERT INTO model_versions (version, path, metrics, created_at, is_active)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    path = excluded.path,
                    metrics = excluded.metrics,
                    created_at = excluded.created_at,
                    is_active = excluded.is_active
                """,
                (version, path, json.dumps(metrics, ensure_ascii=False), time.time(), 1 if activate else 0),
            )
            self._conn.commit()

    def set_active_model(self, version: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE model_versions SET is_active = 0")
            self._conn.execute("UPDATE model_versions SET is_active = 1 WHERE version = ?", (version,))
            self._conn.commit()

    def get_active_model(self) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM model_versions WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["metrics"] = json.loads(d.get("metrics") or "{}")
        except (TypeError, ValueError):
            d["metrics"] = {}
        return d

    def list_model_versions(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM model_versions ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["metrics"] = json.loads(d.get("metrics") or "{}")
            except (TypeError, ValueError):
                d["metrics"] = {}
            out.append(d)
        return out

    # ------------------------------------------------------------------ #
    # Meta
    # ------------------------------------------------------------------ #
    def set_meta(self, key: str, value) -> None:
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            self._conn.commit()

    def get_meta(self, key: str, default=None):
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except (TypeError, ValueError):
            return row["value"]

    def close(self) -> None:
        with self._lock:
            self._conn.close()




# =========================================================================== #
# SECTION 4: LSTM & GRU MODELS (hdx-ultimate-ai/lstm_model.py)
# =========================================================================== #
"""
lstm_model.py
Mạng nơ-ron hồi quy LSTM và GRU cài đặt bằng NumPy thuần (không cần PyTorch/TensorFlow).

Đặc điểm:
  - Forward + Backprop Through Time (BPTT) đầy đủ.
  - Optimizer Adam (có weight decay nhẹ, gradient clipping).
  - Early stopping trên tập validation lấy từ CUỐI chuỗi (giữ thứ tự thời gian).
  - Lưu/khôi phục trọng số bằng numpy arrays (pickle/joblib an toàn).
  - Chuẩn hoá đầu vào thực hiện trong model (dùng thống kê tập train).

Input : X shape (N, T, F)  – chuỗi T phiên, mỗi phiên F đặc trưng.
Output: P(TÀI) cho phiên kế tiếp.
"""

from typing import Optional

# [merged] import numpy as np -> handled by HAS_NUMPY header



def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


class _Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float = 1e-3, wd: float = 1e-5):
        self.lr = lr
        self.wd = wd
        self.b1 = 0.9
        self.b2 = 0.999
        self.eps = 1e-8
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        # gradient clipping theo global norm
        total = 0.0
        for k in params:
            g = grads.get(k)
            if g is not None:
                total += float(np.sum(g * g))
        norm = np.sqrt(total)
        clip = 5.0
        scale = clip / (norm + 1e-8) if norm > clip else 1.0

        for k in params:
            g = grads.get(k)
            if g is None:
                continue
            g = g * scale + self.wd * params[k]
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            mhat = self.m[k] / (1.0 - self.b1 ** self.t)
            vhat = self.v[k] / (1.0 - self.b2 ** self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class SequenceNet:
    """LSTM hoặc GRU 1 lớp + đầu ra tuyến tính (logit), huấn luyện bằng BPTT + Adam."""

    def __init__(self, kind: str = "lstm", input_dim: int = 5, hidden: int = 24, seed: int = 42):
        if kind not in ("lstm", "gru"):
            raise ValueError("kind phải là 'lstm' hoặc 'gru'")
        self.kind = kind
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.params: dict[str, np.ndarray] = {}
        self.const_prob: Optional[float] = None
        self.input_mean: Optional[np.ndarray] = None
        self.input_std: Optional[np.ndarray] = None
        # Chỉ số thống kê batch cuối (dùng cho logging/debug)
        self.last_loss: Optional[float] = None

    # ------------------------------------------------------------------ #
    # Khởi tạo trọng số
    # ------------------------------------------------------------------ #
    def _init_params(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        F = self.input_dim
        H = self.hidden

        def glorot(fan_in: int, fan_out: int) -> np.ndarray:
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_out, fan_in)).astype(np.float64)

        p: dict[str, np.ndarray] = {}
        if self.kind == "lstm":
            p["Wx"] = glorot(F, 4 * H)
            p["Wh"] = glorot(H, 4 * H)
            p["b"] = np.zeros(4 * H, dtype=np.float64)
            # cổng quên khởi tạo bias = 1 để nhớ lâu hơn lúc đầu
            p["b"][H : 2 * H] = 1.0
        else:
            p["Wz"] = glorot(F, H)
            p["Wr"] = glorot(F, H)
            p["Wn"] = glorot(F, H)
            p["Uz"] = glorot(H, H)
            p["Ur"] = glorot(H, H)
            p["Un"] = glorot(H, H)
            p["bz"] = np.zeros(H, dtype=np.float64)
            p["br"] = np.zeros(H, dtype=np.float64)
            p["bn"] = np.zeros(H, dtype=np.float64)
        p["Wo"] = rng.normal(0.0, 0.1, size=(H,)).astype(np.float64)
        p["bo"] = np.zeros(1, dtype=np.float64)
        return p

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def _forward(self, X: np.ndarray):
        B, T, _ = X.shape
        H = self.hidden
        p = self.params
        cache = []

        if self.kind == "lstm":
            h = np.zeros((B, H), dtype=np.float64)
            c = np.zeros((B, H), dtype=np.float64)
            for t in range(T):
                x = X[:, t, :]
                z = x @ p["Wx"].T + h @ p["Wh"].T + p["b"]
                i = _np_sigmoid(z[:, :H])
                f = _np_sigmoid(z[:, H : 2 * H])
                o = _np_sigmoid(z[:, 2 * H : 3 * H])
                g = np.tanh(z[:, 3 * H :])
                c_new = f * c + i * g
                tc = np.tanh(c_new)
                h_new = o * tc
                cache.append((x, h, c, i, f, o, g, tc))
                h, c = h_new, c_new
            logits = h @ p["Wo"] + p["bo"][0]
            return logits, cache, h

        # GRU
        h = np.zeros((B, H), dtype=np.float64)
        for t in range(T):
            x = X[:, t, :]
            z = _np_sigmoid(x @ p["Wz"].T + h @ p["Uz"].T + p["bz"])
            r = _np_sigmoid(x @ p["Wr"].T + h @ p["Ur"].T + p["br"])
            rh = r * h
            n = np.tanh(x @ p["Wn"].T + rh @ p["Un"].T + p["bn"])
            h_new = (1.0 - z) * n + z * h
            cache.append((x, h, z, r, n, rh, h_new))
            h = h_new
        logits = h @ p["Wo"] + p["bo"][0]
        return logits, cache, h

    # ------------------------------------------------------------------ #
    # Backward
    # ------------------------------------------------------------------ #
    def _backward(self, X: np.ndarray, cache, h_last: np.ndarray, dlogits: np.ndarray) -> dict[str, np.ndarray]:
        B, T, F = X.shape
        H = self.hidden
        p = self.params
        grads: dict[str, np.ndarray] = {
            "Wo": h_last.T @ dlogits,
            "bo": np.array([dlogits.sum()], dtype=np.float64),
        }
        dh = dlogits[:, None] @ p["Wo"][None, :]  # (B, H)

        if self.kind == "lstm":
            dWx = np.zeros_like(p["Wx"])
            dWh = np.zeros_like(p["Wh"])
            db = np.zeros_like(p["b"])
            dc = np.zeros((B, H), dtype=np.float64)
            for t in range(T - 1, -1, -1):
                x, h_prev, c_prev, i, f, o, g, tc = cache[t]
                do = dh * tc
                dc = dc + dh * o * (1.0 - tc * tc)
                df = dc * c_prev
                di = dc * g
                dg = dc * i
                dc_prev = dc * f
                dz = np.concatenate(
                    [
                        di * i * (1.0 - i),
                        df * f * (1.0 - f),
                        do * o * (1.0 - o),
                        dg * (1.0 - g * g),
                    ],
                    axis=1,
                )
                dWx += dz.T @ x
                dWh += dz.T @ h_prev
                db += dz.sum(axis=0)
                dh = dz @ p["Wh"]
                dc = dc_prev
            grads.update({"Wx": dWx, "Wh": dWh, "b": db})
            return grads

        # GRU
        dWz = np.zeros_like(p["Wz"])
        dWr = np.zeros_like(p["Wr"])
        dWn = np.zeros_like(p["Wn"])
        dUz = np.zeros_like(p["Uz"])
        dUr = np.zeros_like(p["Ur"])
        dUn = np.zeros_like(p["Un"])
        dbz = np.zeros_like(p["bz"])
        dbr = np.zeros_like(p["br"])
        dbn = np.zeros_like(p["bn"])

        for t in range(T - 1, -1, -1):
            x, h_prev, z, r, n, rh, h_new = cache[t]
            # h_new = (1 - z) * n + z * h_prev
            dn = dh * (1.0 - z)
            dz = dh * (h_prev - n)
            dh_prev = dh * z

            da = dn * (1.0 - n * n)
            dWn += da.T @ x
            dbn += da.sum(axis=0)
            dUn += da.T @ rh
            drh = da @ p["Un"]

            dr = drh * h_prev
            dh_prev += drh * r

            dz_pre = dz * z * (1.0 - z)
            dWz += dz_pre.T @ x
            dbz += dz_pre.sum(axis=0)
            dUz += dz_pre.T @ h_prev
            dh_prev += dz_pre @ p["Uz"]

            dr_pre = dr * r * (1.0 - r)
            dWr += dr_pre.T @ x
            dbr += dr_pre.sum(axis=0)
            dUr += dr_pre.T @ h_prev
            dh_prev += dr_pre @ p["Ur"]

            dh = dh_prev

        grads.update(
            {
                "Wz": dWz,
                "Wr": dWr,
                "Wn": dWn,
                "Uz": dUz,
                "Ur": dUr,
                "Un": dUn,
                "bz": dbz,
                "br": dbr,
                "bn": dbn,
            }
        )
        return grads

    # ------------------------------------------------------------------ #
    # Huấn luyện
    # ------------------------------------------------------------------ #
    def _standardize(self, X: np.ndarray) -> np.ndarray:
        if self.input_mean is None or self.input_std is None:
            return X
        return (X - self.input_mean) / (self.input_std + 1e-6)


    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = SEQ_EPOCHS,
        batch_size: int = SEQ_BATCH,
        lr: float = SEQ_LR,
        val_frac: float = 0.12,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> dict:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        N = X.shape[0]
        if N == 0:
            self.const_prob = 0.5
            return {"loss": None, "val_loss": None, "epochs_run": 0}

        # Toàn bộ 1 lớp => model hằng số (không bịa)
        uniq = np.unique(y)
        if uniq.size == 1:
            self.const_prob = float(uniq[0])
            self.input_mean = X.mean(axis=(0, 1))
            self.input_std = X.std(axis=(0, 1)) + 1e-6
            return {"loss": 0.0, "val_loss": 0.0, "epochs_run": 0, "constant": True}

        self.const_prob = None
        rng = np.random.default_rng(self.seed if seed is None else seed)
        self.params = self._init_params(rng)

        # Standardize using training statistics (chỉ fit trên train)
        self.input_mean = X.mean(axis=(0, 1))
        self.input_std = X.std(axis=(0, 1)) + 1e-6
        Xs = self._standardize(X)

        # split validation: lấy CUỐI chuỗi theo thời gian (không xáo trộn trước khi chia)
        n_val = int(round(N * val_frac)) if N >= 40 else 0
        if n_val > 0:
            X_tr, y_tr = Xs[:-n_val], y[:-n_val]
            X_val, y_val = Xs[-n_val:], y[-n_val:]
        else:
            X_tr, y_tr = Xs, y
            X_val, y_val = None, None

        opt = _Adam(self.params, lr=lr)
        best_val = float("inf")
        best_params = {k: v.copy() for k, v in self.params.items()}
        best_epoch = 0
        hist = []

        n_tr = X_tr.shape[0]
        bs = max(8, min(int(batch_size), n_tr))

        for ep in range(int(epochs)):
            perm = rng.permutation(n_tr)
            total_loss = 0.0
            total_cnt = 0
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                xb = X_tr[idx]
                yb = y_tr[idx]
                logits, cache, h_last = self._forward(xb)
                loss = float(np.mean(_softplus(logits) - yb * logits))
                p = _np_sigmoid(logits)
                dlogits = (p - yb) / float(xb.shape[0])
                grads = self._backward(xb, cache, h_last, dlogits)
                opt.step(self.params, grads)
                total_loss += loss * xb.shape[0]
                total_cnt += xb.shape[0]

            train_loss = total_loss / max(1, total_cnt)
            hist.append(train_loss)
            self.last_loss = train_loss

            if X_val is not None:
                val_logits, _, _ = self._forward(X_val)
                val_loss = float(np.mean(_softplus(val_logits) - y_val * val_logits))
                if val_loss < best_val - 1e-5:
                    best_val = val_loss
                    best_params = {k: v.copy() for k, v in self.params.items()}
                    best_epoch = ep + 1
            else:
                best_params = {k: v.copy() for k, v in self.params.items()}
                best_epoch = ep + 1

            if verbose and (ep % 5 == 0 or ep == epochs - 1):
                print(
                    f"[{self.kind.upper()}] epoch {ep + 1:3d}/{epochs} "
                    f"train_loss={train_loss:.4f}"
                    + (f" val_loss={best_val:.4f} (best@{best_epoch})" if X_val is not None else "")
                )

        self.params = best_params
        # Loss cuối trên toàn bộ train (xấp xỉ, dùng log)
        return {
            "loss": float(hist[-1]) if hist else None,
            "val_loss": float(best_val) if X_val is not None and best_val < float("inf") else None,
            "epochs_run": int(epochs),
            "best_epoch": int(best_epoch),
        }

    # ------------------------------------------------------------------ #
    # Dự đoán
    # ------------------------------------------------------------------ #
    def predict_proba(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        N = X.shape[0]
        if N == 0:
            return np.zeros((0,), dtype=np.float64)
        if self.const_prob is not None:
            return np.full((N,), float(self.const_prob), dtype=np.float64)
        if not self.params:
            return np.full((N,), 0.5, dtype=np.float64)

        Xs = self._standardize(X)
        out = np.zeros((N,), dtype=np.float64)
        for start in range(0, N, int(batch_size)):
            xb = Xs[start : start + int(batch_size)]
            logits, _, _ = self._forward(xb)
            out[start : start + xb.shape[0]] = _np_sigmoid(logits)
        return out


class SequenceModelWrapper:
    """Bọc SequenceNet với interface giống sklearn: fit(X_seq, y) / predict_proba(X_seq)."""

    def __init__(
        self,
        kind: str = "lstm",
        input_dim: int = 5,
        hidden: int = SEQ_HIDDEN,
        seq_len: int = SEQ_LEN,
        seed: int = 42,
        epochs: int = SEQ_EPOCHS,
        batch_size: int = SEQ_BATCH,
        lr: float = SEQ_LR,
    ):
        self.kind = kind
        self.name = kind
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.net: Optional[SequenceNet] = None
        self.const_prob: Optional[float] = None
        self.train_info: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "SequenceModelWrapper":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.shape[0] > 0 and np.unique(y).size == 1:
            self.const_prob = float(y[0])
            self.net = None
            self.train_info = {"constant": True}
            return self
        self.const_prob = None
        self.net = SequenceNet(
            kind=self.kind, input_dim=int(X.shape[2]), hidden=self.hidden, seed=self.seed
        )
        self.train_info = self.net.fit(
            X,
            y,
            epochs=kwargs.get("epochs", self.epochs),
            batch_size=kwargs.get("batch_size", self.batch_size),
            lr=kwargs.get("lr", self.lr),
            seed=kwargs.get("seed", self.seed),
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        if self.const_prob is not None:
            return np.full((X.shape[0],), float(self.const_prob), dtype=np.float64)
        if self.net is None:
            return np.full((X.shape[0],), 0.5, dtype=np.float64)
        return self.net.predict_proba(X)




# =========================================================================== #
# SECTION 5: EVALUATION (hdx-ultimate-ai/evaluation.py)
# =========================================================================== #
"""
evaluation.py
Đánh giá model: Accuracy, Precision, Recall, F1, Brier Score, Log-loss,
phân tích theo giai đoạn, theo mức độ tin cậy và calibration.
"""

import math
from typing import Iterable, Optional, Sequence

# [merged] import numpy as np -> handled by HAS_NUMPY header



# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y_true: Sequence[float], y_prob: Sequence[float], threshold: float = 0.5) -> dict:
    """y_true: 1 = TÀI, 0 = XỈU; y_prob: P(TÀI)."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    n = int(yt.size)
    if n == 0:
        return {
            "n": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "brier": None,
            "log_loss": None,
            "roc_auc": None,
            "confusion": None,
            "actual_tai_rate": None,
            "mean_prob_tai": None,
        }

    yp = np.clip(yp, 1e-9, 1 - 1e-9)
    pred = (yp >= threshold).astype(np.float64)

    tp = float(np.sum((pred == 1) & (yt == 1)))
    fp = float(np.sum((pred == 1) & (yt == 0)))
    tn = float(np.sum((pred == 0) & (yt == 0)))
    fn = float(np.sum((pred == 0) & (yt == 1)))

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    brier = float(np.mean((yp - yt) ** 2))
    log_loss = float(-np.mean(yt * np.log(yp) + (1 - yt) * np.log(1 - yp)))

    roc_auc: Optional[float] = None
    pos = yt == 1
    neg = yt == 0
    if pos.any() and neg.any():
        # rank-based AUC (Mann–Whitney), xử lý ties bằng average rank
        order = np.argsort(yp)
        ranks = np.empty(n, dtype=np.float64)
        sorted_p = yp[order]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sorted_p[j + 1] == sorted_p[i]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        n_pos = float(pos.sum())
        n_neg = float(neg.sum())
        roc_auc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    return {
        "n": n,
        "accuracy": round(float(accuracy), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "brier": round(float(brier), 6),
        "log_loss": round(float(log_loss), 6),
        "roc_auc": round(float(roc_auc), 6) if roc_auc is not None else None,
        "confusion": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "actual_tai_rate": round(float(yt.mean()), 6),
        "mean_prob_tai": round(float(yp.mean()), 6),
    }


def _calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> list[dict]:
    out = []
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        if b == bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": 0, "avg_prob": None, "actual_rate": None})
        else:
            out.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": cnt,
                    "avg_prob": round(float(y_prob[mask].mean()), 4),
                    "actual_rate": round(float(y_true[mask].mean()), 4),
                }
            )
    return out


def _period_metrics(y_true: np.ndarray, y_prob: np.ndarray, chunk: int = 100) -> list[dict]:
    out = []
    n = int(y_true.size)
    if n == 0:
        return out
    for start in range(0, n, max(1, chunk)):
        yt = y_true[start : start + chunk]
        yp = y_prob[start : start + chunk]
        if yt.size == 0:
            continue
        m = compute_metrics(yt, yp)
        out.append(
            {
                "from_index": start + 1,
                "to_index": start + int(yt.size),
                "n": int(yt.size),
                "accuracy": m["accuracy"],
                "brier": m["brier"],
                "f1": m["f1"],
            }
        )
    return out


# --------------------------------------------------------------------------- #
# Đánh giá dự đoán đã lưu (đối chiếu với kết quả thực tế)
# --------------------------------------------------------------------------- #
def evaluate_predictions(predictions: Iterable[dict]) -> dict:
    """predictions: list dict có 'predicted'/'prob_tai'/'actual'/'confidence'/'created_at'/'session_id'."""
    rows = [p for p in predictions if p.get("actual") in (RESULT_TAI, RESULT_XIU)]
    if not rows:
        return {
            "overall": compute_metrics([], []),
            "by_period": [],
            "by_confidence": {},
            "calibration": [],
            "recent": {"last_100": None, "last_500": None},
            "note": "Chưa có dự đoán nào được đối chiếu với kết quả thực tế.",
        }

    y_true = np.asarray([1.0 if r["actual"] == RESULT_TAI else 0.0 for r in rows], dtype=np.float64)
    y_prob = np.asarray([float(r.get("prob_tai", 0.5)) for r in rows], dtype=np.float64)

    overall = compute_metrics(y_true, y_prob)

    by_conf: dict[str, dict] = {}
    for level in ("CAO", "TRUNG BÌNH", "THẤP"):
        mask = np.asarray([str(r.get("confidence", "")).upper() == level for r in rows])
        if mask.any():
            by_conf[level] = compute_metrics(y_true[mask], y_prob[mask])

    result = {
        "overall": overall,
        "by_period": _period_metrics(y_true, y_prob, chunk=100),
        "by_confidence": by_conf,
        "calibration": _calibration_bins(y_true, y_prob, bins=10),
        "recent": {
            "last_100": compute_metrics(y_true[-100:], y_prob[-100:]) if y_true.size >= 1 else None,
            "last_500": compute_metrics(y_true[-500:], y_prob[-500:]) if y_true.size >= 1 else None,
        },
        "note": (
            "Accuracy/precision/recall/F1 tính cho lớp TÀI (ngưỡng 0.5). "
            "Brier càng nhỏ càng tốt; coin-flip = 0.25."
        ),
    }
    return result




# =========================================================================== #
# SECTION 6: ENSEMBLE & TABULAR MODELS (hdx-ultimate-ai/ensemble_model.py)
# =========================================================================== #
"""
ensemble_model.py
Xây dựng các model tabular + Ensemble Learning có trọng số.

Model tabular:
  - Logistic Regression (pipeline: StandardScaler + LogisticRegression)
  - Random Forest
  - Gradient Boosting (sklearn)
  - XGBoost
  - LightGBM
  - CatBoost

Model chuỗi (LSTM, GRU) nằm trong lstm_model.py và được ghép chung vào ensemble
tại training.py / prediction_engine.py.

Không có model nào tự tạo kết quả ngẫu nhiên: mọi xác suất đến từ predict_proba()
của model đã fit trên dữ liệu thật. Nếu một thư viện không có sẵn, model đó được
bỏ qua và ghi rõ trong metadata.
"""

import importlib
import importlib.util
from typing import Any, Optional

# [merged] import numpy as np -> handled by HAS_NUMPY header



# --------------------------------------------------------------------------- #
# Kiểm tra thư viện khả dụng
# --------------------------------------------------------------------------- #
def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available_model_names() -> list[str]:
    """Trả danh sách model tabular khả dụng thực tế trong môi trường hiện tại."""
    avail: list[str] = []
    if _has_module("sklearn"):
        for n in ("logistic", "random_forest", "gradient_boosting"):
            avail.append(n)
    if _has_module("xgboost"):
        avail.append("xgboost")
    if _has_module("lightgbm"):
        avail.append("lightgbm")
    if _has_module("catboost"):
        avail.append("catboost")
    return [n for n in TABULAR_MODEL_NAMES if n in avail]


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_estimator(name: str, seed: int = 42) -> Any:
    """Tạo estimator sklearn-compatible mới cho model `name`."""
    if name == "logistic":
        import inspect

        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        # sklearn >= 1.10 dùng alpha thay cho C (alpha = 1/C). Hỗ trợ cả hai chuẩn.
        params = inspect.signature(LogisticRegression.__init__).parameters
        if "alpha" in params:
            clf = LogisticRegression(alpha=2.0, max_iter=2000, solver="lbfgs")
        else:
            clf = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=seed,
        )

    if name == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            min_samples_leaf=15,
            random_state=seed,
        )

    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            min_child_weight=5.0,
            n_jobs=2,
            random_state=seed,
            tree_method="hist",
            eval_metric="logloss",
            verbosity=0,
        )

    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200,
            num_leaves=15,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=20,
            reg_lambda=1.0,
            n_jobs=2,
            random_state=seed,
            verbosity=-1,
        )

    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=200,
            depth=4,
            learning_rate=0.06,
            l2_leaf_reg=3.0,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
        )

    raise ValueError(f"Model không hỗ trợ: {name}")


# --------------------------------------------------------------------------- #
# Wrapper
# --------------------------------------------------------------------------- #
class TabularModel:
    """Bọc estimator với xử lý an toàn: 1 lớp, lỗi fit, NaN."""

    def __init__(self, name: str, seed: int = 42):
        self.name = name
        self.seed = int(seed)
        self.estimator: Any = None
        self.const_prob: Optional[float] = None
        self.error: Optional[str] = None
        self.fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularModel":
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        self.fitted = True
        if X.shape[0] == 0:
            self.const_prob = 0.5
            return self
        uniq = np.unique(y)
        if uniq.size < 2:
            self.const_prob = float(uniq[0]) if uniq.size == 1 else 0.5
            return self
        try:
            self.estimator = build_estimator(self.name, self.seed)
            self.estimator.fit(X, y.astype(int))
            self.const_prob = None
            self.error = None
        except Exception as exc:  # model lỗi => fallback hằng số, không crash
            self.estimator = None
            self.error = f"{exc.__class__.__name__}: {exc}"
            self.const_prob = float(y.mean())
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        if self.estimator is None:
            p = 0.5 if self.const_prob is None else self.const_prob
            return np.full((X.shape[0],), float(p), dtype=np.float64)
        try:
            proba = self.estimator.predict_proba(X)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return np.clip(proba[:, 1].astype(np.float64), 0.0, 1.0)
            if proba.ndim == 1:
                return np.clip(proba.astype(np.float64), 0.0, 1.0)
        except Exception:
            pass
        p = 0.5 if self.const_prob is None else self.const_prob
        return np.full((X.shape[0],), float(p), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Trọng số ensemble
# --------------------------------------------------------------------------- #
def compute_weights(losses: dict[str, Optional[float]], temperature: float = WEIGHT_TEMPERATURE) -> dict[str, float]:
    """Chuyển OOS loss (Brier/logloss, càng nhỏ càng tốt) -> trọng số mềm.

    weight_i ∝ exp(-(loss_i - min_loss) / temperature), có sàn MIN_MODEL_WEIGHT.
    Model thiếu loss (không đánh giá được) bị loại khỏi ensemble.
    """
    valid = {k: float(v) for k, v in losses.items() if v is not None and np.isfinite(float(v))}
    if not valid:
        return {}
    best = min(valid.values())
    raw = {k: float(np.exp(-(v - best) / max(temperature, 1e-6))) for k, v in valid.items()}
    total = sum(raw.values())
    weights = {k: v / total for k, v in raw.items()}
    # áp sàn & chuẩn hoá lại
    weights = {k: max(w, MIN_MODEL_WEIGHT) for k, w in weights.items()}
    total = sum(weights.values())
    return {k: w / total for k, w in weights.items()}


class EnsembleModel:
    """Ghép xác suất các model theo trọng số + đo mức đồng thuận."""

    def __init__(
        self,
        models: Optional[dict[str, Any]] = None,
        weights: Optional[dict[str, float]] = None,
        feature_names: Optional[list[str]] = None,
        version: str = "",
        metrics: Optional[dict] = None,
        unavailable: Optional[dict[str, str]] = None,
    ):
        self.models: dict[str, Any] = models or {}
        self.weights: dict[str, float] = weights or {}
        self.feature_names: list[str] = feature_names or []
        self.version: str = version
        self.metrics: dict = metrics or {}
        self.unavailable: dict[str, str] = unavailable or {}

    # ------------------------------------------------------------------ #
    def model_names(self) -> list[str]:
        return list(self.models.keys())

    def _weight_for(self, name: str) -> float:
        return float(self.weights.get(name, 0.0))

    def combine(self, member_probs: dict[str, np.ndarray], n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        """Trả (p_tai_ensemble, std giữa các model) cho từng hàng."""
        names = [n for n in member_probs if n in self.models]
        if not names:
            return np.full((n_rows,), 0.5, dtype=np.float64), np.zeros((n_rows,), dtype=np.float64)

        weights = np.asarray([max(self._weight_for(n), 1e-9) for n in names], dtype=np.float64)
        weights = weights / weights.sum()
        mat = np.vstack([np.asarray(member_probs[n], dtype=np.float64) for n in names])  # (M, N)
        p = np.average(mat, axis=0, weights=weights)
        disagreement = mat.std(axis=0)
        return np.clip(p, 1e-6, 1 - 1e-6), disagreement

    # ------------------------------------------------------------------ #
    def predict_proba(self, X_tabular: np.ndarray, X_sequence: Optional[np.ndarray] = None) -> dict[str, np.ndarray]:
        """Trả dict {tên model: mảng xác suất TÀI}."""
        n = X_tabular.shape[0] if X_tabular is not None else (X_sequence.shape[0] if X_sequence is not None else 0)
        out: dict[str, np.ndarray] = {}
        for name, model in self.models.items():
            if name in ("lstm", "gru"):
                if X_sequence is None or X_sequence.shape[0] == 0:
                    continue
                out[name] = np.clip(np.asarray(model.predict_proba(X_sequence), dtype=np.float64), 0.0, 1.0)
            else:
                if X_tabular is None or X_tabular.shape[0] == 0:
                    continue
                out[name] = np.clip(np.asarray(model.predict_proba(X_tabular), dtype=np.float64), 0.0, 1.0)
        return out

    def summary(self) -> dict:
        return {
            "version": self.version,
            "models": {n: {"weight": round(self._weight_for(n), 5), "type": n} for n in self.models},
            "unavailable": self.unavailable,
            "feature_count": len(self.feature_names),
            "metrics": self.metrics,
        }




# =========================================================================== #
# SECTION 7: WALK-FORWARD TRAINING (hdx-ultimate-ai/training.py)
# =========================================================================== #
"""
training.py
Huấn luyện Ensemble AI với walk-forward validation, chống data leakage,
tính trọng số model từ hiệu năng ngoài mẫu và lưu phiên bản model.

Luồng:
  1. Đọc lịch sử phiên (đã sắp xếp theo thời gian).
  2. Feature builder CHỈ dùng dữ liệu quá khứ cho mỗi mẫu.
  3. Walk-forward: mở rộng cửa sổ train, dự đoán phần kế tiếp (out-of-sample).
  4. Tính Brier/log-loss ngoài mẫu cho từng model -> trọng số ensemble.
  5. Fit lại toàn bộ model trên toàn bộ dữ liệu (final fit).
  6. Lưu bundle theo phiên bản + metrics; tự kích hoạt nếu tốt hơn (hoặc hơn kém <= tolerance).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

# [merged] import joblib -> handled by HAS_JOBLIB / pickle fallback header
# [merged] import numpy as np -> handled by HAS_NUMPY header


SEQUENCE_NAMES = ("lstm", "gru")


# --------------------------------------------------------------------------- #
# Model factory
# --------------------------------------------------------------------------- #
def make_model(name: str, seed: int = 42):
    if name in SEQUENCE_NAMES:
        return SequenceModelWrapper(
            kind=name,
            input_dim=5,
            hidden=SEQ_HIDDEN,
            seq_len=SEQ_LEN,
            seed=seed,
            epochs=SEQ_EPOCHS,
            batch_size=SEQ_BATCH,
            lr=SEQ_LR,
        )
    return TabularModel(name, seed=seed)


def fit_one_model(name: str, X_tr: np.ndarray, y_tr: np.ndarray, S_tr: Optional[np.ndarray], seed: int = 42):
    model = make_model(name, seed=seed)
    if name in SEQUENCE_NAMES:
        model.fit(S_tr, y_tr)
    else:
        model.fit(X_tr, y_tr)
    return model


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def build_dataset(history: HistoryManager, min_history: int = MIN_HISTORY_SESSIONS):
    """Trả (fb, X, y, idx, S, arrays) từ lịch sử trong DB."""
    sessions = history.get_sessions()
    results, totals, has_dice = history.to_arrays(sessions)
    fb = FeatureBuilder(windows=FEATURE_WINDOWS, seq_len=SEQ_LEN)
    X, y, idx = fb.build_training_matrix(results, totals, has_dice, min_history=min_history)
    S = fb.build_sequences(results, totals, has_dice, target_indices=idx)
    return fb, X, y, idx, S, (results, totals, has_dice), sessions


# --------------------------------------------------------------------------- #
# Walk-forward validation
# --------------------------------------------------------------------------- #
def walk_forward_predictions(
    X: np.ndarray,
    y: np.ndarray,
    S: np.ndarray,
    model_names: list[str],
    folds: int = WF_FOLDS,
    min_train: int = WF_MIN_TRAIN,
    step: int = WF_STEP,
    seed: int = 42,
    verbose: bool = False,
) -> tuple[dict[str, np.ndarray], list[tuple[int, int]]]:
    """Trả (oof_probs, fold_ranges). oof_probs[name][i] = P(TÀI) ngoài mẫu cho mẫu i."""
    m = int(y.size)
    oof = {name: np.full(m, np.nan, dtype=np.float64) for name in model_names}
    fold_ranges: list[tuple[int, int]] = []
    if m == 0:
        return oof, fold_ranges

    mt = min(int(min_train), max(20, int(m * 0.5)))
    step = max(1, int(step))
    starts = list(range(mt, m, step))
    if not starts:
        return oof, fold_ranges
    if len(starts) > folds:
        pick = np.linspace(0, len(starts) - 1, folds).round().astype(int)
        starts = sorted({starts[i] for i in pick})

    for s in starts:
        e = min(m, s + step)
        y_tr = y[:s]
        if np.unique(y_tr).size < 2:
            continue
        fold_ranges.append((int(s), int(e)))
        if verbose:
            print(f"[WF] train 0:{s} -> test {s}:{e}")
        for name in model_names:
            try:
                model = fit_one_model(name, X[:s], y_tr, S[:s], seed=seed)
                if name in SEQUENCE_NAMES:
                    p = model.predict_proba(S[s:e])
                else:
                    p = model.predict_proba(X[s:e])
                oof[name][s:e] = np.asarray(p, dtype=np.float64)
            except Exception as exc:  # model lỗi -> bỏ trống fold này với model đó
                if verbose:
                    print(f"[WF] {name} lỗi fold {s}:{e}: {exc}")
    return oof, fold_ranges


def _per_model_metrics(oof: dict[str, np.ndarray], y: np.ndarray) -> dict[str, Optional[dict]]:
    out: dict[str, Optional[dict]] = {}
    for name, p in oof.items():
        mask = np.isfinite(p)
        if int(mask.sum()) < 5:
            out[name] = None
            continue
        out[name] = compute_metrics(y[mask], p[mask])
    return out


def _ensemble_oof(oof: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Ghép OOF có trọng số; hàng nào thiếu model thì renormalize theo model có mặt."""
    m = next(iter(oof.values())).size
    num = np.zeros(m, dtype=np.float64)
    den = np.zeros(m, dtype=np.float64)
    for name, p in oof.items():
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        valid = np.isfinite(p)
        num[valid] += w * p[valid]
        den[valid] += w
    out = np.full(m, np.nan, dtype=np.float64)
    mask = den > 0
    out[mask] = num[mask] / den[mask]
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_model(
    history: HistoryManager,
    model_dir: Path | str = MODEL_DIR,
    seed: int = 42,
    verbose: bool = True,
    force_activate: bool = False,
) -> dict:
    """Train toàn bộ ensemble, lưu version mới, trả dict kết quả."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    n_sessions = history.count_sessions()
    min_needed = MIN_HISTORY_SESSIONS + 30
    if n_sessions < min_needed:
        raise ValueError(
            f"Cần ít nhất {min_needed} phiên lịch sử để train (hiện có {n_sessions}). "
            "Hãy import thêm dữ liệu."
        )

    t0 = time.time()
    fb, X, y, idx, S, _, _ = build_dataset(history)
    m = int(y.size)
    if m < 20:
        raise ValueError(f"Không đủ mẫu huấn luyện sau feature engineering (m={m}).")

    names = list(available_model_names()) + list(SEQUENCE_NAMES)
    if verbose:
        print(f"[train] sessions={n_sessions} rows={m} features={X.shape[1]} models={names}")

    # ----- 1) Walk-forward out-of-sample -----
    oof, fold_ranges = walk_forward_predictions(
        X, y, S, names, folds=WF_FOLDS, min_train=WF_MIN_TRAIN, step=WF_STEP, seed=seed, verbose=verbose
    )
    per_model = _per_model_metrics(oof, y)

    losses: dict[str, Optional[float]] = {}
    for name in names:
        mm = per_model.get(name)
        losses[name] = mm["brier"] if mm else None

    weights = compute_weights(losses)
    if not weights:  # không model nào đánh giá được -> trọng số đều
        weights = {n: 1.0 / len(names) for n in names}

    ens_oof = _ensemble_oof(oof, weights)
    valid_mask = np.isfinite(ens_oof)
    ens_metrics = compute_metrics(y[valid_mask], ens_oof[valid_mask]) if valid_mask.any() else compute_metrics([], [])

    if verbose:
        for n in names:
            mm = per_model.get(n)
            print(
                f"  - {n:18s} w={weights.get(n, 0.0):.3f} "
                + (f"brier={mm['brier']:.4f} acc={mm['accuracy']:.4f}" if mm else "OOS=n/a")
            )
        print(f"  => ENSEMBLE brier={ens_metrics.get('brier')} acc={ens_metrics.get('accuracy')}")

    # ----- 2) Final fit trên toàn bộ dữ liệu -----
    models = {}
    unavailable: dict[str, str] = {}
    final_weights: dict[str, float] = {}
    for name in names:
        try:
            model = fit_one_model(name, X, y, S, seed=seed)
            models[name] = model
            final_weights[name] = float(weights.get(name, 0.0))
        except Exception as exc:
            unavailable[name] = f"{exc.__class__.__name__}: {exc}"
            if verbose:
                print(f"[train] final fit lỗi {name}: {exc}")

    if not models:
        raise RuntimeError("Không model nào fit thành công.")

    # Chuẩn hoá trọng số chỉ trên các model có mặt
    total_w = sum(final_weights.values())
    if total_w <= 0:
        final_weights = {n: 1.0 / len(models) for n in models}
    else:
        final_weights = {n: w / total_w for n, w in final_weights.items() if n in models}

    # ----- 3) Version + metrics -----
    version = time.strftime("v%Y%m%d_%H%M%S", time.gmtime())
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metrics = {
        "version": version,
        "trained_at": created_at,
        "history_sessions": int(n_sessions),
        "train_rows": int(m),
        "feature_count": int(X.shape[1]),
        "sequence_len": int(SEQ_LEN),
        "walk_forward": {
            "folds": [{"train_end": int(s), "test_end": int(e)} for s, e in fold_ranges],
            "n_eval": int(valid_mask.sum()),
            "ensemble": ens_metrics,
            "models": {
                n: {
                    "metrics": per_model.get(n),
                    "weight": round(final_weights.get(n, 0.0), 5),
                }
                for n in names
            },
        },
        "unavailable": unavailable,
        "train_seconds": round(time.time() - t0, 2),
        "note": (
            "Metrics in 'walk_forward' là ngoài mẫu (out-of-sample) theo thời gian, "
            "không dùng dữ liệu tương lai. Accuracy ~0.5 nghĩa là model không có lợi thế so với đoán ngẫu nhiên."
        ),
    }

    ensemble = EnsembleModel(
        models=models,
        weights=final_weights,
        feature_names=fb.feature_names(),
        version=version,
        metrics=metrics,
        unavailable=unavailable,
    )

    bundle = {
        "version": version,
        "created_at": created_at,
        "ensemble": ensemble,
        "feature_names": fb.feature_names(),
        "windows": list(FEATURE_WINDOWS),
        "seq_len": int(SEQ_LEN),
        "seq_input_dim": 5,
        "metrics": metrics,
        "trained_rows": int(m),
        "history_sessions": int(n_sessions),
    }

    version_dir = model_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = version_dir / "bundle.joblib"
    _save_joblib_or_pickle(bundle, bundle_path)

    # ----- 4) Quyết định kích hoạt -----
    prev = history.get_active_model()
    activate = bool(force_activate) or prev is None
    if not activate and prev is not None:
        old_metrics = (prev.get("metrics") or {}).get("walk_forward", {}).get("ensemble", {})
        old_brier = old_metrics.get("brier")
        new_brier = ens_metrics.get("brier")
        if old_brier is None or new_brier is None:
            activate = True
        elif float(new_brier) <= float(old_brier) * (1.0 + ACTIVATE_BRIER_TOLERANCE):
            activate = True

    if activate:
        history.save_model_version(version, str(bundle_path), metrics, activate=True)
    else:
        history.save_model_version(version, str(bundle_path), metrics, activate=False)

    history.set_meta("last_train_session_count", int(n_sessions))
    history.set_meta("last_train_time", created_at)

    result = {
        "version": version,
        "bundle_path": str(bundle_path),
        "activated": bool(activate),
        "metrics": metrics,
        "weights": final_weights,
        "unavailable": unavailable,
        "train_seconds": round(time.time() - t0, 2),
    }
    if verbose:
        print(f"[train] xong {version} | activated={activate} | {result['train_seconds']}s -> {bundle_path}")
    return result


def load_bundle(bundle_path: str | Path) -> dict:
    return _load_joblib_or_pickle(bundle_path)


# --------------------------------------------------------------------------- #
# CLI: python training.py --json history.json  |  python training.py
# --------------------------------------------------------------------------- #
def _training_cli() -> None:
    parser = argparse.ArgumentParser(description="HDX ULTIMATE AI – train model")
    parser.add_argument("--json", help="Đường dẫn file JSON lịch sử để import trước khi train (list các phiên)")
    parser.add_argument("--force-activate", action="store_true")
    parser.add_argument("--db", default=None, help="Đường dẫn DB SQLite (mặc định theo config)")
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()

    if args.db:
        history = HistoryManager(args.db)
    else:
        history = HistoryManager()
    if args.json:
        data = json.loads(Path(args.json).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("sessions") or data.get("data") or data.get("history") or []
        added = history.add_many(data)
        print(f"[import] đã thêm {added} phiên mới (tổng {history.count_sessions()})")

    res = train_model(
        history,
        model_dir=args.model_dir or MODEL_DIR,
        force_activate=args.force_activate,
        verbose=True,
    )
    print(json.dumps({"version": res["version"], "activated": res["activated"], "brier": res["metrics"]["walk_forward"]["ensemble"].get("brier")}, ensure_ascii=False))


# [merged] training CLI preserved as _training_cli(); unified CLI is at bottom of algo.py




# =========================================================================== #
# SECTION 8: PREDICTION ENGINE (hdx-ultimate-ai/prediction_engine.py)
# =========================================================================== #
"""
prediction_engine.py
Bộ máy dự đoán: nạp model ensemble đang active, tạo feature từ lịch sử thật,
tổng hợp xác suất có trọng số, đánh giá độ tin cậy và trả JSON đúng chuẩn API.

Trạng thái:
  - "OK"             : đủ dữ liệu, model dự đoán bình thường
  - "NO_DATA"        : chưa đủ lịch sử / chưa có model -> KHÔNG bịa dự đoán
  - "LOW_CONFIDENCE" : xác suất sát 50/50 hoặc model bất đồng lớn
"""

import json
import math
import threading
import time
from pathlib import Path
from typing import Optional

# [merged] import numpy as np -> handled by HAS_NUMPY header



# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _binary_stats(results: np.ndarray) -> dict:
    n = int(results.size)
    if n == 0:
        return {"n": 0, "tai_rate": None, "xiu_rate": None}
    tai = float(results.mean())
    return {"n": n, "tai_rate": tai, "xiu_rate": 1.0 - tai}


def _streak_of(results: np.ndarray) -> int:
    if results.size == 0:
        return 0
    last = results[-1]
    k = 1
    for j in range(results.size - 2, -1, -1):
        if results[j] == last:
            k += 1
        else:
            break
    return k if last == 1 else -k


def _transition_rate(results: np.ndarray) -> tuple[float, float]:
    if results.size < 2:
        return 0.5, 0.5
    prev, nxt = results[:-1], results[1:]
    m_t = prev == 1
    m_x = prev == 0
    tx = float(nxt[m_t].mean()) if m_t.any() else 0.5
    xt = float(nxt[m_x].mean()) if m_x.any() else 0.5
    return tx, xt


# --------------------------------------------------------------------------- #
# PredictionEngine
# --------------------------------------------------------------------------- #
class PredictionEngine:
    def __init__(self, history: HistoryManager, model_dir: Path | str = MODEL_DIR):
        self.history = history
        self.model_dir = Path(model_dir)
        self.bundle: Optional[dict] = None
        self.version: str = ""
        self._train_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._cache: dict[str, tuple[float, dict]] = {}
        self._retrain_thread: Optional[threading.Thread] = None
        self.last_error: Optional[str] = None
        self._try_load_active()

    # ------------------------------------------------------------------ #
    # Model loading / training
    # ------------------------------------------------------------------ #
    def _try_load_active(self) -> bool:
        active = self.history.get_active_model()
        if active and active.get("path") and Path(active["path"]).exists():
            try:
                bundle = load_bundle(active["path"])
                with self._state_lock:
                    self.bundle = bundle
                    self.version = str(bundle.get("version", active["version"]))
                    self._cache.clear()
                self.last_error = None
                return True
            except Exception as exc:
                self.last_error = f"load_failed: {exc.__class__.__name__}: {exc}"
        return False

    def ensure_model(self, allow_train: bool = True) -> bool:
        """Đảm bảo bundle khớp với model active trong DB; nếu chưa có thì train."""
        active = self.history.get_active_model()
        active_version = str(active["version"]) if active else ""
        if self.bundle is None or active_version != self.version:
            if not self._try_load_active() and allow_train:
                n = self.history.count_sessions()
                if n >= MIN_HISTORY_SESSIONS + 30:
                    try:
                        self.train(force_activate=True, verbose=False)
                        return self.bundle is not None
                    except Exception as exc:
                        self.last_error = f"train_failed: {exc.__class__.__name__}: {exc}"
                        return False
                return False
        return self.bundle is not None

    def train(self, force_activate: bool = False, verbose: bool = False) -> dict:
        with self._train_lock:
            result = train_model(
                self.history,
                model_dir=self.model_dir,
                force_activate=force_activate,
                verbose=verbose,
            )
            # nạp lại đúng model đang active (có thể là model mới hoặc model cũ tốt hơn)
            self.bundle = None
            self.version = ""
            self._try_load_active()
            with self._state_lock:
                self._cache.clear()
            return result

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, use_cache: bool = True) -> dict:
        if not self.ensure_model():
            return self._no_data_response()

        sessions = self.history.get_sessions(limit=MAX_LOOKBACK_SESSIONS)
        n = len(sessions)
        last = sessions[-1] if n else None
        next_id = int(last.session_id) + 1 if last else 1

        if n < MIN_HISTORY_SESSIONS:
            return self._no_data_response(sessions)

        bundle = self.bundle
        assert bundle is not None

        cache_key = f"{self.version}:{last.session_id if last else 0}:{n}"
        if use_cache:
            with self._state_lock:
                hit = self._cache.get(cache_key)
                if hit and (time.time() - hit[0]) < CACHE_TTL_SECONDS:
                    return hit[1]

        results, totals, has_dice = self.history.to_arrays(sessions)
        fb = FeatureBuilder(windows=bundle.get("windows"), seq_len=bundle.get("seq_len"))
        expected = len(bundle.get("feature_names") or [])
        X = fb.build_latest(results, totals, has_dice).reshape(1, -1)
        S = fb.build_latest_sequence(results, totals, has_dice)
        if expected and X.shape[1] != expected:
            # Không khớp số feature -> không thể dự đoán an toàn
            self.last_error = f"feature_mismatch: {X.shape[1]} != {expected}"
            return self._no_data_response(sessions, reason="feature_mismatch")

        ensemble = bundle["ensemble"]
        member_probs = ensemble.predict_proba(X, S)
        if not member_probs:
            return self._no_data_response(sessions, reason="no_member_models")

        p_arr, disagreement_arr = ensemble.combine(member_probs, 1)
        p_tai = float(np.clip(p_arr[0], 1e-6, 1 - 1e-6))
        p_xiu = 1.0 - p_tai
        disagreement = float(disagreement_arr[0])
        p_max = max(p_tai, p_xiu)

        # --- độ tin cậy ---
        oos = (ensemble.metrics or {}).get("walk_forward", {}).get("ensemble", {}) or {}
        oos_brier = oos.get("brier")
        oos_acc = oos.get("accuracy")

        confidence = "THẤP"
        status = "LOW_CONFIDENCE"
        if p_max >= CONFIDENCE_HIGH:
            confidence = "CAO"
            status = "OK"
        elif p_max >= CONFIDENCE_MEDIUM:
            confidence = "TRUNG BÌNH"
            status = "OK"

        if disagreement > ENSEMBLE_DISAGREEMENT_MAX:
            confidence = "THẤP"
            status = "LOW_CONFIDENCE"

        # Nếu model ngoài mẫu không có lợi thế (brier >= coin-flip) -> không được tự tin
        if oos_brier is not None and float(oos_brier) >= COIN_FLIP_BRIER:
            confidence = "THẤP"
            if p_max < CONFIDENCE_HIGH:
                status = "LOW_CONFIDENCE"

        # Không đủ dữ liệu cho model vừa train -> hạ độ tin cậy
        train_rows = int(bundle.get("trained_rows") or 0)
        if train_rows < 200 and confidence == "CAO":
            confidence = "TRUNG BÌNH"

        predicted = RESULT_TAI if p_tai >= 0.5 else RESULT_XIU
        if status == "LOW_CONFIDENCE" and confidence == "THẤP" and p_max < 0.5:
            # vẫn dự đoán theo xác suất, nhưng ghi rõ trạng thái
            pass

        analysis = self._build_analysis(
            sessions=sessions,
            results=results,
            totals=totals,
            p_tai=p_tai,
            p_xiu=p_xiu,
            disagreement=disagreement,
            oos_brier=oos_brier,
            oos_acc=oos_acc,
            oos_n=oos.get("n"),
            member_probs=member_probs,
            confidence=confidence,
        )

        payload = {
            "phien": str(next_id),
            "du_doan": predicted,
            "xac_suat_tai": round(p_tai * 100.0, 2),
            "xac_suat_xiu": round(p_xiu * 100.0, 2),
            "do_tin_cay": confidence,
            "model": MODEL_NAME,
            "phan_tich": analysis,
            # --- thông tin chẩn đoán (giữ nguyên format chuẩn ở trên) ---
            "trang_thai": status,
            "model_version": self.version,
            "so_phien_lich_su": n,
            "phien_gan_nhat": int(last.session_id) if last else None,
            "xac_suat_theo_model": {k: round(float(v[0]) * 100.0, 2) for k, v in member_probs.items()},
            "do_lech_model": round(disagreement * 100.0, 2),
            "trong_so_model": {k: round(float(w), 4) for k, w in ensemble.weights.items()},
            "thoi_diem": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        # --- lưu dự đoán để đối chiếu sau ---
        existing = self.history.get_prediction_for_session(next_id)
        if existing is None:
            self.history.record_prediction(
                session_id=next_id,
                predicted=predicted,
                prob_tai=p_tai,
                prob_xiu=p_xiu,
                confidence=confidence,
                status=status,
                model=MODEL_NAME,
                model_version=self.version,
                detail={
                    "phan_tich": analysis,
                    "member_probs": {k: round(float(v[0]), 6) for k, v in member_probs.items()},
                    "disagreement": round(disagreement, 6),
                    "weights": ensemble.weights,
                },
            )

        with self._state_lock:
            self._cache[cache_key] = (time.time(), payload)
        return payload

    # ------------------------------------------------------------------ #
    # No-data response
    # ------------------------------------------------------------------ #
    def _no_data_response(self, sessions: Optional[list] = None, reason: str = "insufficient_data") -> dict:
        if sessions is None:
            sessions = self.history.get_sessions(limit=MAX_LOOKBACK_SESSIONS)
        n = len(sessions)
        last = sessions[-1] if n else None
        next_id = int(last.session_id) + 1 if last else 1
        need = MIN_HISTORY_SESSIONS + 30
        return {
            "phien": str(next_id),
            "du_doan": "NO_DATA",
            "xac_suat_tai": None,
            "xac_suat_xiu": None,
            "do_tin_cay": "NONE",
            "model": MODEL_NAME,
            "trang_thai": "NO_DATA",
            "phan_tich": {
                "xu_huong": "Không đủ dữ liệu để phân tích xu hướng.",
                "tan_freq": "Không đủ dữ liệu để tính tần suất.",
                "lich_su": f"Hiện có {n} phiên; cần tối thiểu {need} phiên (và model đã huấn luyện) để dự đoán.",
                "muc_do_bat_dinh": "Không thể đánh giá độ bất định khi chưa đủ dữ liệu.",
            },
            "so_phien_lich_su": n,
            "phien_gan_nhat": int(last.session_id) if last else None,
            "ly_do": reason,
        }

    # ------------------------------------------------------------------ #
    # Analysis text (tiếng Việt, dựa trên số liệu thật)
    # ------------------------------------------------------------------ #
    def _build_analysis(
        self,
        sessions: list[SessionRecord],
        results: np.ndarray,
        totals: np.ndarray,
        p_tai: float,
        p_xiu: float,
        disagreement: float,
        oos_brier,
        oos_acc,
        oos_n,
        member_probs: dict,
        confidence: str,
    ) -> dict:
        n = int(results.size)
        last_result = RESULT_TAI if results[-1] >= 0.5 else RESULT_XIU
        streak_signed = _streak_of(results)
        streak_len = abs(streak_signed)
        streak_name = RESULT_TAI if streak_signed > 0 else RESULT_XIU

        r20 = float(results[-20:].mean())
        r50 = float(results[-50:].mean())
        r100 = float(results[-100:].mean()) if n >= 100 else float(results.mean())
        tx, xt = _transition_rate(results[-50:])
        tx50 = _transition_rate(results)

        if r20 > 0.56:
            trend = "nghiêng TÀI"
        elif r20 < 0.44:
            trend = "nghiêng XỈU"
        else:
            trend = "cân bằng"

        xu_huong = (
            f"Chuỗi hiện tại: {streak_len} phiên {streak_name} liên tiếp (phiên gần nhất: {last_result}). "
            f"Tỷ lệ TÀI 20 phiên gần nhất: {r20 * 100:.1f}% → xu hướng {trend}."
        )

        tan_freq = (
            f"Tần suất 50 phiên: TÀI {r50 * 100:.1f}% / XỈU {(1 - r50) * 100:.1f}%; "
            f"100 phiên: TÀI {r100 * 100:.1f}% / XỈU {(1 - r100) * 100:.1f}%. "
            f"Xác suất chuyển đổi 50 phiên: TÀI→TÀI {tx * 100:.1f}%, XỈU→TÀI {xt * 100:.1f}%."
        )

        hist_parts = [f"Đã phân tích {n} phiên lịch sử thật (TÀI {results.mean() * 100:.1f}% / XỈU {(1 - results.mean()) * 100:.1f}%)"]
        if oos_brier is not None:
            hist_parts.append(f"đánh giá walk-forward ngoài mẫu: accuracy {float(oos_acc) * 100:.1f}%, Brier {float(oos_brier):.4f} (n={oos_n})")
        if oos_brier is not None and float(oos_brier) >= COIN_FLIP_BRIER:
            hist_parts.append("mô hình chưa cho thấy lợi thế rõ rệt so với đoán ngẫu nhiên (Brier ≥ 0.25)")
        lich_su = "; ".join(hist_parts) + "."

        margin = abs(p_tai - p_xiu) * 100.0
        member_vals = [float(v[0]) for v in member_probs.values()]
        m_min = min(member_vals) * 100.0 if member_vals else 50.0
        m_max = max(member_vals) * 100.0 if member_vals else 50.0
        if confidence == "CAO":
            unc_level = "THẤP"
        elif confidence == "TRUNG BÌNH":
            unc_level = "VỪA"
        else:
            unc_level = "CAO"
        muc_do_bat_dinh = (
            f"Độ bất định {unc_level}: xác suất TÀI {p_tai * 100:.1f}% vs XỈU {p_xiu * 100:.1f}% "
            f"(cách 50/50 {abs(p_tai - 0.5) * 100:.1f} điểm; lệch TÀI–XỈU {margin:.1f} điểm). "
            f"{len(member_probs)} model thành viên cho xác suất TÀI trong khoảng {m_min:.1f}%–{m_max:.1f}%, "
            f"độ lệch chuẩn {disagreement * 100:.2f} điểm."
        )
        return {
            "xu_huong": xu_huong,
            "tan_freq": tan_freq,
            "lich_su": lich_su,
            "muc_do_bat_dinh": muc_do_bat_dinh,
        }

    # ------------------------------------------------------------------ #
    # Data ingestion
    # ------------------------------------------------------------------ #
    def record_result(self, obj: dict | SessionRecord) -> dict:
        """Thêm 1 kết quả phiên mới; tự đối chiếu dự đoán trước đó & kích hoạt retrain nếu cần."""
        rec = obj if isinstance(obj, SessionRecord) else normalize_record(obj)
        if rec is None:
            return {"added": False, "error": "invalid_record"}

        added = self.history.add_session(rec)
        pred = self.history.get_prediction_for_session(rec.session_id)
        evaluated = None
        if pred is not None:
            actual = rec.result
            evaluated = {
                "session_id": rec.session_id,
                "du_doan": pred["predicted"],
                "ket_qua_thuc": actual,
                "dung": bool(pred["predicted"] == actual),
                "xac_suat_tai": pred["prob_tai"],
                "do_tin_cay": pred["confidence"],
            }
        out = {
            "added": bool(added),
            "session": {
                "session_id": rec.session_id,
                "result_raw": rec.result_raw,
                "total": rec.total,
                "result": rec.result,
            },
            "prediction_evaluated": evaluated,
            "sessions_total": self.history.count_sessions(),
        }
        if evaluated and evaluated["dung"]:
            out["thong_bao"] = f"Dự đoán {evaluated['du_doan']} ĐÚNG cho phiên {rec.session_id}."
        elif evaluated:
            out["thong_bao"] = f"Dự đoán {evaluated['du_doan']} SAI cho phiên {rec.session_id} (thực tế {evaluated['ket_qua_thuc']})."

        if added:
            self._maybe_auto_retrain()
        return out

    def import_sessions(self, items: list) -> dict:
        received = len(items) if isinstance(items, list) else 0
        added = 0
        invalid = 0
        for it in items if isinstance(items, list) else []:
            rec = normalize_record(it) if isinstance(it, dict) else (it if isinstance(it, SessionRecord) else None)
            if rec is None:
                invalid += 1
                continue
            if self.history.add_session(rec):
                added += 1
        total = self.history.count_sessions()
        with self._state_lock:
            self._cache.clear()
        if added:
            self._maybe_auto_retrain()
        return {"received": received, "added": added, "skipped_existing": max(0, received - added - invalid), "invalid": invalid, "sessions_total": total}

    def _maybe_auto_retrain(self) -> None:
        """Retrain nền khi đủ số phiên mới (không train lại theo từng request)."""

        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            return
        last_train_size = self.history.get_meta("last_train_session_count", 0) or 0
        n = self.history.count_sessions()
        if n - int(last_train_size) < RETRAIN_EVERY_NEW:
            return

        def _worker():
            try:
                self.train(force_activate=False, verbose=False)
            except Exception as exc:
                self.last_error = f"auto_retrain_failed: {exc.__class__.__name__}: {exc}"

        t = threading.Thread(target=_worker, name="hdx-auto-retrain", daemon=True)
        self._retrain_thread = t
        t.start()

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #
    def status(self) -> dict:
        active = self.history.get_active_model()
        return {
            "sessions": self.history.count_sessions(),
            "last_session_id": (self.history.last_session().session_id if self.history.last_session() else None),
            "model_loaded": self.bundle is not None,
            "model_version": self.version,
            "active_version_db": active["version"] if active else None,
            "min_history_required": MIN_HISTORY_SESSIONS,
            "min_train_required": MIN_HISTORY_SESSIONS + 30,
            "last_train_session_count": self.history.get_meta("last_train_session_count", 0),
            "available_models": [k for k in (self.bundle["ensemble"].models if self.bundle else {})],
            "last_error": self.last_error,
        }




# =========================================================================== #
# SECTION 10: LC79 ORIGINAL AI (35 CORES + 13 HEURISTIC METHODS) – FULL
# =========================================================================== #
MAX_HISTORY_VIP = int(os.environ.get("HDX_MAX_HISTORY_VIP", "500"))
MIN_TRAIN_VIP = int(os.environ.get("HDX_MIN_TRAIN_VIP", "10"))

GLOBAL_LOCK = threading.RLock()
GLOBAL_HISTORY: list[str] = []
GLOBAL_DICES: list[Optional[tuple[int, int, int]]] = []
GLOBAL_TOTALS: list[Optional[int]] = []
GLOBAL_SESSIONS: list[Optional[int]] = []
SEEN_SESSIONS: set = set()
GLOBAL_AI_STATS = {"correct": 0, "total": 0}
AI_WEIGHTS: dict[str, float] = {f"core_{i:02d}": 1.0 for i in range(1, 36)}
METHOD_WEIGHTS: dict[str, float] = {
    "markov": 2.0,
    "streak": 1.8,
    "ngram2": 1.5,
    "ngram3": 2.2,
    "ngram4": 1.8,
    "freq5": 1.0,
    "freq8": 1.5,
    "freq12": 1.8,
    "freq20": 2.0,
    "momentum": 1.6,
    "alternating": 2.5,
    "rsi": 1.4,
    "bollinger": 1.6,
}
PRED_LOCK = threading.Lock()
PREDICTION_CACHE: dict = {}


def normalize_tx_label(val: Optional[str]) -> Optional[str]:
    """Chuẩn hoá nhãn về 'TAI' hoặc 'XIU' (không dấu) để đồng bộ LC79 & HDX."""
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ("TAI", "TÀI", "T", "1"):
        return "TAI"
    if s in ("XIU", "XỈU", "X", "0"):
        return "XIU"
    return None


def to_vi_label(val: Optional[str]) -> Optional[str]:
    """Chuẩn hoá nhãn về 'TÀI' hoặc 'XỈU' (có dấu)."""
    n = normalize_tx_label(val)
    if n == "TAI":
        return RESULT_TAI
    if n == "XIU":
        return RESULT_XIU
    return None


def flip_tx(val: str) -> str:
    return "XIU" if val == "TAI" else "TAI"


def _markov(hist):
    if len(hist) < 6:
        return None
    last = hist[-1]
    trans = {"TAI": {"TAI": 0, "XIU": 0}, "XIU": {"TAI": 0, "XIU": 0}}
    for i in range(len(hist) - 1):
        trans[hist[i]][hist[i + 1]] += 1
    t = trans[last]
    total = t["TAI"] + t["XIU"]
    if total < 3:
        return None
    if t["TAI"] > t["XIU"]:
        return ("TAI", t["TAI"] / total)
    if t["XIU"] > t["TAI"]:
        return ("XIU", t["XIU"] / total)
    return None


def _streak(hist):
    if len(hist) < 3:
        return None
    last = hist[-1]
    cnt = 0
    for v in reversed(hist):
        if v == last:
            cnt += 1
        else:
            break
    if cnt >= 3:
        return ("XIU" if last == "TAI" else "TAI", min(cnt / 5.0, 0.9))
    if cnt == 2:
        return (last, 0.55)
    if cnt == 1:
        return (last, 0.45)
    return None


def _ngram(hist, n):
    if len(hist) < n + 3:
        return None
    pattern = tuple(hist[-n:])
    matches = []
    for i in range(len(hist) - n):
        if tuple(hist[i : i + n]) == pattern and i + n < len(hist):
            matches.append(hist[i + n])
    if len(matches) < 2:
        return None
    tai = matches.count("TAI")
    xiu = matches.count("XIU")
    if tai > xiu:
        return ("TAI", tai / len(matches))
    if xiu > tai:
        return ("XIU", xiu / len(matches))
    return None


def _freq(hist, w):
    if len(hist) < w:
        return None
    seg = hist[-w:]
    tai = seg.count("TAI")
    xiu = w - tai
    if tai == xiu:
        return None
    if tai > xiu * 1.4:
        return ("XIU", tai / w)
    if xiu > tai * 1.4:
        return ("TAI", xiu / w)
    return None


def _momentum(hist):
    if len(hist) < 5:
        return None
    scores = [1 if v == "TAI" else -1 for v in hist[-5:]]
    weights = [1, 1.3, 1.6, 2, 2.5]
    m = sum(s * w for s, w in zip(scores, weights))
    if m > 1.5:
        return ("TAI", min(m / 6.0, 0.85))
    if m < -1.5:
        return ("XIU", min(-m / 6.0, 0.85))
    return None


def _alternating(hist):
    if len(hist) < 5:
        return None
    if all(hist[-i - 2] != hist[-i - 1] for i in range(4)):
        return ("XIU" if hist[-1] == "TAI" else "TAI", 0.8)
    return None


def _rsi(hist):
    if len(hist) < 8:
        return None
    seg = hist[-8:]
    tai = seg.count("TAI")
    rsi = tai / 8 * 100
    if rsi > 65:
        return ("XIU", (rsi - 65) / 35)
    if rsi < 35:
        return ("TAI", (35 - rsi) / 35)
    return None


def _bollinger(hist):
    if len(hist) < 12:
        return None
    seg = hist[-12:]
    val = [1 if v == "TAI" else 0 for v in seg]
    mean = sum(val) / 12
    std = (sum((v - mean) ** 2 for v in val) / 12) ** 0.5
    if std == 0:
        return None
    last = val[-1]
    upper = mean + 1.5 * std
    lower = mean - 1.5 * std
    if last > upper:
        return ("XIU", min((last - upper) / 0.5, 0.9))
    if last < lower:
        return ("TAI", min((lower - last) / 0.5, 0.9))
    return None


def _vote_core(idx, hist):
    n = len(hist)
    if n < 6:
        return None
    if idx <= 7:
        w = 3 + (idx - 1)
        seg = hist[-w:]
        return "TAI" if seg.count("TAI") > seg.count("XIU") else "XIU"
    if idx <= 14:
        # Đa dạng ngưỡng bẻ cầu bệt (2..6) + kiểm tra switch-rate
        last = hist[-1]
        cnt = 0
        for v in reversed(hist):
            if v == last:
                cnt += 1
            else:
                break
        thr = 2 + ((idx - 8) % 5)
        if idx >= 13:
            sw = _switch_rate_py(hist[-min(n, 14):])
            if cnt >= 2 and sw >= 0.55:
                return "XIU" if last == "TAI" else "TAI"
            return last
        if cnt >= thr:
            return "XIU" if last == "TAI" else "TAI"
        return last
    if idx <= 21:
        # Đa dạng độ dài kiểm tra cầu 1-1 đảo nhịp
        alt_need = 2 + (idx - 15)
        if n >= alt_need + 1:
            tail = hist[-(alt_need + 1):]
            if all(tail[j] != tail[j + 1] for j in range(alt_need)):
                return "TAI" if hist[-1] == "XIU" else "XIU"
        l3 = hist[-3:]
        if l3[0] == l3[2] and l3[1] != l3[0]:
            return l3[1]
        return hist[-1] if n >= 8 and _switch_rate_py(hist[-8:]) < 0.45 else flip_tx(hist[-1])
    if idx <= 28:
        w = 8 + (idx - 22)
        seg = hist[-w:]
        return "TAI" if seg.count("TAI") > seg.count("XIU") else "XIU"
    # Cores 29..35: kết hợp mean-reversion ở biên & theo đa số ở vùng giữa
    w = 5 + (idx - 29)
    seg = hist[-w:]
    tai, xiu = seg.count("TAI"), seg.count("XIU")
    if tai == xiu:
        return hist[-1]
    ratio = tai / w
    if idx >= 32 and (ratio >= 0.72 or ratio <= 0.28):
        return "XIU" if tai > xiu else "TAI"
    return "TAI" if tai > xiu else "XIU"


def analyze_all(hist):
    methods = {}
    for name, fn in [
        ("markov", _markov),
        ("streak", _streak),
        ("momentum", _momentum),
        ("alternating", _alternating),
        ("rsi", _rsi),
        ("bollinger", _bollinger),
    ]:
        v = fn(hist)
        if v:
            methods[name] = v
    for n in (2, 3, 4):
        v = _ngram(hist, n)
        if v:
            methods[f"ngram{n}"] = v
    for w in (5, 8, 12, 20):
        v = _freq(hist, w)
        if v:
            methods[f"freq{w}"] = v
    return methods


# =========================================================================== #
# SECTION 11: VIP FEATURE BUILDER (MỞ RỘNG CHO ML – KHÔNG PHÁ VỠ BUNDLE CŨ)
# =========================================================================== #
class VIPFeatureBuilder(FeatureBuilder):
    """Mở rộng FeatureBuilder gốc bằng các đặc trưng bẻ cầu, hazard và EMA."""

    def feature_names(self) -> list[str]:
        base = super().feature_names()
        extra = [
            "vip_streak_len_norm",
            "vip_break_hazard_emp",
            "vip_ema_diff_3_12",
            "vip_ema_diff_5_20",
            "vip_alt_run_norm",
            "vip_zscore_15",
            "vip_zscore_30",
            "vip_autocorr_lag1_30",
            "vip_autocorr_lag2_30",
            "vip_run_ratio_cur_vs_max",
            "vip_sum_zscore_20",
            "vip_entropy_drop",
            "vip_double_pair_score",
        ]
        return base + extra

    def build_one(self, results, totals, counts_dice, i: int):
        base = list(super().build_one(results, totals, counts_dice, i))
        hist_bits = [int(x) for x in results[: i + 1]]
        tot_list = [float(x) for x in totals[: i + 1]]
        labels = ["TAI" if b == 1 else "XIU" for b in hist_bits]
        cur_len, _ = _cur_run_info(labels)
        max_len = _max_run_py(labels[-50:])
        hz = _empirical_break_hazard(labels, cur_len)
        e3 = _ema_py(hist_bits, 3)
        e5 = _ema_py(hist_bits, 5)
        e12 = _ema_py(hist_bits, 12)
        e20 = _ema_py(hist_bits, 20)
        alt_len = _current_alt_len(labels)
        z15 = _binomial_zscore(labels[-15:])
        z30 = _binomial_zscore(labels[-30:])
        ac1 = _autocorr_py(hist_bits[-30:], 1)
        ac2 = _autocorr_py(hist_bits[-30:], 2)
        run_ratio = min(cur_len / max(max_len, 1), 2.0) / 2.0
        sum_z = _sum_zscore_py(tot_list[-20:])
        ent_all = _entropy_py(hist_bits[-60:])
        ent_12 = _entropy_py(hist_bits[-12:])
        ent_drop = ent_all - ent_12
        dbl_pair = _double_pair_strength(labels)
        extra = [
            min(cur_len, 12) / 12.0,
            hz,
            e3 - e12,
            e5 - e20,
            min(alt_len, 12) / 12.0,
            max(-4.0, min(4.0, z15)) / 4.0,
            max(-4.0, min(4.0, z30)) / 4.0,
            ac1,
            ac2,
            run_ratio,
            max(-4.0, min(4.0, sum_z)) / 4.0,
            ent_drop,
            dbl_pair,
        ]
        if HAS_NUMPY:
            return np.asarray(base + extra, dtype=np.float64)
        return base + extra


# =========================================================================== #
# SECTION 12: PURE-PYTHON MATH & BRIDGE-PATTERN HELPERS
# =========================================================================== #
def _cur_run_info(hist: Sequence[str]) -> tuple[int, Optional[str]]:
    if not hist:
        return 0, None
    last = hist[-1]
    cnt = 0
    for v in reversed(hist):
        if v == last:
            cnt += 1
        else:
            break
    return cnt, last


def _extract_runs(hist: Sequence[str]) -> list[tuple[str, int]]:
    if not hist:
        return []
    runs: list[tuple[str, int]] = []
    cur = hist[0]
    cnt = 1
    for v in hist[1:]:
        if v == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur = v
            cnt = 1
    runs.append((cur, cnt))
    return runs


def _max_run_py(hist: Sequence[str]) -> int:
    if not hist:
        return 0
    return max(length for _, length in _extract_runs(hist))


def _current_alt_len(hist: Sequence[str]) -> int:
    if len(hist) < 2:
        return len(hist)
    cnt = 1
    for i in range(len(hist) - 1, 0, -1):
        if hist[i] != hist[i - 1]:
            cnt += 1
        else:
            break
    return cnt


def _ema_py(vals: Sequence[float], span: int) -> float:
    if not vals:
        return 0.5
    alpha = 2.0 / (span + 1.0)
    e = float(vals[0])
    for v in vals[1:]:
        e = alpha * float(v) + (1.0 - alpha) * e
    return e


def _binomial_zscore(seg: Sequence[str]) -> float:
    n = len(seg)
    if n == 0:
        return 0.0
    tai = seg.count("TAI")
    return (tai - 0.5 * n) / math.sqrt(0.25 * n)


def _sum_zscore_py(totals: Sequence[float]) -> float:
    clean = [float(t) for t in totals if t is not None and 3 <= float(t) <= 18]
    n = len(clean)
    if n < 3:
        return 0.0
    last = clean[-1]
    mean = sum(clean) / n
    var = sum((x - mean) ** 2 for x in clean) / n
    std = math.sqrt(var) if var > 1e-9 else 1.0
    return (last - mean) / std


def _entropy_py(bits: Sequence[int]) -> float:
    n = len(bits)
    if n == 0:
        return 1.0
    p = sum(bits) / n
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _autocorr_py(bits: Sequence[int], lag: int = 1) -> float:
    n = len(bits)
    if n <= lag + 2:
        return 0.0
    x = [1.0 if b else -1.0 for b in bits]
    mean = sum(x) / n
    num = sum((x[i] - mean) * (x[i - lag] - mean) for i in range(lag, n))
    den = sum((v - mean) ** 2 for v in x)
    if den < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, num / den))


def _double_pair_strength(hist: Sequence[str]) -> float:
    runs = _extract_runs(hist)
    if len(runs) < 4:
        return 0.0
    prev = runs[-6:-1]
    cnt_2 = sum(1 for _, l in prev if l == 2)
    return cnt_2 / len(prev)


def _empirical_break_hazard(hist: Sequence[str], k: int) -> float:
    """
    Tính xác suất thực nghiệm bẻ cầu tại độ dài k:
      P(gãy ở đúng k | đã chạy được >= k) với Laplace prior nhẹ (fair coin = 0.5).
    """
    if k <= 0 or len(hist) < 8:
        return 0.5
    runs = _extract_runs(hist)
    if len(runs) <= 1:
        return 0.5
    completed = runs[:-1]  # không tính chuỗi đang mở
    reached = sum(1 for _, l in completed if l >= k)
    broke_at_k = sum(1 for _, l in completed if l == k)
    # Laplace smoothing với prior alpha=1.5, beta=1.5 (p0 = 0.5)
    return (broke_at_k + 1.5) / (reached + 3.0)


def _empirical_alt_break_hazard(hist: Sequence[str], alt_k: int) -> float:
    """Tính xác suất thực nghiệm gãy cầu 1-1 sau khi đã đảo liên tiếp alt_k phiên."""
    if alt_k < 3 or len(hist) < 12:
        return 0.5
    alt_runs: list[int] = []
    cur = 1
    for i in range(1, len(hist)):
        if hist[i] != hist[i - 1]:
            cur += 1
        else:
            if cur >= 2:
                alt_runs.append(cur)
            cur = 1
    reached = sum(1 for l in alt_runs if l >= alt_k)
    broke = sum(1 for l in alt_runs if l == alt_k)
    return (broke + 1.5) / (reached + 3.0)


def _switch_rate_py(hist: Sequence[str]) -> float:
    if len(hist) < 2:
        return 0.5
    sw = sum(1 for i in range(1, len(hist)) if hist[i] != hist[i - 1])
    return sw / (len(hist) - 1)


def _online_logistic_predict_and_update(
    model_state: dict,
    hist: Sequence[str],
    totals: Sequence[Optional[int]],
    actual: Optional[str] = None,
    update_only: bool = False,
) -> Optional[tuple[str, float]]:
    """
    Logistic Regression online thuần Python (AdaGrad + L2) học cả xu hướng lẫn bẻ cầu.
    Tự giảm bước học khi gặp nhiễu & co xác suất về 50% khi mẫu còn ít.
    """
    if len(hist) < 12:
        return None

    def _feat(h: Sequence[str], tots: Sequence[Optional[int]]) -> list[float]:
        bits = [1.0 if v == "TAI" else 0.0 for v in h]
        signed = [1.0 if v == "TAI" else -1.0 for v in h]
        cur_len, last_lbl = _cur_run_info(h)
        s_sign = 1.0 if last_lbl == "TAI" else -1.0
        alt_len = _current_alt_len(h)
        hz = _empirical_break_hazard(h, cur_len)
        e3 = _ema_py(bits, 3) - 0.5
        e8 = _ema_py(bits, 8) - 0.5
        e20 = _ema_py(bits, 20) - 0.5
        z12 = max(-3.0, min(3.0, _binomial_zscore(h[-12:]))) / 3.0
        z25 = max(-3.0, min(3.0, _binomial_zscore(h[-25:]))) / 3.0
        sw12 = _switch_rate_py(h[-12:]) - 0.5
        ac1 = _autocorr_py([1 if v == "TAI" else 0 for v in h[-24:]], 1)
        last_tot = 0.0
        if tots and tots[-1] is not None:
            last_tot = (float(tots[-1]) - 10.5) / 7.5
        return [
            1.0,  # bias
            signed[-1],
            signed[-2],
            signed[-3],
            s_sign * min(cur_len, 8) / 8.0,
            -s_sign * max(0.0, hz - 0.45) * 2.0,  # áp lực bẻ cầu thực nghiệm
            (-signed[-1]) * min(alt_len, 8) / 8.0,  # lực cầu 1-1
            e3 * 2.0,
            e8 * 2.0,
            (e3 - e20) * 2.0,
            z12,
            z25,
            sw12 * signed[-1],
            ac1 * signed[-1],
            last_tot,
        ]

    if actual is not None and len(hist) >= 13:
        x_prev = _feat(hist[:-1], totals[:-1] if totals else [])
        y = 1.0 if actual == "TAI" else 0.0
        w = model_state.setdefault("w", [0.0] * len(x_prev))
        g2 = model_state.setdefault("g2", [1.0] * len(x_prev))
        if len(w) != len(x_prev):
            w = [0.0] * len(x_prev)
            g2 = [1.0] * len(x_prev)
            model_state["w"] = w
            model_state["g2"] = g2
        z = sum(wi * xi for wi, xi in zip(w, x_prev))
        p = _sigmoid(max(-16.0, min(16.0, z)))
        err = p - y
        lr = float(model_state.get("lr", 0.09))
        l2 = float(model_state.get("l2", 0.04))
        for j in range(len(w)):
            reg = l2 * w[j] if j > 0 else l2 * 0.25 * w[j]
            grad = err * x_prev[j] + reg
            g2[j] = 0.92 * g2[j] + 0.08 * (grad * grad) + 1e-4
            step = lr / math.sqrt(g2[j] + 0.25)
            w[j] = max(-2.2, min(2.2, w[j] - step * grad))
        model_state["steps"] = int(model_state.get("steps", 0)) + 1
        if update_only:
            return None

    x = _feat(hist, totals)
    w = model_state.get("w")
    if not w or len(w) != len(x):
        return None
    z = sum(wi * xi for wi, xi in zip(w, x))
    p_raw = _sigmoid(max(-16.0, min(16.0, z)))
    steps = int(model_state.get("steps", 0))
    if steps < 6:
        return None
    # Warmup damping: khi < 25 bước, kéo xác suất mềm về 0.5 để tránh quá tự tin sớm
    warm = min(1.0, steps / 25.0)
    p_tai = 0.5 + (p_raw - 0.5) * warm
    if abs(p_tai - 0.5) < 0.02:
        return None
    if p_tai >= 0.5:
        return ("TAI", min(0.86, max(0.51, p_tai)))
    return ("XIU", min(0.86, max(0.51, 1.0 - p_tai)))


# =========================================================================== #
# SECTION 13: BỘ THUẬT TOÁN THEO CẦU (TREND-FOLLOWING SPECIALISTS)
# =========================================================================== #
def _tc_cau_bet(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Theo cầu bệt khi chuỗi >= 2 và tỷ lệ đổi cầu gần đây thấp."""
    cur_len, last = _cur_run_info(hist)
    if cur_len < 2 or not last:
        return None
    sw14 = _switch_rate_py(hist[-14:])
    if sw14 > 0.62:
        return None
    # Độ tin cậy tăng khi tỷ lệ đổi cầu thấp, giảm nhẹ nếu bệt quá dài (>=6) vì dễ gãy
    base = 0.56 + max(0.0, 0.55 - sw14) * 0.45
    if cur_len == 2:
        conf = base * 0.96
    elif cur_len in (3, 4):
        conf = min(0.86, base + 0.07)
    elif cur_len == 5:
        conf = min(0.82, base + 0.03)
    else:
        conf = max(0.52, base - 0.04 * (cur_len - 5))
    return (last, round(max(0.51, min(0.88, conf)), 4))


def _tc_cau_1_1(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Theo cầu 1-1 (đảo liên tục T-X-T-X)."""
    alt_len = _current_alt_len(hist)
    if alt_len < 3:
        return None
    pred = flip_tx(hist[-1])
    if alt_len == 3:
        conf = 0.60
    elif alt_len in (4, 5):
        conf = 0.72
    elif alt_len in (6, 7):
        conf = 0.68
    else:
        conf = 0.58  # quá dài bắt đầu rủi ro gãy
    return (pred, conf)


def _tc_cau_2_2(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Nhận diện cầu 2-2 (TT-XX-TT-XX) và dự đoán tiếp theo."""
    runs = _extract_runs(hist)
    if len(runs) < 3:
        return None
    # Kiểm tra tối thiểu 2 chuỗi đã đóng gần nhất đều dài 2
    closed = runs[-4:-1]
    if len(closed) < 2:
        return None
    match_2 = sum(1 for _, l in closed if l == 2)
    cur_side, cur_len = runs[-1]
    if match_2 >= 2:
        ratio = match_2 / len(closed)
        if cur_len == 1:
            return (cur_side, round(0.56 + 0.20 * ratio, 4))
        if cur_len == 2:
            return (flip_tx(cur_side), round(0.58 + 0.22 * ratio, 4))
    return None


def _tc_cau_cyclic_31_12(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Nhận diện nhịp cầu chu kỳ 3-1, 1-3, 2-1, 1-2, 3-2, 2-3."""
    runs = _extract_runs(hist)
    if len(runs) < 4:
        return None
    closed_lens = [l for _, l in runs[-5:-1]]
    cur_side, cur_len = runs[-1]
    # Kiểm tra chu kỳ 2 nhịp [A, B, A, B]
    if len(closed_lens) >= 3:
        a, b = closed_lens[-2], closed_lens[-1]
        if closed_lens[-3] == b and 1 <= a <= 4 and 1 <= b <= 4 and a != b:
            target = a
            if cur_len < target:
                return (cur_side, 0.68)
            if cur_len == target:
                return (flip_tx(cur_side), 0.71)
    # Kiểm tra chuỗi đều [k, k, k] với k in (3, 4)
    if len(closed_lens) >= 2 and closed_lens[-1] == closed_lens[-2] and closed_lens[-1] in (3, 4):
        target = closed_lens[-1]
        if cur_len < target:
            return (cur_side, 0.64)
        if cur_len == target:
            return (flip_tx(cur_side), 0.69)
    return None


def _tc_cau_nghieng_ema(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Theo cầu nghiêng dựa trên giao cắt đa khung EMA(3) vs EMA(12) & EMA(5) vs EMA(20)."""
    if len(hist) < 10:
        return None
    bits = [1.0 if v == "TAI" else 0.0 for v in hist]
    e3 = _ema_py(bits, 3)
    e5 = _ema_py(bits, 5)
    e12 = _ema_py(bits, 12)
    e20 = _ema_py(bits, 20)
    diff = (e3 - e12) * 0.6 + (e5 - e20) * 0.4
    if abs(diff) < 0.045:
        return None
    conf = min(0.84, 0.52 + abs(diff) * 1.1)
    return ("TAI" if diff > 0 else "XIU", round(conf, 4))


def _tc_markov_order(hist: Sequence[str], order: int) -> Optional[tuple[str, float]]:
    """Markov bậc 2 / bậc 3 có làm trơn Laplace."""
    if len(hist) < order + 8:
        return None
    pat = tuple(hist[-order:])
    tai_c = xiu_c = 0
    for i in range(len(hist) - order):
        if tuple(hist[i : i + order]) == pat:
            if hist[i + order] == "TAI":
                tai_c += 1
            else:
                xiu_c += 1
    total = tai_c + xiu_c
    if total < 2:
        return None
    p_tai = (tai_c + 1.0) / (total + 2.0)
    if abs(p_tai - 0.5) < 0.06:
        return None
    if p_tai > 0.5:
        return ("TAI", round(min(0.88, p_tai), 4))
    return ("XIU", round(min(0.88, 1.0 - p_tai), 4))


def _tc_cau_du_an_diem(hist: Sequence[str], totals: Sequence[Optional[int]]) -> Optional[tuple[str, float]]:
    """Theo momentum tổng điểm 3 xúc xắc (khi có dữ liệu tổng điểm)."""
    clean = [float(t) for t in totals[-8:] if t is not None and 3 <= float(t) <= 18]
    if len(clean) < 4:
        return None
    weights = [0.6 + 0.25 * i for i in range(len(clean))]
    w_mean = sum(c * w for c, w in zip(clean, weights)) / sum(weights)
    diff = w_mean - 10.5
    if abs(diff) < 0.75:
        return None
    conf = min(0.80, 0.52 + abs(diff) / 8.0)
    return ("TAI" if diff > 0 else "XIU", round(conf, 4))


def _tc_follow_last_regime(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Theo autocorrelation bậc 1 gần nhất (nếu dương rõ -> theo phiên trước, âm rõ -> đảo)."""
    if len(hist) < 16:
        return None
    bits = [1 if v == "TAI" else 0 for v in hist[-24:]]
    ac1 = _autocorr_py(bits, 1)
    if ac1 > 0.18:
        return (hist[-1], round(min(0.82, 0.52 + ac1 * 0.55), 4))
    if ac1 < -0.18:
        return (flip_tx(hist[-1]), round(min(0.82, 0.52 + abs(ac1) * 0.55), 4))
    return None


def _tc_recent_dominant(hist: Sequence[str], w: int = 15) -> Optional[tuple[str, float]]:
    """Theo bên đang chiếm ưu thế (cầu nghiêng) khi mức lệch ở vùng trung bình (chưa quá mua)."""
    if len(hist) < w:
        return None
    seg = hist[-w:]
    ratio = seg.count("TAI") / w
    if 0.58 <= ratio <= 0.74:
        return ("TAI", round(0.50 + (ratio - 0.5) * 0.8, 4))
    if 0.26 <= ratio <= 0.42:
        return ("XIU", round(0.50 + (0.5 - ratio) * 0.8, 4))
    return None


def _tc_ngram_weighted_decay(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Tìm pattern 2-4 phiên khớp gần đây với trọng số suy giảm theo thời gian (recency decay)."""
    if len(hist) < 12:
        return None
    tai_w = xiu_w = 0.0
    n_tot = len(hist)
    for order in (2, 3, 4):
        if n_tot < order + 5:
            continue
        pat = tuple(hist[-order:])
        order_boost = 1.0 + (order - 2) * 0.35
        for i in range(n_tot - order):
            if tuple(hist[i : i + order]) == pat:
                age = n_tot - (i + order)
                rec = math.exp(-age / 35.0) * order_boost
                if hist[i + order] == "TAI":
                    tai_w += rec
                else:
                    xiu_w += rec
    tot = tai_w + xiu_w
    if tot < 1.2:
        return None
    p = tai_w / tot
    if abs(p - 0.5) < 0.07:
        return None
    return ("TAI", round(min(0.86, p), 4)) if p > 0.5 else ("XIU", round(min(0.86, 1.0 - p), 4))


# =========================================================================== #
# SECTION 14: BỘ THUẬT TOÁN BẺ CẦU / ANTI-TRAP / MEAN-REVERSION SPECIALISTS
# =========================================================================== #
def _bc_empirical_hazard(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """
    BẺ CẦU theo xác suất sống sót (survival hazard):
    Nếu trong lịch sử, chuỗi đạt độ dài k thường xuyên gãy ở đúng k -> BẺ NGAY.
    """
    cur_len, last = _cur_run_info(hist)
    if cur_len < 2 or not last or len(hist) < 12:
        return None
    hz = _empirical_break_hazard(hist, cur_len)
    if hz >= 0.56 or (cur_len >= 4 and hz >= 0.50):
        conf = min(0.90, max(0.54, hz * 0.92 + (0.04 if cur_len >= 5 else 0.0)))
        return (flip_tx(last), round(conf, 4))
    return None


def _bc_max_streak_exhaustion(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Bẻ cầu khi bệt đạt/vượt ngưỡng tối đa hoặc phân vị 85% của lịch sử gần."""
    cur_len, last = _cur_run_info(hist)
    if cur_len < 3 or not last:
        return None
    runs = _extract_runs(hist[:-cur_len]) if len(hist) > cur_len else []
    if len(runs) >= 6:
        lens = sorted(l for _, l in runs)
        p80 = lens[min(len(lens) - 1, int(len(lens) * 0.80))]
        p95 = lens[min(len(lens) - 1, int(len(lens) * 0.95))]
        if cur_len >= p95:
            return (flip_tx(last), round(min(0.91, 0.72 + 0.04 * (cur_len - p95)), 4))
        if cur_len >= max(3, p80):
            return (flip_tx(last), round(min(0.82, 0.60 + 0.04 * (cur_len - p80)), 4))
    if cur_len >= 4:
        return (flip_tx(last), round(min(0.86, 0.56 + 0.06 * (cur_len - 3)), 4))
    return None


def _bc_break_cau_1_1(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Phát hiện cầu 1-1 đã kéo dài quá ngưỡng thường lệ -> bẻ (đánh lặp lại)."""
    alt_len = _current_alt_len(hist)
    if alt_len < 4:
        return None
    hz = _empirical_alt_break_hazard(hist, alt_len)
    if hz >= 0.55 or alt_len >= 6:
        conf = min(0.88, max(0.55, 0.50 + 0.055 * (alt_len - 3) + (hz - 0.5) * 0.45))
        return (hist[-1], round(conf, 4))
    return None


def _bc_zscore_mean_revert(hist: Sequence[str], w: int = 20) -> Optional[tuple[str, float]]:
    """Bẻ cầu hồi quy trung bình khi độ lệch Z-score của tỷ lệ TÀI/XỈU quá cực đoan."""
    if len(hist) < w:
        return None
    z = _binomial_zscore(hist[-w:])
    if z >= 1.65:
        return ("XIU", round(min(0.88, 0.54 + (z - 1.5) * 0.14), 4))
    if z <= -1.65:
        return ("TAI", round(min(0.88, 0.54 + (-z - 1.5) * 0.14), 4))
    return None


def _bc_dice_extreme_revert(hist: Sequence[str], totals: Sequence[Optional[int]]) -> Optional[tuple[str, float]]:
    """Bẻ cầu sau phiên nổ điểm cực đoan (3-6 hoặc 15-18) hoặc Z-score tổng điểm > 1.8."""
    if not totals or totals[-1] is None:
        return None
    last_tot = int(totals[-1])
    if last_tot >= 15:
        return ("XIU", round(min(0.82, 0.58 + (last_tot - 14) * 0.06), 4))
    if last_tot <= 6:
        return ("TAI", round(min(0.82, 0.58 + (7 - last_tot) * 0.06), 4))
    sz = _sum_zscore_py(totals[-24:])
    if sz >= 1.8:
        return ("XIU", round(min(0.80, 0.55 + (sz - 1.8) * 0.12), 4))
    if sz <= -1.8:
        return ("TAI", round(min(0.80, 0.55 + (-sz - 1.8) * 0.12), 4))
    return None


def _bc_pattern_trap_breaker(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """
    Anti-Trap: phát hiện các chuỗi pattern 'dụ cầu' (như T-T-T, X-X-X, T-X-T-X, T-T-X-X)
    mà trong quá khứ gần đây hay BẺ ngược lại kỳ vọng tự nhiên.
    """
    if len(hist) < 12:
        return None
    # Kiểm tra lịch sử các lần xuất hiện của 3 phiên gần nhất trong 60 phiên gần
    seg = hist[-60:]
    pat = tuple(seg[-3:])
    next_vals = [seg[i + 3] for i in range(len(seg) - 3) if tuple(seg[i : i + 3]) == pat]
    if len(next_vals) < 2:
        return None
    expected_trend = seg[-1]
    if pat[0] == pat[2] and pat[1] != pat[0]:
        expected_trend = pat[1]  # kỳ vọng 1-1
    opp = flip_tx(expected_trend)
    break_rate = next_vals.count(opp) / len(next_vals)
    if break_rate >= 0.60:
        return (opp, round(min(0.88, 0.52 + break_rate * 0.36), 4))
    return None


def _bc_ema_overextension(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Bẻ cầu khi EMA(3) giãn cách quá xa EMA(15) (quá mua / quá bán ngắn hạn)."""
    if len(hist) < 14:
        return None
    bits = [1.0 if v == "TAI" else 0.0 for v in hist]
    gap = _ema_py(bits, 3) - _ema_py(bits, 15)
    if gap >= 0.24:
        return ("XIU", round(min(0.86, 0.54 + (gap - 0.22) * 0.9), 4))
    if gap <= -0.24:
        return ("TAI", round(min(0.86, 0.54 + (-gap - 0.22) * 0.9), 4))
    return None


def _bc_multi_rsi_revert(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Bẻ cầu hội tụ RSI đa khung (6, 10, 14)."""
    if len(hist) < 14:
        return None
    rsis = []
    for w in (6, 10, 14):
        seg = hist[-w:]
        rsis.append(seg.count("TAI") / w * 100.0)
    avg_rsi = sum(rsis) / len(rsis)
    if avg_rsi >= 70.0:
        return ("XIU", round(min(0.88, 0.56 + (avg_rsi - 70.0) / 50.0), 4))
    if avg_rsi <= 30.0:
        return ("TAI", round(min(0.88, 0.56 + (30.0 - avg_rsi) / 50.0), 4))
    return None


def _bc_volatility_shock_fade(hist: Sequence[str], totals: Sequence[Optional[int]]) -> Optional[tuple[str, float]]:
    """Phát hiện cú sốc biến động điểm xúc xắc (đổi nhịp) -> đánh ngược phiên vừa nổ."""
    clean = [float(t) for t in totals[-12:] if t is not None and 3 <= float(t) <= 18]
    if len(clean) < 6 or len(hist) < 4:
        return None
    deltas = [abs(clean[i] - clean[i - 1]) for i in range(1, len(clean))]
    last_delta = deltas[-1]
    avg_delta = sum(deltas[:-1]) / max(1, len(deltas) - 1)
    if last_delta >= 7.0 or (avg_delta > 0 and last_delta >= avg_delta * 2.1):
        return (flip_tx(hist[-1]), round(min(0.80, 0.56 + last_delta / 40.0), 4))
    return None


def _bc_anti_crowd_trap(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """
    Bẻ cầu 'anti-crowd' (bắt bài nhà cái bẻ cầu dễ nhìn):
      - Bệt 3/4/5 rõ rệt trong lúc tỷ lệ đổi cầu trung hạn cao (>= 0.48)
      - Cầu 2-2 vừa đủ 2 nhịp chuẩn (đám đông vào theo)
      - Bệt sau khi vừa có 1 cú bệt dài ngược chiều
    """
    if len(hist) < 10:
        return None
    runs = _extract_runs(hist)
    cur_side, cur_len = runs[-1]
    sw20 = _switch_rate_py(hist[-20:])
    # 1) Bệt trong bàn hay bẻ
    if cur_len >= 3 and sw20 >= 0.48:
        conf = min(0.87, 0.58 + (cur_len - 2) * 0.06 + (sw20 - 0.45) * 0.5)
        return (flip_tx(cur_side), round(conf, 4))
    # 2) Bẫy 2-2 đúng nhịp
    if len(runs) >= 4 and runs[-2][1] == 2 and runs[-3][1] == 2 and cur_len == 1:
        # Đám đông đánh theo cho thành 2-2 -> anti-crowd bẻ ngược sang đổi sớm
        if sw20 >= 0.55:
            return (flip_tx(cur_side), 0.62)
    # 3) Đối xứng bệt dài vừa gãy -> hay bẻ sớm ở tay 2 hoặc 3
    if len(runs) >= 2 and runs[-2][1] >= 5 and cur_len in (2, 3):
        return (flip_tx(cur_side), 0.64)
    return None


def _bc_entropy_collapse_break(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Khi entropy 10 phiên tụt mạnh (cầu quá một chiều / quá dễ đoán) -> tăng lực bẻ."""
    if len(hist) < 16:
        return None
    bits = [1 if v == "TAI" else 0 for v in hist]
    e_long = _entropy_py(bits[-40:])
    e_short = _entropy_py(bits[-10:])
    drop = e_long - e_short
    if drop >= 0.25 and e_short <= 0.72:
        seg = hist[-10:]
        dominant = "TAI" if seg.count("TAI") > seg.count("XIU") else "XIU"
        return (flip_tx(dominant), round(min(0.85, 0.55 + drop * 0.65), 4))
    return None


def _bc_choppy_flip_fade(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Trong thị trường nhiễu/bẻ liên tục (switch_rate cao) -> luôn ưu tiên đảo chiều tay cuối."""
    if len(hist) < 12:
        return None
    sw12 = _switch_rate_py(hist[-12:])
    if sw12 >= 0.63:
        return (flip_tx(hist[-1]), round(min(0.84, 0.54 + (sw12 - 0.55) * 0.8), 4))
    return None


def _bc_mirror_trap(hist: Sequence[str]) -> Optional[tuple[str, float]]:
    """Bắt bẫy cầu gương: ví dụ T-T-X-X-T-T-X-? hoặc T-X-X-T-? hay bị nhà cái bẻ ở tay cuối."""
    if len(hist) < 8:
        return None
    s = hist[-8:]
    if s[0] == s[7] and s[1] == s[6] and s[2] == s[5]:
        return (flip_tx(s[-1]), 0.60)
    if len(hist) >= 6:
        runs = _extract_runs(hist)
        if len(runs) >= 3 and runs[-1][1] == runs[-3][1] and runs[-1][1] >= 2 and runs[-2][1] == 1:
            return (flip_tx(runs[-1][0]), 0.63)
    return None


# =========================================================================== #
# SECTION 15: REGIME DETECTOR & BREAK HAZARD COMPOSITE
# =========================================================================== #
REGIME_LABELS_VI = {
    "BET_TREND": "CẦU BỆT (Xu hướng mạnh)",
    "PINGPONG_11": "CẦU 1-1 (Đảo liên tục)",
    "PAIR_22": "CẦU 2-2 (Cặp đôi)",
    "CHOP_BREAK": "HAY BẺ CẦU (Nhiễu/Đổi nhịp)",
    "HIGH_VOLATILITY_TRAP": "CẢNH BÁO BẪY (Biến động mạnh)",
    "NEUTRAL": "CÂN BẰNG (Đang dò cầu)",
}


def compute_break_hazard(
    hist: Sequence[str],
    totals: Sequence[Optional[int]] = (),
    recent_trend_acc: float = 0.5,
    recent_break_acc: float = 0.5,
) -> float:
    """Chỉ số nguy cơ BẺ CẦU tổng hợp từ 0.0 (an toàn theo) đến 1.0 (rất dễ bẻ)."""
    if len(hist) < 6:
        return 0.5
    cur_len, _ = _cur_run_info(hist)
    alt_len = _current_alt_len(hist)
    hz_run = _empirical_break_hazard(hist, cur_len)
    hz_alt = _empirical_alt_break_hazard(hist, alt_len) if alt_len >= 3 else 0.5
    z15 = abs(_binomial_zscore(hist[-15:]))
    sw16 = _switch_rate_py(hist[-16:])
    bits = [1 if v == "TAI" else 0 for v in hist]
    ent_drop = max(0.0, _entropy_py(bits[-40:]) - _entropy_py(bits[-10:]))

    score = 0.30
    score += (hz_run - 0.5) * 0.65
    if cur_len >= 4:
        score += min(0.28, 0.06 * (cur_len - 3))
    if alt_len >= 5:
        score += (hz_alt - 0.5) * 0.45 + 0.08
    if z15 >= 1.6:
        score += min(0.20, (z15 - 1.5) * 0.12)
    if sw16 >= 0.60:
        score += 0.12
    score += min(0.18, ent_drop * 0.45)

    # Nếu gần đây nhóm BẺ CẦU đang thắng áp đảo nhóm THEO CẦU -> tăng hazard
    edge = recent_break_acc - recent_trend_acc
    score += max(-0.18, min(0.22, edge * 0.75))

    # Cú sốc điểm xúc xắc gần nhất
    clean = [float(t) for t in totals[-8:] if t is not None and 3 <= float(t) <= 18]
    if clean and (clean[-1] >= 15 or clean[-1] <= 6):
        score += 0.08
    if len(clean) >= 3 and abs(clean[-1] - clean[-2]) >= 7:
        score += 0.08

    return round(max(0.05, min(0.98, score)), 4)


def detect_regime(
    hist: Sequence[str],
    totals: Sequence[Optional[int]] = (),
    break_hazard: float = 0.5,
) -> dict:
    """Phân loại trạng thái cầu hiện tại để điều phối trọng số THEO CẦU / BẺ CẦU / ML."""
    if len(hist) < 8:
        return {
            "code": "NEUTRAL",
            "label": REGIME_LABELS_VI["NEUTRAL"],
            "switch_rate": 0.5,
            "cur_streak": 0,
            "cur_side": None,
            "alt_len": 0,
            "autocorr1": 0.0,
            "entropy12": 1.0,
            "break_hazard": break_hazard,
        }
    cur_len, cur_side = _cur_run_info(hist)
    alt_len = _current_alt_len(hist)
    sw14 = _switch_rate_py(hist[-14:])
    bits = [1 if v == "TAI" else 0 for v in hist[-24:]]
    ac1 = _autocorr_py(bits, 1)
    ent12 = _entropy_py([1 if v == "TAI" else 0 for v in hist[-12:]])
    dbl = _double_pair_strength(hist)
    clean_tot = [float(t) for t in totals[-10:] if t is not None and 3 <= float(t) <= 18]
    sum_extreme = bool(clean_tot and (clean_tot[-1] <= 6 or clean_tot[-1] >= 15))

    if break_hazard >= 0.72 and (cur_len >= 4 or sum_extreme or ent12 <= 0.65):
        code = "HIGH_VOLATILITY_TRAP"
    elif alt_len >= 4 or sw14 >= 0.72:
        code = "PINGPONG_11"
    elif dbl >= 0.60 and len(hist) >= 10:
        code = "PAIR_22"
    elif (cur_len >= 3 and sw14 <= 0.42) or ac1 >= 0.28:
        code = "BET_TREND"
    elif sw14 >= 0.56 or ac1 <= -0.20:
        code = "CHOP_BREAK"
    else:
        code = "NEUTRAL"

    return {
        "code": code,
        "label": REGIME_LABELS_VI[code],
        "switch_rate": round(sw14, 4),
        "cur_streak": cur_len,
        "cur_side": cur_side,
        "alt_len": alt_len,
        "autocorr1": round(ac1, 4),
        "entropy12": round(ent12, 4),
        "break_hazard": round(break_hazard, 4),
    }


# =========================================================================== #
# SECTION 16: SUPER VIP PREDICTOR (GỘP TẤT CẢ: 35 CORE + 13 LC79 + THEO CẦU
#             + BẺ CẦU + ONLINE LOGISTIC + HDX-ULTIMATE-AI ENSEMBLE/LSTM/GRU)
# =========================================================================== #
STRATEGY_MODES = ("AUTO_VIP", "THEO_CAU", "BE_CAU", "HYBRID_CONTRARIAN")


class SuperVIPPredictor:
    """
    Bộ máy dự đoán tổng hợp (Unabridged Meta-Ensemble):
      - Pool 1: THEO_CAU (10 thuật toán chuyên theo cầu + LC79 trend methods)
      - Pool 2: BE_CAU   (13 thuật toán chuyên bẻ cầu / anti-trap / hazard + LC79 revert methods)
      - Pool 3: CORE_35  (35 Core AI gốc của LC79 với trọng số tự học)
      - Pool 4: ML_HDX   (HDX Ultimate AI: Logistic, RF, GB, XGBoost, LightGBM, CatBoost, LSTM, GRU)
      - Online Meta-Learner (EWMA + Multiplicative Weights + Online Logistic + Regime Switch + Auto-Flip)
    """

    def __init__(self, db_path: Optional[Path | str] = None, model_dir: Optional[Path | str] = None):
        self.lock = threading.RLock()
        self.history: list[str] = []  # 'TAI' / 'XIU'
        self.totals: list[Optional[int]] = []
        self.dices: list[Optional[tuple[int, int, int]]] = []
        self.session_ids: list[Optional[int]] = []
        self.seen_sessions: set = set()
        self.max_history = MAX_HISTORY_VIP

        # Thống kê tổng thể
        self.ai_stats = {"correct": 0, "total": 0, "recent_results": []}  # 1/0
        self.recent_pred_probs: list[tuple[float, int]] = []  # (p_tai, y_true) để tính Brier live
        self.consec_ai_losses = 0
        self.auto_flip_active = False
        self.flip_cooldown = 0

        # Trọng số 35 Core LC79 gốc
        self.core_weights: dict[str, float] = {f"core_{i:02d}": 1.0 for i in range(1, 36)}
        self.core_stats: dict[str, dict] = {
            f"core_{i:02d}": {"wins": 0, "total": 0, "ewma": 0.5} for i in range(1, 36)
        }

        # Trọng số gốc & EWMA cho mọi thuật toán chuyên biệt
        self.algo_meta: dict[str, dict] = {}
        self._init_algo_meta()

        # Trọng số cấp Pool (theo dõi riêng hiệu quả + Brier từng nhóm)
        self.pool_stats: dict[str, dict] = {
            "THEO_CAU": {"wins": 0, "total": 0, "ewma": 0.5, "brier_ewma": 0.25, "weight": 1.0},
            "BE_CAU": {"wins": 0, "total": 0, "ewma": 0.5, "brier_ewma": 0.25, "weight": 1.0},
            "CORE_35": {"wins": 0, "total": 0, "ewma": 0.5, "brier_ewma": 0.25, "weight": 0.8},
            "ML_HDX": {"wins": 0, "total": 0, "ewma": 0.5, "brier_ewma": 0.25, "weight": 1.1},
        }

        # Trạng thái Online Logistic thuần Python (AdaGrad + L2)
        self.online_lr_state: dict = {"lr": 0.09, "l2": 0.04, "steps": 0}

        # Cache dự đoán theo session_id và cache dự đoán live mới nhất
        self.prediction_cache: dict[str, dict] = {}
        self._latest_pred_cache: dict[tuple, dict] = {}

        # HDX Ultimate AI SQLite + ML Ensemble Engine
        self.hdx_history: Optional[HistoryManager] = None
        self.hdx_engine: Optional[PredictionEngine] = None
        self._init_hdx(db_path=db_path, model_dir=model_dir)

    def _init_algo_meta(self) -> None:
        defs = [
            # --- LC79 original 13 methods ---
            ("markov", "theo_cau", 1.6),
            ("streak", "hybrid", 1.5),
            ("ngram2", "theo_cau", 1.3),
            ("ngram3", "theo_cau", 1.8),
            ("ngram4", "theo_cau", 1.6),
            ("freq5", "be_cau", 1.0),
            ("freq8", "be_cau", 1.3),
            ("freq12", "be_cau", 1.6),
            ("freq20", "be_cau", 1.8),
            ("momentum", "theo_cau", 1.5),
            ("alternating", "theo_cau", 2.0),
            ("rsi", "be_cau", 1.4),
            ("bollinger", "be_cau", 1.5),
            # --- NEW Theo Cầu specialists ---
            ("tc_cau_bet", "theo_cau", 2.0),
            ("tc_cau_1_1", "theo_cau", 2.0),
            ("tc_cau_2_2", "theo_cau", 1.9),
            ("tc_cau_cyclic", "theo_cau", 1.8),
            ("tc_ema_trend", "theo_cau", 1.7),
            ("tc_markov2", "theo_cau", 1.8),
            ("tc_markov3", "theo_cau", 1.7),
            ("tc_dice_momentum", "theo_cau", 1.4),
            ("tc_autocorr", "theo_cau", 1.6),
            ("tc_recent_dom", "theo_cau", 1.4),
            ("tc_ngram_decay", "theo_cau", 2.0),
            # --- NEW Bẻ Cầu / Anti-Trap specialists ---
            ("bc_hazard", "be_cau", 2.1),
            ("bc_max_streak", "be_cau", 1.9),
            ("bc_break_1_1", "be_cau", 1.9),
            ("bc_zscore15", "be_cau", 1.6),
            ("bc_zscore25", "be_cau", 1.7),
            ("bc_zscore40", "be_cau", 1.6),
            ("bc_dice_extreme", "be_cau", 1.6),
            ("bc_pattern_trap", "be_cau", 2.0),
            ("bc_ema_stretch", "be_cau", 1.7),
            ("bc_multi_rsi", "be_cau", 1.6),
            ("bc_vol_shock", "be_cau", 1.5),
            ("bc_anti_crowd", "be_cau", 2.0),
            ("bc_entropy_drop", "be_cau", 1.6),
            ("bc_choppy_fade", "be_cau", 1.7),
            ("bc_mirror_trap", "be_cau", 1.5),
            # --- Online ML ---
            ("online_logistic", "ml", 2.2),
        ]
        for name, cat, base_w in defs:
            self.algo_meta[name] = {
                "category": cat,
                "base_weight": base_w,
                "weight": base_w,
                "wins": 0,
                "total": 0,
                "ewma": 0.5,
                "brier_ewma": 0.25,
            }

    def _init_hdx(self, db_path: Optional[Path | str] = None, model_dir: Optional[Path | str] = None) -> None:
        try:
            self.hdx_history = HistoryManager(db_path or DB_PATH)
            self.hdx_engine = PredictionEngine(self.hdx_history, model_dir or MODEL_DIR)
            # Nạp lịch sử cũ từ SQLite vào bộ nhớ RAM khi khởi động lại
            saved = self.hdx_history.get_sessions(limit=self.max_history)
            for s in saved:
                lbl = normalize_tx_label(s.result)
                if lbl not in ("TAI", "XIU"):
                    continue
                self.seen_sessions.add(str(s.session_id))
                self.history.append(lbl)
                self.totals.append(int(s.total) if s.total is not None else None)
                self.dices.append(s.dice)
                self.session_ids.append(s.session_id)
            # Warm-start online weights từ lịch sử cũ (chống leakage: chỉ dùng prev_hist[:i])
            if len(self.history) >= 12:
                start_idx = max(6, len(self.history) - 220)
                for idx in range(start_idx, len(self.history)):
                    self._online_update_locked(self.history[:idx], self.totals[:idx], self.history[idx])
        except Exception as exc:
            self.hdx_init_error = f"{exc.__class__.__name__}: {exc}"
        else:
            self.hdx_init_error = None

    # ------------------------------------------------------------------ #
    # Chạy toàn bộ thuật toán trên 1 snapshot lịch sử
    # ------------------------------------------------------------------ #
    def _evaluate_all_signals(
        self,
        hist: Sequence[str],
        totals: Sequence[Optional[int]],
        update_online_lr_actual: Optional[str] = None,
    ) -> dict[str, tuple[str, float]]:
        votes: dict[str, tuple[str, float]] = {}

        # 1) 13 phương pháp gốc LC79
        for name, val in analyze_all(hist).items():
            votes[name] = val

        # 2) Theo Cầu specialists
        tc_fns = [
            ("tc_cau_bet", lambda: _tc_cau_bet(hist)),
            ("tc_cau_1_1", lambda: _tc_cau_1_1(hist)),
            ("tc_cau_2_2", lambda: _tc_cau_2_2(hist)),
            ("tc_cau_cyclic", lambda: _tc_cau_cyclic_31_12(hist)),
            ("tc_ema_trend", lambda: _tc_cau_nghieng_ema(hist)),
            ("tc_markov2", lambda: _tc_markov_order(hist, 2)),
            ("tc_markov3", lambda: _tc_markov_order(hist, 3)),
            ("tc_dice_momentum", lambda: _tc_cau_du_an_diem(hist, totals)),
            ("tc_autocorr", lambda: _tc_follow_last_regime(hist)),
            ("tc_recent_dom", lambda: _tc_recent_dominant(hist, 15)),
            ("tc_ngram_decay", lambda: _tc_ngram_weighted_decay(hist)),
        ]
        for name, fn in tc_fns:
            res = fn()
            if res:
                votes[name] = res

        # 3) Bẻ Cầu / Anti-Trap specialists
        bc_fns = [
            ("bc_hazard", lambda: _bc_empirical_hazard(hist)),
            ("bc_max_streak", lambda: _bc_max_streak_exhaustion(hist)),
            ("bc_break_1_1", lambda: _bc_break_cau_1_1(hist)),
            ("bc_zscore15", lambda: _bc_zscore_mean_revert(hist, 15)),
            ("bc_zscore25", lambda: _bc_zscore_mean_revert(hist, 25)),
            ("bc_zscore40", lambda: _bc_zscore_mean_revert(hist, 40)),
            ("bc_dice_extreme", lambda: _bc_dice_extreme_revert(hist, totals)),
            ("bc_pattern_trap", lambda: _bc_pattern_trap_breaker(hist)),
            ("bc_ema_stretch", lambda: _bc_ema_overextension(hist)),
            ("bc_multi_rsi", lambda: _bc_multi_rsi_revert(hist)),
            ("bc_vol_shock", lambda: _bc_volatility_shock_fade(hist, totals)),
            ("bc_anti_crowd", lambda: _bc_anti_crowd_trap(hist)),
            ("bc_entropy_drop", lambda: _bc_entropy_collapse_break(hist)),
            ("bc_choppy_fade", lambda: _bc_choppy_flip_fade(hist)),
            ("bc_mirror_trap", lambda: _bc_mirror_trap(hist)),
        ]
        for name, fn in bc_fns:
            res = fn()
            if res:
                votes[name] = res

        # 4) Online Logistic thuần Python
        lr_res = _online_logistic_predict_and_update(
            self.online_lr_state,
            hist,
            totals,
            actual=update_online_lr_actual,
        )
        if lr_res:
            votes["online_logistic"] = lr_res

        return votes

    def _pool_prob(
        self,
        votes: dict[str, tuple[str, float]],
        category: str,
        last_side: Optional[str] = None,
    ) -> tuple[Optional[float], float, int]:
        """
        Trả (p_tai, total_weight, count) cho 1 nhóm thuật toán.
        Sử dụng linear opinion pool đúng xác suất kèm Bayesian prior ở 0.5 để tránh
        lỗi 1 phiếu yếu 52% bị thổi phồng thành 100% như phép chia tai_s/(tai_s+xiu_s).
        """
        weighted_p = 0.0
        total_w = 0.0
        cnt = 0
        for name, (vote, conf) in votes.items():
            meta = self.algo_meta.get(name)
            if not meta:
                continue
            cat = meta["category"]
            if cat == "hybrid":
                # Tách streak đúng bản chất: cùng chiều phiên trước -> THEO CẦU, ngược chiều -> BẺ CẦU
                is_follow = (last_side is not None and vote == last_side)
                if category == "theo_cau" and not is_follow:
                    continue
                if category == "be_cau" and is_follow:
                    continue
                if category not in ("theo_cau", "be_cau"):
                    continue
            elif cat != category:
                continue

            c = max(0.50, min(0.95, float(conf)))
            p_i = c if vote == "TAI" else (1.0 - c)
            w = float(meta["weight"])
            # Trọng số theo kỹ năng Brier EWMA (tốt hơn 0.25 mới được tăng, tệ hơn thì giảm mạnh)
            b_ewma = float(meta.get("brier_ewma", 0.25))
            skill_mult = max(0.25, min(2.0, 1.0 + (0.25 - b_ewma) * 10.0))
            w_eff = w * skill_mult
            weighted_p += w_eff * p_i
            total_w += w_eff
            cnt += 1
        if cnt == 0 or total_w <= 0:
            return None, 0.0, 0
        # Prior trung tính ở 0.5 giúp pool ít phiếu không nhảy cực đoan 0%/100%
        prior_w = 1.8
        p_tai = (0.5 * prior_w + weighted_p) / (prior_w + total_w)
        return p_tai, total_w, cnt

    def _cores_prob(self, hist: Sequence[str]) -> tuple[Optional[float], float, int]:
        weighted_p = 0.0
        total_w = 0.0
        cnt = 0
        for i in range(1, 36):
            v = _vote_core(i, hist)
            if not v:
                continue
            key = f"core_{i:02d}"
            w = float(self.core_weights.get(key, 1.0))
            ewma = float(self.core_stats.get(key, {}).get("ewma", 0.5))
            # Core bỏ phiếu nhị phân không có confidence -> ánh xạ mềm quanh 0.5 theo EWMA thực tế
            edge = max(0.02, min(0.18, 0.06 + max(0.0, ewma - 0.5) * 0.45))
            p_i = 0.5 + edge if v == "TAI" else 0.5 - edge
            w_eff = w * max(0.25, min(1.8, 1.0 + (ewma - 0.5) * 2.5))
            weighted_p += w_eff * p_i
            total_w += w_eff
            cnt += 1
        if cnt == 0 or total_w <= 0:
            return None, 0.0, 0
        prior_w = 6.0
        p_tai = (0.5 * prior_w + weighted_p) / (prior_w + total_w)
        return p_tai, total_w, cnt

    def _hdx_ml_predict(self) -> dict:
        """Gọi HDX Ultimate AI PredictionEngine (nếu đủ dữ liệu & có sklearn/numpy)."""
        if not self.hdx_engine:
            return {"available": False, "reason": "hdx_engine_unavailable"}
        if not HAS_NUMPY:
            return {"available": False, "reason": "numpy_not_installed"}
        try:
            res = self.hdx_engine.predict(use_cache=True)
            if res.get("trang_thai") == "NO_DATA" or res.get("xac_suat_tai") is None:
                return {
                    "available": False,
                    "reason": res.get("ly_do", "insufficient_data"),
                    "sessions": res.get("so_phien_lich_su", 0),
                }
            p_tai = float(res["xac_suat_tai"]) / 100.0
            oos = (
                (self.hdx_engine.bundle or {})
                .get("metrics", {})
                .get("walk_forward", {})
                .get("ensemble", {})
                or {}
            )
            return {
                "available": True,
                "p_tai": max(0.01, min(0.99, p_tai)),
                "pred": normalize_tx_label(res.get("du_doan")),
                "confidence_label": res.get("do_tin_cay", "THẤP"),
                "status": res.get("trang_thai", "LOW_CONFIDENCE"),
                "version": res.get("model_version", ""),
                "models": res.get("xac_suat_theo_model", {}),
                "weights": res.get("trong_so_model", {}),
                "disagreement": res.get("do_lech_model", 0.0),
                "oos_brier": oos.get("brier"),
                "oos_acc": oos.get("accuracy"),
                "phan_tich": res.get("phan_tich", {}),
            }
        except Exception as exc:
            return {"available": False, "reason": f"{exc.__class__.__name__}: {exc}"}

    # ------------------------------------------------------------------ #
    # Dự đoán tổng hợp siêu VIP
    # ------------------------------------------------------------------ #
    def predict(
        self,
        mode: str = "AUTO_VIP",
        enable_auto_flip: bool = True,
        min_history: int = MIN_TRAIN_VIP,
        use_latest_cache: bool = False,
    ) -> dict:
        if mode not in STRATEGY_MODES:
            mode = "AUTO_VIP"

        with self.lock:
            hist = list(self.history)
            totals = list(self.totals)
            n = len(hist)
            last_sid = self.session_ids[-1] if self.session_ids else None
            pool_snapshot = {k: dict(v) for k, v in self.pool_stats.items()}
            consec_losses = self.consec_ai_losses
            last_flip = self.auto_flip_active
            flip_cd = self.flip_cooldown
            live_brier = self._live_brier()
            live_brier_n = len(self.recent_pred_probs)
            recent_brier = self._live_brier(window=30)
            cache_key = (n, last_sid, mode, 1 if enable_auto_flip else 0, consec_losses, flip_cd)
            if use_latest_cache and cache_key in self._latest_pred_cache:
                return self._latest_pred_cache[cache_key]

        if n < min_history:
            res_nd = {
                "prediction": None,
                "prediction_vi": "NO_DATA",
                "confidence": 0.0,
                "prob_tai": 50.0,
                "prob_xiu": 50.0,
                "raw_prob_tai": 50.0,
                "calibration_factor": 1.0,
                "is_coin_flip_zone": True,
                "engine_version": "SUPER_VIP_V2",
                "mode": mode,
                "regime": detect_regime(hist, totals, 0.5),
                "break_hazard": 50.0,
                "empirical_break_prob": 50.0,
                "auto_flipped": False,
                "flip_reason": "",
                "consec_ai_losses": consec_losses,
                "do_tin_cay": "NONE",
                "trang_thai": "NO_DATA",
                "pools": {},
                "ml_info": {"available": False, "reason": f"Chờ dữ liệu ({n}/{min_history})"},
                "phan_tich": {
                    "xu_huong": f"Cần tối thiểu {min_history} phiên để dự đoán (hiện có {n}).",
                    "tan_freq": "Đang thu thập lịch sử...",
                    "lich_su": f"Hiện có {n}/{min_history} phiên.",
                    "muc_do_bat_dinh": "Chưa đủ dữ liệu.",
                },
                "votes_count": 0,
                "votes_tai": 0,
                "votes_xiu": 0,
                "disagreement": 0.0,
                "top_algos": [],
                "all_votes": [],
                "history_len": n,
                "warning_disagree": False,
                "live_brier": live_brier,
                "last_flip_state": last_flip,
            }
            return res_nd

        last_side = hist[-1] if hist else None
        votes = self._evaluate_all_signals(hist, totals)
        p_tc, w_tc, c_tc = self._pool_prob(votes, "theo_cau", last_side=last_side)
        p_bc, w_bc, c_bc = self._pool_prob(votes, "be_cau", last_side=last_side)
        p_core, w_core, c_core = self._cores_prob(hist)
        p_olr = None
        if "online_logistic" in votes:
            v_lr, conf_lr = votes["online_logistic"]
            p_olr = conf_lr if v_lr == "TAI" else (1.0 - conf_lr)

        ml_info = self._hdx_ml_predict()
        p_ml_hdx = ml_info.get("p_tai") if ml_info.get("available") else None
        if p_ml_hdx is not None and p_olr is not None:
            p_ml = 0.72 * p_ml_hdx + 0.28 * p_olr
        elif p_ml_hdx is not None:
            p_ml = p_ml_hdx
        else:
            p_ml = p_olr

        # Hazard & Regime
        tc_acc = float(pool_snapshot["THEO_CAU"]["ewma"])
        bc_acc = float(pool_snapshot["BE_CAU"]["ewma"])
        break_hazard = compute_break_hazard(hist, totals, tc_acc, bc_acc)
        regime = detect_regime(hist, totals, break_hazard)

        # Điều phối trọng số giữa các Pool theo chế độ & tình trạng cầu
        wt_tc = float(pool_snapshot["THEO_CAU"]["weight"])
        wt_bc = float(pool_snapshot["BE_CAU"]["weight"])
        wt_core = float(pool_snapshot["CORE_35"]["weight"]) * 0.55
        wt_ml = float(pool_snapshot["ML_HDX"]["weight"]) * (1.25 if ml_info.get("available") else 0.80)

        if mode == "THEO_CAU":
            wt_tc *= 2.6
            wt_bc *= 0.35
            wt_core *= 0.80
            wt_ml *= 1.0
        elif mode == "BE_CAU":
            wt_tc *= 0.30
            wt_bc *= 2.8
            wt_core *= 0.65
            wt_ml *= 0.90
        else:  # AUTO_VIP hoặc HYBRID_CONTRARIAN
            rc = regime["code"]
            if rc == "HIGH_VOLATILITY_TRAP":
                wt_bc *= 2.0
                wt_tc *= 0.55
            elif rc == "CHOP_BREAK":
                wt_bc *= 1.50
                wt_tc *= 0.80
            elif rc == "BET_TREND":
                wt_tc *= 1.55
                wt_bc *= 0.75 + break_hazard * 0.55
            elif rc == "PINGPONG_11":
                wt_tc *= 1.30
                wt_bc *= 1.15
            elif rc == "PAIR_22":
                wt_tc *= 1.35
                wt_bc *= 0.90

            # Boost mềm liên tục theo break_hazard
            wt_bc *= 0.72 + break_hazard * 0.90
            wt_tc *= 1.28 - break_hazard * 0.55

        # Gom xác suất có trọng số
        components: list[tuple[str, float, float]] = []
        if p_tc is not None:
            components.append(("THEO_CAU", p_tc, wt_tc))
        if p_bc is not None:
            components.append(("BE_CAU", p_bc, wt_bc))
        if p_core is not None:
            components.append(("CORE_35", p_core, wt_core))
        if p_ml is not None:
            components.append(("ML_HDX", p_ml, wt_ml))

        if not components:
            p_raw = 0.5
            disagreement = 0.0
        else:
            sum_w = sum(w for _, _, w in components)
            p_raw = sum(p * w for _, p, w in components) / max(sum_w, 1e-9)
            disagreement = math.sqrt(
                sum(w * ((p - p_raw) ** 2) for _, p, w in components) / max(sum_w, 1e-9)
            )

        # Kiểm tra độ đối kháng THẬT giữa THEO_CAU và BE_CAU (tránh cảnh báo giả trên nhiễu nhẹ)
        pool_conflict = (
            p_tc is not None
            and p_bc is not None
            and (
                (p_tc >= 0.58 and p_bc <= 0.42)
                or (p_tc <= 0.42 and p_bc >= 0.58)
            )
        )

        # Cơ chế Anti-Bịp / Auto-Flip có cooldown tránh lật qua lật lại liên tục
        p_tai = p_raw
        auto_flipped = False
        flip_reason = ""
        if enable_auto_flip and flip_cd == 0 and mode in ("HYBRID_CONTRARIAN", "AUTO_VIP"):
            if mode == "HYBRID_CONTRARIAN" and consec_losses >= 2:
                auto_flipped = True
                flip_reason = f"Đảo ngược chống bịp sau {consec_losses} tay thua liên tiếp"
            elif mode == "AUTO_VIP" and consec_losses >= 3 and break_hazard >= 0.64:
                auto_flipped = True
                flip_reason = f"Tự đảo cầu vì thua {consec_losses} tay & hazard {break_hazard*100:.0f}%"

        if auto_flipped:
            p_tai = 1.0 - p_tai

        # Hiệu chỉnh xác suất (Brier Calibration Shrinkage):
        # Dùng cả OOS Brier (nếu có ML) lẫn Live Brier thực tế để chặn tự tin ảo 85%-90% trên cầu nhiễu
        cal_factor = 1.0
        oos_brier = ml_info.get("oos_brier")
        eff_brier = None
        if oos_brier is not None and live_brier is not None and live_brier_n >= 12:
            eff_brier = max(float(oos_brier), float(recent_brier if recent_brier is not None else live_brier))
        elif oos_brier is not None:
            eff_brier = float(oos_brier)
        elif live_brier is not None and live_brier_n >= 12:
            eff_brier = float(recent_brier if recent_brier is not None else live_brier)

        if eff_brier is not None and eff_brier > 0.245:
            cal_factor = max(0.32, 1.0 - (eff_brier - 0.245) * 9.5)

        # Co nhẹ thêm khi lịch sử còn ngắn (< 30 phiên) để tránh nhảy 85% từ vài mẫu đầu
        sample_damp = min(1.0, max(0.65, n / 30.0))
        # Co nhẹ khi các nhóm mâu thuẫn mạnh
        disagree_damp = max(0.60, 1.0 - max(0.0, disagreement - 0.08) * 2.0)

        total_damp = cal_factor * sample_damp * disagree_damp
        p_tai = 0.5 + (p_tai - 0.5) * total_damp

        p_tai = max(0.08, min(0.92, p_tai))
        p_xiu = 1.0 - p_tai
        pred = "TAI" if p_tai >= 0.5 else "XIU"
        conf = round(max(p_tai, p_xiu), 4)
        is_coin_flip_zone = (eff_brier is not None and eff_brier >= COIN_FLIP_BRIER) or (abs(p_tai - 0.5) < 0.03)

        # Đánh giá độ tin cậy trung thực
        warning_disagree = pool_conflict or disagreement > max(ENSEMBLE_DISAGREEMENT_MAX, 0.14)
        if conf >= CONFIDENCE_HIGH and not warning_disagree and not (eff_brier is not None and eff_brier >= COIN_FLIP_BRIER):
            do_tin_cay = "CAO"
            trang_thai = "OK"
        elif conf >= CONFIDENCE_MEDIUM and not warning_disagree:
            do_tin_cay = "TRUNG BÌNH"
            trang_thai = "OK"
        elif conf >= CONFIDENCE_MEDIUM:
            do_tin_cay = "TRUNG BÌNH"
            trang_thai = "LOW_CONFIDENCE"
        else:
            do_tin_cay = "THẤP"
            trang_thai = "LOW_CONFIDENCE"

        # Đếm phiếu tất cả thuật toán
        votes_tai = sum(1 for v, _ in votes.values() if v == "TAI")
        votes_xiu = sum(1 for v, _ in votes.values() if v == "XIU")

        # Bảng chi tiết từng thuật toán
        all_votes_list = []
        for name, (vote, vconf) in votes.items():
            meta = self.algo_meta.get(name, {"category": "other", "weight": 1.0, "wins": 0, "total": 0, "ewma": 0.5})
            wr = round(meta["wins"] / meta["total"] * 100.0, 1) if meta["total"] else 0.0
            all_votes_list.append(
                {
                    "name": name,
                    "category": meta["category"],
                    "vote": vote,
                    "conf": round(vconf * 100.0, 1),
                    "weight": round(meta["weight"], 2),
                    "ewma": round(meta["ewma"] * 100.0, 1),
                    "wins": meta["wins"],
                    "total": meta["total"],
                    "win_rate": wr,
                }
            )
        all_votes_list.sort(key=lambda x: (x["ewma"] * 0.6 + x["weight"] * 12.0), reverse=True)

        # Top 12 thuật toán/core
        top_algos = all_votes_list[:12]

        # Phân tích tiếng Việt rõ ràng
        r20 = hist[-20:].count("TAI") / max(1, len(hist[-20:]))
        r50 = hist[-50:].count("TAI") / max(1, len(hist[-50:]))
        cur_len, cur_side = _cur_run_info(hist)
        hz_cur = _empirical_break_hazard(hist, cur_len)
        trend_txt = (
            f"Trạng thái: {regime['label']}. Chuỗi hiện tại: {cur_len} {to_vi_label(cur_side) or '-'}. "
            f"Nguy cơ bẻ cầu: {break_hazard * 100:.1f}% (xác suất gãy thực nghiệm ở tay {cur_len}: {hz_cur * 100:.1f}%)."
        )
        if auto_flipped:
            trend_txt += f" [ANTI-BỊP: {flip_reason}]"

        freq_txt = (
            f"20 phiên: TÀI {r20*100:.1f}% / XỈU {(1-r20)*100:.1f}% | "
            f"50 phiên: TÀI {r50*100:.1f}% / XỈU {(1-r50)*100:.1f}% | "
            f"Tỷ lệ đổi cầu 14 phiên: {regime['switch_rate']*100:.1f}%."
        )

        pool_parts = []
        if p_tc is not None:
            pool_parts.append(f"Theo Cầu: {p_tc*100:.1f}% TÀI ({c_tc} algos)")
        if p_bc is not None:
            pool_parts.append(f"Bẻ Cầu: {p_bc*100:.1f}% TÀI ({c_bc} algos)")
        if p_core is not None:
            pool_parts.append(f"35 Cores: {p_core*100:.1f}% TÀI ({c_core} cores)")
        if p_ml is not None:
            lbl_ml = "HDX ML+LR" if ml_info.get("available") else "Online LR"
            pool_parts.append(f"{lbl_ml}: {p_ml*100:.1f}% TÀI")
        lich_su_txt = " | ".join(pool_parts) + f". Đã tích lũy {n} phiên."

        bat_dinh_txt = (
            f"Độ tin cậy: {do_tin_cay} (Lệch giữa các nhóm: {disagreement*100:.1f}%, "
            f"Phiếu: {votes_tai} TÀI vs {votes_xiu} XỈU, Hệ số hiệu chỉnh Brier: {total_damp:.2f}"
            + (f", Brier live: {live_brier:.4f}" if live_brier is not None else "")
            + ")."
        )
        if eff_brier is not None and eff_brier >= COIN_FLIP_BRIER:
            bat_dinh_txt += " ℹ Brier ≥ 0.25: dữ liệu hiện tại gần ngẫu nhiên, engine đã tự co xác suất về 50% để tránh tự tin ảo."
        if warning_disagree:
            bat_dinh_txt += " ⚠ Nhóm Theo Cầu và Bẻ Cầu đang đối nghịch mạnh — cân nhắc hạ cược hoặc nghỉ."

        result = {
            "prediction": pred,
            "prediction_vi": to_vi_label(pred),
            "confidence": conf,
            "prob_tai": round(p_tai * 100.0, 2),
            "prob_xiu": round(p_xiu * 100.0, 2),
            "raw_prob_tai": round(p_raw * 100.0, 2),
            "calibration_factor": round(total_damp, 3),
            "is_coin_flip_zone": is_coin_flip_zone,
            "engine_version": "SUPER_VIP_V2",
            "mode": mode,
            "regime": regime,
            "break_hazard": round(break_hazard * 100.0, 1),
            "empirical_break_prob": round(hz_cur * 100.0, 1),
            "auto_flipped": auto_flipped,
            "flip_reason": flip_reason,
            "consec_ai_losses": consec_losses,
            "do_tin_cay": do_tin_cay,
            "trang_thai": trang_thai,
            "warning_disagree": warning_disagree,
            "pools": {
                "THEO_CAU": {
                    "prob_tai": round(p_tc * 100.0, 1) if p_tc is not None else None,
                    "weight": round(wt_tc, 3),
                    "count": c_tc,
                    "ewma": round(pool_snapshot["THEO_CAU"]["ewma"] * 100.0, 1),
                },
                "BE_CAU": {
                    "prob_tai": round(p_bc * 100.0, 1) if p_bc is not None else None,
                    "weight": round(wt_bc, 3),
                    "count": c_bc,
                    "ewma": round(pool_snapshot["BE_CAU"]["ewma"] * 100.0, 1),
                },
                "CORE_35": {
                    "prob_tai": round(p_core * 100.0, 1) if p_core is not None else None,
                    "weight": round(wt_core, 3),
                    "count": c_core,
                    "ewma": round(pool_snapshot["CORE_35"]["ewma"] * 100.0, 1),
                },
                "ML_HDX": {
                    "prob_tai": round(p_ml * 100.0, 1) if p_ml is not None else None,
                    "weight": round(wt_ml, 3),
                    "count": len(ml_info.get("models", {})) + (1 if p_olr is not None else 0),
                    "ewma": round(pool_snapshot["ML_HDX"]["ewma"] * 100.0, 1),
                },
            },
            "ml_info": ml_info,
            "phan_tich": {
                "xu_huong": trend_txt,
                "tan_freq": freq_txt,
                "lich_su": lich_su_txt,
                "muc_do_bat_dinh": bat_dinh_txt,
            },
            "votes_count": len(votes),
            "votes_tai": votes_tai,
            "votes_xiu": votes_xiu,
            "disagreement": round(disagreement * 100.0, 2),
            "top_algos": top_algos,
            "all_votes": all_votes_list,
            "history_len": n,
            "live_brier": live_brier,
            "last_flip_state": auto_flipped,
        }
        with self.lock:
            self._latest_pred_cache[cache_key] = result
            if len(self._latest_pred_cache) > 64:
                self._latest_pred_cache.clear()
                self._latest_pred_cache[cache_key] = result
        return result

    def get_cached_prediction(
        self,
        sid,
        mode: str = "AUTO_VIP",
        enable_auto_flip: bool = True,
    ) -> dict:
        key = f"{sid}:{mode}:{1 if enable_auto_flip else 0}"
        with self.lock:
            if key in self.prediction_cache:
                return self.prediction_cache[key]
        res = self.predict(mode=mode, enable_auto_flip=enable_auto_flip)
        with self.lock:
            self.prediction_cache[key] = res
            if res.get("auto_flipped"):
                self.auto_flip_active = True
                self.flip_cooldown = 1
            else:
                self.auto_flip_active = False
            if len(self.prediction_cache) > 600:
                for k in list(self.prediction_cache.keys())[:150]:
                    self.prediction_cache.pop(k, None)
        return res

    # ------------------------------------------------------------------ #
    # Ghi nhận kết quả & tự cập nhật trọng số (Online Learning)
    # ------------------------------------------------------------------ #
    def record_result(
        self,
        sid,
        result: str,
        pred: Optional[str] = None,
        dices: Optional[Sequence[int]] = None,
        total: Optional[int] = None,
        prob_tai: Optional[float] = None,
        source: str = "live",
    ) -> bool:
        lbl = normalize_tx_label(result)
        if lbl not in ("TAI", "XIU"):
            return False

        dice_tuple = None
        if dices and len(dices) == 3:
            try:
                vals = [int(x) for x in dices]
                if all(1 <= v <= 6 for v in vals):
                    dice_tuple = (vals[0], vals[1], vals[2])
                    if total is None:
                        total = sum(vals)
            except (TypeError, ValueError):
                dice_tuple = None

        if total is None:
            total = 12 if lbl == "TAI" else 9

        sid_str = str(sid) if sid is not None else str(int(time.time() * 1000))
        try:
            sid_int = int(sid_str)
        except (TypeError, ValueError):
            sid_int = int(time.time() * 1000)

        with self.lock:
            if sid_str in self.seen_sessions:
                return False
            self.seen_sessions.add(sid_str)

            prev_hist = list(self.history)
            prev_totals = list(self.totals)

            if self.flip_cooldown > 0:
                self.flip_cooldown -= 1

            # Cập nhật thống kê dự đoán thực tế
            norm_pred = normalize_tx_label(pred)
            if norm_pred in ("TAI", "XIU"):
                won = 1 if norm_pred == lbl else 0
                self.ai_stats["total"] += 1
                self.ai_stats["correct"] += won
                self.ai_stats["recent_results"].append(won)
                if len(self.ai_stats["recent_results"]) > 200:
                    self.ai_stats["recent_results"] = self.ai_stats["recent_results"][-200:]
                if won:
                    self.consec_ai_losses = 0
                else:
                    self.consec_ai_losses += 1
                if prob_tai is not None:
                    p_norm = float(prob_tai)
                    if p_norm > 1.0:
                        p_norm /= 100.0
                    self.recent_pred_probs.append((max(0.0, min(1.0, p_norm)), 1 if lbl == "TAI" else 0))
                    if len(self.recent_pred_probs) > 300:
                        self.recent_pred_probs = self.recent_pred_probs[-300:]

            # Thêm kết quả mới
            self.history.append(lbl)
            self.totals.append(int(total))
            self.dices.append(dice_tuple)
            self.session_ids.append(sid_int)
            if len(self.history) > self.max_history:
                del self.history[: -self.max_history]
                del self.totals[: -self.max_history]
                del self.dices[: -self.max_history]
                del self.session_ids[: -self.max_history]

            # Online update trọng số tất cả thuật toán trên dữ liệu TRƯỚC phiên này (chống leakage)
            if len(prev_hist) >= 6:
                self._online_update_locked(prev_hist, prev_totals, lbl)
            self._latest_pred_cache.clear()

        # Đồng bộ SQLite & kích hoạt auto-retrain ML ở background
        if self.hdx_engine is not None:
            try:
                rec = SessionRecord(
                    session_id=sid_int,
                    result_raw="".join(str(x) for x in dice_tuple) if dice_tuple else str(total),
                    total=int(total),
                    result=to_vi_label(lbl) or RESULT_TAI,
                    dice=dice_tuple,
                    ts=int(time.time() * 1000),
                    time_str=time.strftime("%Y-%m-%d %H:%M:%S"),
                    source=source,
                )
                self.hdx_engine.record_result(rec)
            except Exception:
                pass

        return True

    def _online_update_locked(self, prev_hist: list[str], prev_totals: list[Optional[int]], actual: str) -> None:
        alpha = 0.12  # tốc độ học EWMA cân bằng, ít nhiễu hơn
        y_tai = 1.0 if actual == "TAI" else 0.0

        # 1) Cập nhật 35 Core LC79 gốc (đối xứng + kéo nhẹ về 1.0, KHÔNG tự trôi lên 5.0 trên nhiễu)
        c_tai_p = 0.0
        c_w_sum = 0.0
        for i in range(1, 36):
            key = f"core_{i:02d}"
            v = _vote_core(i, prev_hist)
            if not v:
                continue
            ok = 1.0 if v == actual else 0.0
            st = self.core_stats[key]
            st["total"] += 1
            st["wins"] += int(ok)
            st["ewma"] = (1.0 - alpha) * st["ewma"] + alpha * ok
            w_prev = self.core_weights[key]
            w_new = 0.97 * w_prev + 0.03 * 1.0 + (0.04 if ok else -0.04)
            self.core_weights[key] = max(0.15, min(3.0, w_new))
            c_tai_p += self.core_weights[key] * (0.58 if v == "TAI" else 0.42)
            c_w_sum += self.core_weights[key]

        # 2) Cập nhật mọi thuật toán theo strictly-proper Brier skill (tránh thưởng ảo cho dự đoán quá tự tin sai)
        votes = self._evaluate_all_signals(prev_hist, prev_totals, update_online_lr_actual=None)
        for name, (vote, conf) in votes.items():
            meta = self.algo_meta.get(name)
            if not meta:
                continue
            c = max(0.50, min(0.95, float(conf)))
            p_tai_i = c if vote == "TAI" else (1.0 - c)
            brier_i = (p_tai_i - y_tai) ** 2
            ok = 1.0 if vote == actual else 0.0
            meta["total"] += 1
            meta["wins"] += int(ok)
            meta["ewma"] = (1.0 - alpha) * meta["ewma"] + alpha * ok
            meta["brier_ewma"] = (1.0 - alpha) * float(meta.get("brier_ewma", 0.25)) + alpha * brier_i
            # Coin flip (0.5 -> Brier 0.25) cho skill = 0.0 => không tự trôi tăng trọng số trên nhiễu
            skill = 0.25 - brier_i
            bw = meta["base_weight"]
            decayed = 0.98 * meta["weight"] + 0.02 * bw
            meta["weight"] = max(bw * 0.20, min(bw * 2.5, decayed * math.exp(0.45 * skill)))

        # 3) Cập nhật Online Logistic bằng nhãn thực (chỉ update, không tính feature thừa)
        _online_logistic_predict_and_update(
            self.online_lr_state,
            prev_hist + [actual],
            prev_totals + [None],
            actual=actual,
            update_only=True,
        )

        # 4) Cập nhật Pool Stats (EWMA + Brier EWMA -> trọng số đối xứng quanh 0.25)
        last_side = prev_hist[-1] if prev_hist else None
        p_tc, _, _ = self._pool_prob(votes, "theo_cau", last_side=last_side)
        p_bc, _, _ = self._pool_prob(votes, "be_cau", last_side=last_side)
        p_core = (0.5 * 6.0 + c_tai_p) / (6.0 + c_w_sum) if c_w_sum > 0 else None
        p_ml = None
        if "online_logistic" in votes:
            vl, cl = votes["online_logistic"]
            p_ml = cl if vl == "TAI" else (1.0 - cl)

        for pname, pval in (("THEO_CAU", p_tc), ("BE_CAU", p_bc), ("CORE_35", p_core), ("ML_HDX", p_ml)):
            if pval is None:
                continue
            ppred = "TAI" if pval >= 0.5 else "XIU"
            ok = 1.0 if ppred == actual else 0.0
            b_pool = (float(pval) - y_tai) ** 2
            ps = self.pool_stats[pname]
            ps["total"] += 1
            ps["wins"] += int(ok)
            ps["ewma"] = (1.0 - 0.14) * ps["ewma"] + 0.14 * ok
            ps["brier_ewma"] = (1.0 - 0.14) * float(ps.get("brier_ewma", 0.25)) + 0.14 * b_pool
            # Trọng số pool tăng khi Brier < 0.25 và giảm khi Brier > 0.25
            ps["weight"] = max(0.35, min(2.4, 1.0 + (0.25 - ps["brier_ewma"]) * 12.0))

    def _live_brier(self, window: Optional[int] = None) -> Optional[float]:
        rows = self.recent_pred_probs[-window:] if window else self.recent_pred_probs
        if len(rows) < 5:
            return None
        b = sum((p - y) ** 2 for p, y in rows) / len(rows)
        return round(b, 4)

    def get_snapshot(self, limit: int = 50) -> dict:
        with self.lock:
            hist = list(self.history[-limit:])
            tots = list(self.totals[-limit:])
            dices = [list(d) if d else None for d in self.dices[-limit:]]
            ai_stats = dict(self.ai_stats)
            recent = ai_stats.pop("recent_results", [])
            top_cores = sorted(self.core_weights.items(), key=lambda x: x[1], reverse=True)[:10]
            top_cores_detail = [
                {
                    "name": k,
                    "weight": round(v, 2),
                    "ewma": round(self.core_stats[k]["ewma"] * 100.0, 1),
                    "wins": self.core_stats[k]["wins"],
                    "total": self.core_stats[k]["total"],
                }
                for k, v in top_cores
            ]
            pool_copy = {
                k: {
                    "wins": v["wins"],
                    "total": v["total"],
                    "ewma": round(v["ewma"] * 100.0, 1),
                    "weight": round(v["weight"], 2),
                }
                for k, v in self.pool_stats.items()
            }
            live_brier = self._live_brier()
            consec_losses = self.consec_ai_losses
            total_hist = len(self.history)

        recent20_acc = round(sum(recent[-20:]) / len(recent[-20:]) * 100.0, 1) if recent else 0.0
        ai_acc = round(ai_stats["correct"] / ai_stats["total"] * 100.0, 1) if ai_stats["total"] else 0.0
        return {
            "history": hist,
            "totals": tots,
            "dices": dices,
            "total_history": total_hist,
            "ai_correct": ai_stats["correct"],
            "ai_total": ai_stats["total"],
            "ai_accuracy": ai_acc,
            "recent20_accuracy": recent20_acc,
            "live_brier": live_brier,
            "consec_ai_losses": consec_losses,
            "ai_weights_top": [(k, round(v, 2)) for k, v in top_cores],
            "top_cores_detail": top_cores_detail,
            "pool_stats": pool_copy,
            "hdx_status": self.hdx_engine.status() if self.hdx_engine else None,
            "hdx_init_error": self.hdx_init_error,
            "has_numpy": HAS_NUMPY,
            "has_joblib": HAS_JOBLIB,
        }

    def retrain_ml(self, force_activate: bool = True) -> dict:
        if not self.hdx_engine:
            return {"ok": False, "error": "HDX engine chưa sẵn sàng"}
        if not HAS_NUMPY:
            return {"ok": False, "error": "Chưa cài numpy/scikit-learn để huấn luyện ML (hãy chạy: pip install numpy pandas scikit-learn joblib xgboost lightgbm catboost)"}
        try:
            res = self.hdx_engine.train(force_activate=force_activate, verbose=False)
            with self.lock:
                self.prediction_cache.clear()
            return {"ok": True, **res}
        except Exception as exc:
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}

    def get_metrics(self) -> dict:
        if not self.hdx_history:
            return {"overall": {"n": 0}, "live_brier": self._live_brier()}
        rows = self.hdx_history.evaluated_predictions()
        res = evaluate_predictions(rows) if HAS_NUMPY else {"note": "Cần cài numpy để tính đầy đủ Brier/AUC/Calibration.", "n_rows": len(rows)}
        res["live_stats"] = {
            "ai_correct": self.ai_stats["correct"],
            "ai_total": self.ai_stats["total"],
            "live_brier": self._live_brier(),
            "pool_stats": self.pool_stats,
        }
        return res

    def export_history(self) -> dict:
        if self.hdx_history:
            return {"count": self.hdx_history.count_sessions(), "sessions": self.hdx_history.export_sessions()}
        with self.lock:
            return {
                "count": len(self.history),
                "sessions": [
                    {
                        "sessionId": self.session_ids[i],
                        "result": self.history[i],
                        "sum": self.totals[i],
                        "dice": list(self.dices[i]) if self.dices[i] else None,
                    }
                    for i in range(len(self.history))
                ],
            }


# =========================================================================== #
# SECTION 17: SINGLETON & COMPATIBILITY FUNCTIONS CHO MAIN.PY CŨ
# =========================================================================== #
VIP_ENGINE: Optional[SuperVIPPredictor] = None
_VIP_INIT_LOCK = threading.Lock()


def get_vip_engine() -> SuperVIPPredictor:
    global VIP_ENGINE
    if VIP_ENGINE is None:
        with _VIP_INIT_LOCK:
            if VIP_ENGINE is None:
                VIP_ENGINE = SuperVIPPredictor()
    return VIP_ENGINE


def make_prediction_vip(mode: str = "AUTO_VIP", enable_auto_flip: bool = True) -> tuple[Optional[str], float]:
    res = get_vip_engine().predict(mode=mode, enable_auto_flip=enable_auto_flip)
    return res["prediction"], float(res["confidence"])


def update_ai_weights(result: str) -> None:
    eng = get_vip_engine()
    with eng.lock:
        if len(eng.history) >= 7:
            eng._online_update_locked(eng.history[:-1], eng.totals[:-1], normalize_tx_label(result) or "TAI")


def get_cached_prediction(sid, mode: str = "AUTO_VIP", enable_auto_flip: bool = True) -> tuple[Optional[str], float]:
    res = get_vip_engine().get_cached_prediction(sid, mode=mode, enable_auto_flip=enable_auto_flip)
    return res["prediction"], float(res["confidence"])


def record_result(sid, result: str, pred: Optional[str] = None, dices=None, total=None, prob_tai=None, source: str = "live") -> bool:
    return get_vip_engine().record_result(sid, result, pred=pred, dices=dices, total=total, prob_tai=prob_tai, source=source)


def _algo_self_test() -> None:
    """Chạy mô phỏng 3 kịch bản (bệt, 1-1, hay bẻ cầu) để kiểm tra engine hoạt động chuẩn."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        eng = SuperVIPPredictor(db_path=Path(tmp) / "test.db", model_dir=Path(tmp) / "models")
        scenarios = {
            "BET_TREND": ["TAI", "TAI", "TAI", "TAI", "XIU", "XIU", "XIU", "XIU", "TAI", "TAI", "TAI", "TAI", "XIU", "XIU", "XIU", "XIU", "TAI", "TAI", "TAI", "TAI"],
            "PINGPONG_11": ["TAI", "XIU"] * 12,
            "TRAP_BREAK_4": ["TAI", "TAI", "TAI", "TAI", "XIU", "XIU", "XIU", "XIU", "TAI", "TAI", "TAI", "TAI", "XIU", "XIU", "XIU", "XIU", "TAI", "TAI", "TAI"],
        }
        print("=== HDX SUPER VIP ALGO SELF-TEST ===")
        print(f"HAS_NUMPY={HAS_NUMPY} | HAS_JOBLIB={HAS_JOBLIB}")
        print(f"Total algos in meta: {len(eng.algo_meta)} + 35 LC79 Cores + HDX ML ({list(ALL_MODEL_NAMES)})")
        for sname, seq in scenarios.items():
            eng2 = SuperVIPPredictor(db_path=Path(tmp) / f"{sname}.db", model_dir=Path(tmp) / "m")
            for idx, r in enumerate(seq):
                pred_obj = eng2.predict(mode="AUTO_VIP")
                d = [5, 4, 4] if r == "TAI" else [2, 3, 2]
                eng2.record_result(1000 + idx, r, pred=pred_obj["prediction"], dices=d, total=sum(d), prob_tai=pred_obj["prob_tai"], source="selftest")
            final_pred = eng2.predict(mode="AUTO_VIP")
            snap = eng2.get_snapshot()
            print(
                f"[{sname:14s}] Regime={final_pred['regime']['code']:20s} | "
                f"Pred={final_pred['prediction']} ({final_pred['confidence']*100:.1f}%) | "
                f"Hazard={final_pred['break_hazard']}% | "
                f"Votes={final_pred['votes_tai']}T/{final_pred['votes_xiu']}X ({final_pred['votes_count']}) | "
                f"Acc={snap['ai_accuracy']}%"
            )
        print("=== SELF-TEST OK ===")


def _algo_cli() -> None:
    parser = argparse.ArgumentParser(description="HDX SUPER VIP ALGO (Merged All-in-One)")
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm thử nhanh 3 kịch bản cầu")
    parser.add_argument("--train", action="store_true", help="Huấn luyện ensemble ML từ SQLite")
    parser.add_argument("--json", default=None, help="File JSON lịch sử để import")
    parser.add_argument("--predict", action="store_true", help="In dự đoán JSON")
    parser.add_argument("--mode", default="AUTO_VIP", choices=STRATEGY_MODES)
    parser.add_argument("--force-activate", action="store_true")
    parser.add_argument("--db", default=None)
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()

    if args.self_test:
        _algo_self_test()
        return

    eng = SuperVIPPredictor(db_path=args.db or DB_PATH, model_dir=args.model_dir or MODEL_DIR)
    if args.json and eng.hdx_engine:
        data = json.loads(Path(args.json).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("sessions") or data.get("data") or data.get("history") or []
        res = eng.hdx_engine.import_sessions(data)
        print(f"[import] thêm {res['added']} phiên (tổng {res['sessions_total']})")

    if args.train:
        res = eng.retrain_ml(force_activate=args.force_activate)
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        return

    if args.predict:
        print(json.dumps(eng.predict(mode=args.mode), ensure_ascii=False, indent=2, default=str))
        return

    _algo_self_test()


if __name__ == "__main__":
    _algo_cli()


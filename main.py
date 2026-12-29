"""
main.py – LC79 Multi-User Auto Bet Dashboard + HDX SUPER VIP AI Backend
======================================================================
Đã tách sạch thành 3 file:
  - algo.py    : Toàn bộ thuật toán gộp (KHÔNG rút gọn): HDX Ultimate AI + 35 Cores + 13 LC79
                 + 11 Theo Cầu + 15 Bẻ Cầu/Anti-Trap + Online Logistic + Regime Switch
  - main.py    : Flask API + Socket.IO WebSocket client + quản lý phiên & auto-bet
  - index.html : Giao diện dashboard đầy đủ
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path

import requests
import socketio
from flask import Flask, jsonify, request, send_file, session

import algo

_REQUIRED_ALGO_ATTRS = (
    "MAX_HISTORY_VIP",
    "MIN_TRAIN_VIP",
    "STRATEGY_MODES",
    "get_vip_engine",
    "normalize_tx_label",
    "HAS_NUMPY",
    "HAS_JOBLIB",
)
_missing_algo_attrs = [a for a in _REQUIRED_ALGO_ATTRS if not hasattr(algo, a)]
if _missing_algo_attrs:
    _algo_path = getattr(algo, "__file__", "unknown")
    _algo_size = Path(_algo_path).stat().st_size if _algo_path != "unknown" and Path(_algo_path).exists() else -1
    raise RuntimeError(
        f"File algo.py đang dùng trên server bị cũ hoặc chưa upload đầy đủ! "
        f"path={_algo_path} size={_algo_size} bytes | thiếu={_missing_algo_attrs}. "
        f"Hãy upload/push lại đúng file algo.py mới."
    )

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
USER_STATE_FILE = DATA_DIR / "user_states.json"

app = Flask(__name__)
app.secret_key = os.environ.get("LC79_SECRET_KEY", "LC79_SECRET_KEY_CHANGE_ME_IN_PROD_2025_v3")
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)

# ==========================================================
# ⚙️ CONFIG
# ==========================================================
COLLECTOR_USER = os.environ.get("LC79_COLLECTOR_USER", "HuyDaiXuLC79")
COLLECTOR_PASS = os.environ.get("LC79_COLLECTOR_PASS", "GiaHuy2011@")
WS_URL = os.environ.get("LC79_WS_URL", "https://wtxmd52.tele68.com")
WS_PATH = os.environ.get("LC79_WS_PATH", "txmd5/")
WS_NAMESPACE = os.environ.get("LC79_WS_NAMESPACE", "/txmd5")
RECONNECT_DELAY = 8
LOGIN_DELAY = 15
MAX_HISTORY = algo.MAX_HISTORY_VIP
MAX_BET_HIST = 200
MIN_TRAIN = algo.MIN_TRAIN_VIP
DISABLE_BG = os.environ.get("LC79_DISABLE_BG", "0") == "1"

# Khởi tạo engine thuật toán tổng hợp từ algo.py
VIP = algo.get_vip_engine()

# ==========================================================
# 🌐 PER-USER STATE & PERSISTENT BACKGROUND WORKERS
#    - Key theo username (lowercase), không theo UUID ngẫu nhiên
#    - Đóng tab / đổi trình duyệt / login lại KHÔNG làm ngừng auto
#    - Chỉ khi bấm TẮT auto hoặc ĐĂNG XUẤT mới ngừng
#    - Mật khẩu/JWT chỉ giữ trong RAM, KHÔNG ghi ra file JSON
# ==========================================================
USER_LOCK = threading.RLock()
PERSIST_LOCK = threading.Lock()
USER_STATES: dict[str, dict] = {}
USER_SOCKETS: dict[str, socketio.Client] = {}
USER_WORKERS: dict[str, dict] = {}

PERSIST_FIELDS = (
    "username",
    "nickname",
    "balance",
    "prev_balance",
    "auto_bet",
    "base_bet",
    "max_losses",
    "min_confidence",
    "strategy_mode",
    "enable_auto_flip",
    "skip_on_disagree",
    "consecutive_losses",
    "auto_paused",
    "paper_bets",
    "paper_wins",
    "bet_history",
    "profit_curve",
    "events",
    "total_wagered",
    "total_profit",
    "total_wins",
    "total_losses",
    "best_streak",
    "worst_streak",
    "cur_streak",
)

BG_STATE = {"logged_in": False, "ws_connected": False, "ws_error": None, "nickname": None}
BG_SOCKET: dict = {"sio": None}


def _load_all_saved_users() -> dict[str, dict]:
    if not USER_STATE_FILE.exists():
        return {}
    try:
        data = json.loads(USER_STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_user_state_to_disk(acc_key: str, st: dict) -> None:
    """Lưu cấu hình & thống kê (KHÔNG lưu password/token) xuống JSON."""
    payload = {k: st.get(k) for k in PERSIST_FIELDS if k in st}
    with PERSIST_LOCK:
        try:
            all_data = _load_all_saved_users()
            all_data[acc_key] = payload
            tmp = USER_STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(all_data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(USER_STATE_FILE)
        except Exception as e:
            log(f"⚠️ Không lưu được user_states.json: {e}")


def log(msg: str) -> None:
    print(f"[SRV] {msg}", flush=True)


def ulog(uid: str, msg: str) -> None:
    with USER_LOCK:
        st = USER_STATES.get(uid)
        if st:
            st["events"].append({"t": time.time(), "msg": msg})
            if len(st["events"]) > 80:
                st["events"] = st["events"][-80:]


def new_user_state(nickname: str, balance: float, username: str) -> dict:
    return {
        "username": username,
        "nickname": nickname,
        "balance": balance,
        "prev_balance": balance,
        "ws_connected": False,
        "ws_error": None,
        "worker_running": False,
        "reconnect_count": 0,
        "started_at": time.time(),
        "last_heartbeat": time.time(),
        "current_session": None,
        "current_state": None,
        "current_prediction": None,
        "current_confidence": 0.0,
        "current_prob_tai": 50.0,
        "current_pred_detail": None,
        "current_result": None,
        "has_bet_this_session": False,
        "waiting_for_result": False,
        "pending_bet": None,
        "bet_confirmed": False,
        "bet_retries": 0,
        "last_skip_reason": "",
        "last_skip_sid": None,
        "last_tick_state": None,
        "last_tick_countdown": None,
        "last_bet_status": None,
        "last_bet_error": None,
        "last_bet_sid": None,
        "current_bet": 0,
        "auto_bet": False,
        "base_bet": 10000,
        "max_losses": 3,
        "consecutive_losses": 0,
        "auto_paused": False,
        "min_confidence": 0.55,
        # Cài đặt chiến thuật mới (Theo Cầu / Bẻ Cầu / Auto VIP / Đảo Cầu chống bịp)
        "strategy_mode": "AUTO_VIP",
        "enable_auto_flip": True,
        "skip_on_disagree": False,
        "paper_bets": 0,
        "paper_wins": 0,
        "bet_history": [],
        "profit_curve": [],
        "events": [],
        "total_wagered": 0,
        "total_profit": 0,
        "total_wins": 0,
        "total_losses": 0,
        "best_streak": 0,
        "worst_streak": 0,
        "cur_streak": 0,
    }


def _ensure_dict(data) -> dict:
    """Chuyển an toàn payload Socket.IO (dict hoặc JSON string) về dict."""
    if isinstance(data, dict):
        return data
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


def _extract_session_id(data: dict, fallback=None):
    for k in ("id", "sessionId", "session_id", "phien", "roundId"):
        v = data.get(k)
        if v is not None and str(v).strip() != "":
            return v
    return fallback


def _extract_result_label(data: dict):
    for k in ("resultTruyenThong", "result", "ketQua", "ket_qua", "winner"):
        v = data.get(k)
        if v is not None and str(v).strip() != "":
            lbl = algo.normalize_tx_label(v)
            if lbl in ("TAI", "XIU"):
                return lbl
    return None


def _extract_balance(data: dict):
    for k in ("postBalance", "balance", "money", "currentBalance", "newBalance"):
        if k in data and data[k] is not None:
            try:
                return float(data[k])
            except (TypeError, ValueError):
                continue
    return None


_BETTING_STATES = {"BETTING", "BET", "OPEN", "PLAYING", "START", "COUNTDOWN"}
_NON_BETTING_STATES = {"RESULT", "WAIT", "WAITING", "LOCKED", "CLOSED", "END", "SHAKE", "SHAKING", "PAYOUT", "PREPARE"}


def _extract_tick_state_and_countdown(data: dict, fallback_state: str | None = None) -> tuple[str | None, float | None, bool]:
    raw_state = None
    for k in ("state", "gameState", "status", "phase"):
        v = data.get(k)
        if v is not None and str(v).strip() != "":
            raw_state = str(v).strip().upper()
            break

    countdown = None
    for k in ("time", "remain", "remaining", "countdown", "timeLeft", "second", "seconds", "remainTime"):
        if k in data and data[k] is not None:
            try:
                countdown = float(data[k])
                break
            except (TypeError, ValueError):
                continue

    if raw_state is not None:
        is_betting = raw_state in _BETTING_STATES
        return raw_state, countdown, is_betting

    # Nếu tick-update không kèm trường 'state', chỉ coi là đang mở cược nếu
    # new-session đã đặt BETTING và đồng hồ đếm ngược còn > 2s
    fb = str(fallback_state or "").strip().upper()
    if fb in _BETTING_STATES and (countdown is None or countdown > 2.0):
        return fb, countdown, True
    return fb or None, countdown, False


def _is_bet_rejected(data: dict) -> tuple[bool, str]:
    if not data:
        return False, ""
    if data.get("success") is False or data.get("ok") is False:
        return True, str(data.get("message") or data.get("msg") or data.get("error") or "success=false")
    status = str(data.get("status") or "").strip().upper()
    if status in ("FAIL", "FAILED", "ERROR", "REJECTED", "DENIED"):
        return True, str(data.get("message") or data.get("msg") or status)
    if data.get("error") or data.get("err"):
        return True, str(data.get("error") or data.get("err"))
    code = data.get("code")
    if code is not None and str(code) not in ("0", "200", "OK") and data.get("success") is not True:
        return True, str(data.get("message") or data.get("msg") or f"code={code}")
    return False, ""


def _safe_dice_total(dices) -> tuple[list[int] | None, int | None]:
    if not dices or not isinstance(dices, (list, tuple)) or len(dices) != 3:
        return None, None
    try:
        vals = [int(x) for x in dices]
        if all(1 <= v <= 6 for v in vals):
            return vals, sum(vals)
    except (TypeError, ValueError):
        pass
    return None, None


# ==========================================================
# 🌐 LOGIN
# ==========================================================
def md5_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def login_and_get_token(username: str, password: str) -> dict:
    pw = md5_hash(password) if len(password) != 32 else password
    url = f"https://apifo88daigia.tele68.com/api?c=3&un={username}&pw={pw}&cp=R&cl=R&pf=web&at="
    try:
        r = requests.get(url, timeout=12)
        r.raise_for_status()
        game = r.json()
        if not game.get("success"):
            return {"_error": f"Game: {game.get('message', 'Sai thông tin')}"}
        sk = game.get("sessionKey", "") + "=" * ((4 - len(game.get("sessionKey", "")) % 4) % 4)
        sd = json.loads(base64.b64decode(sk).decode("utf-8"))
        nick = sd.get("nickname") or sd.get("nickName")
        r2 = requests.post(
            "https://wlb.tele68.com/v1/lobby/auth/login?cp=R&cl=R&pf=web&at=",
            headers={
                "authority": "wlb.tele68.com",
                "content-type": "application/json",
                "origin": "https://tele68.com",
                "referer": "https://tele68.com/",
                "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            },
            json={"nickName": nick, "accessToken": game.get("accessToken")},
            timeout=12,
        )
        r2.raise_for_status()
        lobby = r2.json()
        token = lobby.get("token")
        if not token:
            return {"_error": "Lobby không trả JWT."}
        money = (
            lobby.get("remoteLoginResp", {}).get("money")
            if isinstance(lobby.get("remoteLoginResp"), dict)
            else None
        )
        if money is None:
            money = lobby.get("money") or lobby.get("balance") or (
                lobby.get("userInfo", {}).get("money") if isinstance(lobby.get("userInfo"), dict) else 0
            )
        return {
            "token": token,
            "nickname": nick,
            "money": float(money or 0),
        }
    except Exception as e:
        return {"_error": f"Kết nối: {e}"}


# ==========================================================
# 🔌 WS per-user (chạy ngầm 24/7 cho tới khi TẮT / ĐĂNG XUẤT)
# ==========================================================
AUTO_BET_ON_LOGIN = os.environ.get("LC79_AUTO_BET_ON_LOGIN", "0") == "1"


def _run_user_ws_once(acc_key: str, jwt_token: str, stop_event: threading.Event) -> None:
    sio = socketio.Client(
        reconnection=True,
        reconnection_attempts=999,
        logger=False,
        engineio_logger=False,
    )
    with USER_LOCK:
        old_sio = USER_SOCKETS.get(acc_key)
        USER_SOCKETS[acc_key] = sio
    if old_sio and old_sio is not sio:
        try:
            old_sio.disconnect()
        except Exception:
            pass

    @sio.event(namespace=WS_NAMESPACE)
    def connect():
        if stop_event.is_set():
            try:
                sio.disconnect()
            except Exception:
                pass
            return
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if st:
                st["ws_connected"] = True
                st["ws_error"] = None
                st["last_heartbeat"] = time.time()
        ulog(acc_key, "🟢 Đã kết nối WebSocket (chạy ngầm)")
        log(f"🟢 [{acc_key}] WS LIVE")

    @sio.event(namespace=WS_NAMESPACE)
    def disconnect():
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if st:
                st["ws_connected"] = False
                st["last_heartbeat"] = time.time()
        if not stop_event.is_set():
            ulog(acc_key, "🔴 Mất kết nối WS — tự reconnect / re-login")
            log(f"🔴 [{acc_key}] WS off")

    @sio.on("new-session", namespace=WS_NAMESPACE)
    def on_new_session(data):
        if stop_event.is_set():
            return
        payload = _ensure_dict(data)
        sid = _extract_session_id(payload, "N/A")
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if not st:
                return
            mode = st["strategy_mode"]
            auto_flip = st["enable_auto_flip"]
            st["last_heartbeat"] = time.time()

        detail = VIP.get_cached_prediction(sid, mode=mode, enable_auto_flip=auto_flip)
        pred = detail.get("prediction")
        conf = float(detail.get("confidence") or 0.0)
        prob_tai = float(detail.get("prob_tai") or 50.0)

        pre_note = ""
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if not st:
                return
            # Nếu phiên trước chưa kịp nhận session-result mà đã sang phiên mới, giữ lại pending_bet
            if st.get("waiting_for_result") and st.get("current_session") and st.get("current_prediction"):
                st["pending_bet"] = {
                    "sid": st["current_session"],
                    "pred": st["current_prediction"],
                    "amount": st["current_bet"],
                    "mode": st["strategy_mode"],
                    "prob_tai": st.get("current_prob_tai"),
                }
            st["current_session"] = sid
            st["current_state"] = "BETTING"
            st["current_result"] = None
            st["has_bet_this_session"] = False
            st["waiting_for_result"] = False
            st["bet_confirmed"] = False
            st["bet_retries"] = 0
            st["last_skip_reason"] = ""
            st["last_skip_sid"] = None
            st["current_prediction"] = pred
            st["current_confidence"] = conf
            st["current_prob_tai"] = prob_tai
            st["current_pred_detail"] = detail

            if st["auto_bet"]:
                if st["auto_paused"]:
                    pre_note = " · ⏸ Auto đang tạm nghỉ"
                elif st.get("skip_on_disagree") and detail.get("warning_disagree"):
                    pre_note = " · ⏭ Bỏ tay (mâu thuẫn cầu)"
                elif pred and conf < st["min_confidence"]:
                    pre_note = f" · ⏭ Chờ (conf {conf*100:.1f}% < min {st['min_confidence']*100:.0f}%)"

        if pred:
            flip_tag = " [ANTI-BỊP FLIP]" if detail.get("auto_flipped") else ""
            rc = detail.get("regime", {}).get("code", "NEUTRAL")
            hz = detail.get("break_hazard", 50.0)
            ulog(acc_key, f"🔔 #{sid} · AI({mode}): {pred} ({conf*100:.1f}%) · {rc} · Hazard {hz}%{flip_tag}{pre_note}")
        else:
            hn = VIP.get_snapshot(limit=1)["total_history"]
            ulog(acc_key, f"🔔 Phiên #{sid} · chờ data ({hn}/{MIN_TRAIN})")

    @sio.on("tick-update", namespace=WS_NAMESPACE)
    def on_tick(data):
        if stop_event.is_set():
            return
        payload = _ensure_dict(data)
        bet_to_send = None
        skip_log_msg = None
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if not st:
                return
            gs, countdown, is_betting = _extract_tick_state_and_countdown(payload, fallback_state=st.get("current_state"))
            st["current_state"] = gs
            st["last_tick_state"] = gs
            st["last_tick_countdown"] = countdown
            st["last_heartbeat"] = time.time()

            if not st["auto_bet"] or st["has_bet_this_session"]:
                return

            cur_sid = st.get("current_session")
            detail = st.get("current_pred_detail") or {}
            pred = st.get("current_prediction")
            conf = float(st.get("current_confidence") or 0.0)
            amount = int(st.get("base_bet") or 0)
            balance = float(st.get("balance") or 0.0)

            skip_reason = ""
            if st["auto_paused"]:
                skip_reason = "Đang tạm nghỉ sau chuỗi thua (bấm Tiếp tục hoặc đặt max_losses=0)"
            elif not is_betting:
                skip_reason = f"Trạng thái game chưa mở cược (state={gs or 'None'})"
            elif countdown is not None and countdown <= 2.0:
                skip_reason = f"Sắp hết giờ cược (còn {countdown:.0f}s)"
            elif not pred:
                skip_reason = "Chưa có dự đoán AI"
            elif st.get("skip_on_disagree") and detail.get("warning_disagree"):
                skip_reason = "Bỏ tay vì nhóm Theo Cầu & Bẻ Cầu mâu thuẫn mạnh"
            elif conf < float(st.get("min_confidence") or 0.55):
                skip_reason = f"Độ tin cậy {conf*100:.1f}% < minConf {float(st['min_confidence'])*100:.0f}%"
            elif amount < 1000:
                skip_reason = f"Tiền cược không hợp lệ ({amount:,}đ)"
            elif balance <= 0:
                skip_reason = "Số dư đang là 0đ — không thể đặt cược"
            elif amount > balance * 0.95:
                skip_reason = f"Số dư không đủ ({balance:,.0f}đ < {amount:,}đ)"
            elif int(st.get("bet_retries") or 0) >= 3:
                skip_reason = "Đã thử gửi lệnh cược 3 lần nhưng đều lỗi"

            if skip_reason:
                st["last_skip_reason"] = skip_reason
                if st.get("last_skip_sid") != cur_sid and (cur_sid is not None or not is_betting):
                    st["last_skip_sid"] = cur_sid
                    # Chỉ log lỗi thiếu state/số dư/bỏ tay rõ ràng (không spam khi hết giờ bình thường sau khi đã vào)
                    if is_betting or gs not in _NON_BETTING_STATES:
                        skip_log_msg = f"⏭ #{cur_sid or '—'} chưa đặt: {skip_reason}"
            else:
                # Đặt chỗ nguyên tử trong lock rồi thả lock trước khi sio.emit
                st["has_bet_this_session"] = True
                st["waiting_for_result"] = True
                st["bet_confirmed"] = False
                st["current_bet"] = amount
                st["last_bet_sid"] = cur_sid
                st["last_bet_status"] = "SENDING"
                st["last_bet_error"] = None
                st["last_skip_reason"] = ""
                st["pending_bet"] = {
                    "sid": cur_sid,
                    "pred": pred,
                    "amount": amount,
                    "mode": st["strategy_mode"],
                    "prob_tai": st.get("current_prob_tai"),
                }
                bet_to_send = (cur_sid, pred, amount, st["strategy_mode"], conf)

        if skip_log_msg:
            ulog(acc_key, skip_log_msg)
            return

        if bet_to_send is None:
            return

        cur_sid, pred, amount, mode_lbl, conf = bet_to_send
        try:
            sio.emit(
                "bet",
                {"type": pred, "amount": amount},
                namespace=WS_NAMESPACE,
            )
            with USER_LOCK:
                st = USER_STATES.get(acc_key)
                if st and st.get("last_bet_sid") == cur_sid:
                    st["last_bet_status"] = "SENT"
            ulog(acc_key, f"🚀 BET #{cur_sid or '—'} {amount:,}đ → {pred} ({mode_lbl} · {conf*100:.1f}%)")
        except Exception as e:
            err_txt = str(e)
            retry_n = 0
            with USER_LOCK:
                st = USER_STATES.get(acc_key)
                if st and st.get("last_bet_sid") == cur_sid:
                    st["bet_retries"] = int(st.get("bet_retries") or 0) + 1
                    retry_n = st["bet_retries"]
                    st["has_bet_this_session"] = False
                    st["waiting_for_result"] = False
                    st["pending_bet"] = None
                    st["last_bet_status"] = "ERROR"
                    st["last_bet_error"] = err_txt
            ulog(acc_key, f"⚠️ Bet fail (lần {retry_n}/3): {err_txt}")

    @sio.on("bet-result", namespace=WS_NAMESPACE)
    def on_bet_result(data):
        payload = _ensure_dict(data)
        rejected, reject_msg = _is_bet_rejected(payload)
        new_bal = _extract_balance(payload)
        msg_to_log = None
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if not st:
                return
            st["last_heartbeat"] = time.time()
            if new_bal is not None:
                st["prev_balance"] = st["balance"]
                st["balance"] = new_bal
            if rejected:
                st["bet_confirmed"] = False
                st["waiting_for_result"] = False
                st["pending_bet"] = None
                st["last_bet_status"] = "REJECTED"
                st["last_bet_error"] = reject_msg
                st["last_skip_reason"] = f"Server từ chối cược: {reject_msg}"
                msg_to_log = f"❌ Server từ chối cược: {reject_msg}"
            else:
                if st.get("last_bet_status") in ("SENDING", "SENT"):
                    st["bet_confirmed"] = True
                    st["last_bet_status"] = "ACCEPTED"
                    st["last_bet_error"] = None
                    bal_txt = f"{new_bal:,.0f}đ" if new_bal is not None else f"{st['balance']:,.0f}đ"
                    msg_to_log = f"✅ Server nhận cược #{st.get('last_bet_sid') or '—'} (số dư: {bal_txt})"
        if msg_to_log:
            ulog(acc_key, msg_to_log)

    @sio.on("session-result", namespace=WS_NAMESPACE)
    def on_session_result(data):
        if stop_event.is_set():
            return
        payload = _ensure_dict(data)
        result = _extract_result_label(payload)
        dices_raw = payload.get("dices") or payload.get("dice") or [0, 0, 0]
        dices, total_sum = _safe_dice_total(dices_raw)
        if result not in ("TAI", "XIU"):
            return

        res_sid = _extract_session_id(payload, None)
        sid_out = None
        pred_out = None
        prob_tai_out = None
        snap_to_save = None
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if not st:
                return
            st["last_heartbeat"] = time.time()
            pending = st.get("pending_bet")
            use_pending = bool(pending and (res_sid is None or str(pending.get("sid")) == str(res_sid)))

            if use_pending:
                sid = pending.get("sid")
                pred = pending.get("pred")
                prob_tai_out = pending.get("prob_tai")
                bet_amount = int(pending.get("amount") or st.get("current_bet") or 0)
                bet_mode = pending.get("mode") or st["strategy_mode"]
                was_betting = True
                st["pending_bet"] = None
            else:
                sid = res_sid if res_sid is not None else st["current_session"]
                pred = st["current_prediction"]
                prob_tai_out = st.get("current_prob_tai")
                bet_amount = int(st.get("current_bet") or 0)
                bet_mode = st["strategy_mode"]
                was_betting = bool(st["waiting_for_result"])

            was_paused = st["auto_paused"]
            ok = (pred == result) if pred else None
            st["current_result"] = {"result": result, "dices": dices or dices_raw, "sum": total_sum, "ok": ok}

            if was_paused:
                st["paper_bets"] += 1
                if ok:
                    st["paper_wins"] += 1
                    st["auto_paused"] = False
                    st["consecutive_losses"] = 0
                    ulog(acc_key, "🟢 AI đúng khi nghỉ → BẬT LẠI auto")
                else:
                    ulog(acc_key, "⏸ vẫn nghỉ (paper miss)")
                snap_to_save = dict(st)
            elif was_betting and bet_amount > 0:
                amount = bet_amount
                profit = amount * 0.98 if ok else -amount
                st["total_wagered"] += amount
                st["total_profit"] += profit
                if ok:
                    st["total_wins"] += 1
                    st["cur_streak"] = max(1, st["cur_streak"] + 1)
                    st["best_streak"] = max(st["best_streak"], st["cur_streak"])
                    st["consecutive_losses"] = 0
                else:
                    st["total_losses"] += 1
                    st["cur_streak"] = min(-1, st["cur_streak"] - 1) if st["cur_streak"] < 0 else -1
                    st["worst_streak"] = max(st["worst_streak"], abs(st["cur_streak"]))
                    st["consecutive_losses"] += 1
                    # max_losses == 0 nghĩa là KHÔNG tạm nghỉ, chạy liên tục tới khi tắt
                    if st["max_losses"] > 0 and st["consecutive_losses"] >= st["max_losses"]:
                        st["auto_paused"] = True

                st["bet_history"].append(
                    {
                        "sid": sid,
                        "pred": pred,
                        "result": result,
                        "mode": bet_mode,
                        "amount": amount,
                        "won": ok,
                        "profit": profit,
                        "balance_after": st["balance"],
                        "ts": time.time(),
                    }
                )
                if len(st["bet_history"]) > MAX_BET_HIST:
                    st["bet_history"] = st["bet_history"][-MAX_BET_HIST:]
                st["profit_curve"].append(st["total_profit"])
                if len(st["profit_curve"]) > MAX_BET_HIST:
                    st["profit_curve"] = st["profit_curve"][-MAX_BET_HIST:]
                st["waiting_for_result"] = False
                st["bet_confirmed"] = False

                mark = "✅ Thắng" if ok else "❌ Thua"
                ulog(acc_key, f"{mark} #{sid or '—'} ra {result} · lãi {profit:+,.0f}đ")
                snap_to_save = dict(st)

            sid_out = sid
            pred_out = pred

        if snap_to_save is not None:
            _save_user_state_to_disk(acc_key, snap_to_save)

        if sid_out is not None:
            VIP.record_result(
                sid_out,
                result,
                pred=pred_out,
                dices=dices,
                total=total_sum,
                prob_tai=prob_tai_out,
                source="user_ws",
            )

    try:
        sio.connect(
            WS_URL,
            socketio_path=WS_PATH,
            namespaces=[WS_NAMESPACE],
            transports=["websocket"],
            auth={"token": jwt_token},
            headers={"User-Agent": "Mozilla/5.0"},
        )
        sio.wait()
    except Exception as e:
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if st:
                st["ws_connected"] = False
                st["ws_error"] = str(e)
        if not stop_event.is_set():
            ulog(acc_key, f"⚠️ WS: {e}")
            log(f"[{acc_key}] WS error: {e}")
    finally:
        with USER_LOCK:
            if USER_SOCKETS.get(acc_key) is sio:
                USER_SOCKETS.pop(acc_key, None)
            st = USER_STATES.get(acc_key)
            if st:
                st["ws_connected"] = False
        try:
            sio.disconnect()
        except Exception:
            pass


def user_bg_worker(acc_key: str) -> None:
    """Vòng lặp chạy ngầm bền bỉ cho 1 tài khoản: rớt WS/hết hạn JWT tự login lại."""
    with USER_LOCK:
        wk = USER_WORKERS.get(acc_key)
        if not wk:
            return
        stop_event: threading.Event = wk["stop_event"]
        first_token = wk.get("token")

    log(f"🚀 [{acc_key}] Worker chạy ngầm bắt đầu (chỉ ngừng khi TẮT / ĐĂNG XUẤT)")
    use_token = first_token
    try:
        while not stop_event.is_set():
            if not use_token:
                with USER_LOCK:
                    wk = USER_WORKERS.get(acc_key)
                    if not wk:
                        break
                    username = wk["username"]
                    pw_md5 = wk["pw_md5"]
                res = login_and_get_token(username, pw_md5)
                if stop_event.is_set():
                    break
                if "_error" in res:
                    with USER_LOCK:
                        st = USER_STATES.get(acc_key)
                        if st:
                            st["ws_error"] = res["_error"]
                    ulog(acc_key, f"❌ Re-login lỗi: {res['_error']} — thử lại sau {LOGIN_DELAY}s")
                    stop_event.wait(LOGIN_DELAY)
                    continue
                use_token = res["token"]
                with USER_LOCK:
                    wk = USER_WORKERS.get(acc_key)
                    if wk:
                        wk["token"] = use_token
                    st = USER_STATES.get(acc_key)
                    if st:
                        st["nickname"] = res["nickname"]
                        st["balance"] = res["money"]
                        st["ws_error"] = None
                        st["reconnect_count"] = st.get("reconnect_count", 0) + 1
                ulog(acc_key, "🔑 Đã tự động đăng nhập lại để tiếp tục chạy ngầm")

            _run_user_ws_once(acc_key, use_token, stop_event)
            use_token = None  # lần sau lấy JWT mới để tránh dùng token hết hạn
            if stop_event.is_set():
                break
            ulog(acc_key, f"⏳ Kết nối lại ngầm sau {RECONNECT_DELAY}s...")
            stop_event.wait(RECONNECT_DELAY)
    finally:
        with USER_LOCK:
            st = USER_STATES.get(acc_key)
            if st:
                st["worker_running"] = False
                st["ws_connected"] = False
            wk = USER_WORKERS.get(acc_key)
            if wk and wk.get("stop_event") is stop_event:
                USER_WORKERS.pop(acc_key, None)
        log(f"🛑 [{acc_key}] Worker chạy ngầm đã ngừng")


def ensure_user_worker(
    acc_key: str,
    username: str,
    pw_md5: str,
    nickname: str,
    balance: float,
    jwt_token: str,
) -> bool:
    """
    Khởi động worker chạy ngầm cho tài khoản hoặc gắn lại nếu đang chạy.
    Trả True nếu đã gắn lại vào phiên chạy ngầm có sẵn (reattach), False nếu tạo mới.
    """
    with USER_LOCK:
        existing_wk = USER_WORKERS.get(acc_key)
        existing_thread = existing_wk.get("thread") if existing_wk else None
        if existing_wk and existing_thread and existing_thread.is_alive() and not existing_wk["stop_event"].is_set():
            existing_wk["pw_md5"] = pw_md5
            existing_wk["token"] = jwt_token
            st = USER_STATES.get(acc_key)
            if st:
                st["nickname"] = nickname
                st["balance"] = balance
                st["worker_running"] = True
                st["last_heartbeat"] = time.time()
            ulog(acc_key, "🔗 Đã gắn lại vào phiên chạy ngầm (giữ nguyên Auto Cược & thống kê)")
            return True

        saved = _load_all_saved_users().get(acc_key)
        st = new_user_state(nickname, balance, username)
        if saved and isinstance(saved, dict):
            for k in PERSIST_FIELDS:
                if k in saved and saved[k] is not None and k not in ("username", "nickname", "balance"):
                    st[k] = saved[k]
        elif AUTO_BET_ON_LOGIN:
            st["auto_bet"] = True
        st["worker_running"] = True
        st["started_at"] = time.time()
        st["last_heartbeat"] = time.time()
        USER_STATES[acc_key] = st

        stop_event = threading.Event()
        t = threading.Thread(target=user_bg_worker, args=(acc_key,), daemon=True, name=f"user-bg-{acc_key}")
        USER_WORKERS[acc_key] = {
            "username": username,
            "pw_md5": pw_md5,
            "token": jwt_token,
            "stop_event": stop_event,
            "thread": t,
            "started_at": time.time(),
        }
        snap = dict(st)

    _save_user_state_to_disk(acc_key, snap)
    t.start()
    return False


def stop_user_worker(acc_key: str, disable_auto: bool = True) -> None:
    """Ngừng hẳn worker chạy ngầm & WS của tài khoản (khi người dùng bấm Đăng xuất)."""
    snap_to_save = None
    with USER_LOCK:
        wk = USER_WORKERS.pop(acc_key, None)
        sio = USER_SOCKETS.pop(acc_key, None)
        st = USER_STATES.pop(acc_key, None)
        if wk:
            wk["stop_event"].set()
        if st:
            st["worker_running"] = False
            st["ws_connected"] = False
            if disable_auto:
                st["auto_bet"] = False
                st["auto_paused"] = False
                st["consecutive_losses"] = 0
            snap_to_save = dict(st)
    if sio:
        try:
            sio.disconnect()
        except Exception:
            pass
    if snap_to_save is not None:
        _save_user_state_to_disk(acc_key, snap_to_save)


# ==========================================================
# 🔌 BG collector
# ==========================================================
def run_bg_ws(token: str) -> None:
    sio = socketio.Client(
        reconnection=True,
        reconnection_attempts=999,
        logger=False,
        engineio_logger=False,
    )
    BG_SOCKET["sio"] = sio
    cur = {"sid": None}

    @sio.event(namespace=WS_NAMESPACE)
    def connect():
        BG_STATE["ws_connected"] = True
        BG_STATE["ws_error"] = None
        log("🟢 [BG] WS LIVE")

    @sio.event(namespace=WS_NAMESPACE)
    def disconnect():
        BG_STATE["ws_connected"] = False
        log("🔴 [BG] WS off")

    @sio.on("new-session", namespace=WS_NAMESPACE)
    def on_new(data):
        payload = _ensure_dict(data)
        cur["sid"] = _extract_session_id(payload, "N/A")

    @sio.on("session-result", namespace=WS_NAMESPACE)
    def on_res(data):
        payload = _ensure_dict(data)
        result = _extract_result_label(payload)
        if result not in ("TAI", "XIU"):
            return
        sid = _extract_session_id(payload, cur["sid"])
        if not sid:
            return
        dices, total_sum = _safe_dice_total(payload.get("dices") or payload.get("dice"))
        detail = VIP.get_cached_prediction(sid, mode="AUTO_VIP", enable_auto_flip=True)
        if VIP.record_result(
            sid,
            result,
            pred=detail.get("prediction"),
            dices=dices,
            total=total_sum,
            prob_tai=detail.get("prob_tai"),
            source="bg_ws",
        ):
            hn = VIP.get_snapshot(limit=1)["total_history"]
            sum_txt = f" ({total_sum})" if total_sum is not None else ""
            log(f"[BG] 📥 {result}{sum_txt} #{sid} · tổng {hn} phiên")

    try:
        sio.connect(
            WS_URL,
            socketio_path=WS_PATH,
            namespaces=[WS_NAMESPACE],
            transports=["websocket"],
            auth={"token": token},
            headers={"User-Agent": "Mozilla/5.0"},
        )
        sio.wait()
    except Exception as e:
        BG_STATE["ws_connected"] = False
        BG_STATE["ws_error"] = str(e)
        log(f"⚠️ [BG] WS: {e}")


def bg_worker() -> None:
    log(f"🚀 BG collector · acc={COLLECTOR_USER}")
    while True:
        try:
            res = login_and_get_token(COLLECTOR_USER, COLLECTOR_PASS)
            if "_error" in res:
                BG_STATE["ws_error"] = res["_error"]
                log(f"❌ [BG] login: {res['_error']}")
                time.sleep(LOGIN_DELAY)
                continue
            BG_STATE["logged_in"] = True
            BG_STATE["nickname"] = res["nickname"]
            log(f"🔑 [BG] OK · {res['nickname']} · dư {res['money']:,}")
            run_bg_ws(res["token"])
        except Exception as e:
            log(f"⚠️ [BG] worker: {e}")
        log(f"⏳ [BG] login lại sau {RECONNECT_DELAY}s...")
        time.sleep(RECONNECT_DELAY)


_bg_started = False
_bg_lock = threading.Lock()


def ensure_bg() -> None:
    global _bg_started
    if DISABLE_BG:
        return
    with _bg_lock:
        if _bg_started:
            return
        _bg_started = True
    threading.Thread(target=bg_worker, daemon=True).start()


# ==========================================================
# ROUTES
# ==========================================================
@app.route("/")
def index():
    return send_file(INDEX_HTML_PATH)


@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.json or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    if not username or not password:
        return jsonify({"success": False, "message": "Thiếu thông tin"}), 400

    pw_md5 = md5_hash(password) if len(password) != 32 else password
    # Luôn xác thực mật khẩu trước khi tạo mới hoặc gắn lại vào acc đang chạy ngầm
    result = login_and_get_token(username, pw_md5)
    if "_error" in result:
        return jsonify({"success": False, "message": result["_error"]})

    acc_key = username.lower()
    # KHÔNG ngắt worker của acc cũ nếu chỉ đổi tài khoản xem trên trình duyệt;
    # chỉ bấm Đăng xuất (/api/logout) mới ngừng chạy ngầm acc đó.
    session.permanent = True
    session["uid"] = acc_key

    reattached = ensure_user_worker(
        acc_key=acc_key,
        username=username,
        pw_md5=pw_md5,
        nickname=result["nickname"],
        balance=result["money"],
        jwt_token=result["token"],
    )
    if reattached:
        log(f"🔗 Re-attach: {result['nickname']} ({acc_key}) — vẫn giữ auto chạy ngầm")
    else:
        log(f"🔑 Login: {result['nickname']} ({acc_key}) — đã khởi động worker chạy ngầm")
    return jsonify(
        {
            "success": True,
            "nickname": result["nickname"],
            "balance": result["money"],
            "reattached": reattached,
        }
    )


@app.route("/api/logout", methods=["POST"])
def api_logout():
    uid = session.get("uid")
    if uid:
        stop_user_worker(uid, disable_auto=True)
        session.pop("uid", None)
        log(f"👋 Logout & đã ngừng chạy ngầm ({uid})")
    return jsonify({"success": True})


@app.route("/api/workers")
def api_workers():
    uid = session.get("uid")
    with USER_LOCK:
        total_active = sum(
            1
            for wk in USER_WORKERS.values()
            if wk.get("thread") and wk["thread"].is_alive() and not wk["stop_event"].is_set()
        )
        me = None
        if uid and uid in USER_STATES:
            st = USER_STATES[uid]
            me = {
                "nickname": st["nickname"],
                "worker_running": st.get("worker_running", False),
                "ws_connected": st["ws_connected"],
                "auto_bet": st["auto_bet"],
                "auto_paused": st["auto_paused"],
                "reconnect_count": st.get("reconnect_count", 0),
                "started_at": st.get("started_at"),
                "last_heartbeat": st.get("last_heartbeat"),
            }
    return jsonify({"ok": True, "active_bg_accounts": total_active, "account": me})


@app.route("/api/state")
def api_state():
    uid = session.get("uid")
    if not uid:
        return jsonify({"logged_in": False})
    with USER_LOCK:
        st = USER_STATES.get(uid)
        if not st:
            return jsonify({"logged_in": False})
        st_copy = dict(st)
        active_bg_accounts = sum(
            1
            for wk in USER_WORKERS.values()
            if wk.get("thread") and wk["thread"].is_alive() and not wk["stop_event"].is_set()
        )

    snap = VIP.get_snapshot(limit=50)
    mode = st_copy["strategy_mode"]
    auto_flip = st_copy["enable_auto_flip"]
    # Lấy phân tích VIP mới nhất có cache theo (history_len, last_sid, mode, flip)
    live_detail = VIP.predict(mode=mode, enable_auto_flip=auto_flip, use_latest_cache=True)

    win_rate = (
        round(st_copy["total_wins"] / (st_copy["total_wins"] + st_copy["total_losses"]) * 100, 1)
        if (st_copy["total_wins"] + st_copy["total_losses"])
        else 0
    )

    cur_pred = st_copy["current_prediction"] or live_detail.get("prediction")
    cur_conf = st_copy["current_confidence"] or live_detail.get("confidence", 0.0)

    return jsonify(
        {
            "logged_in": True,
            "nickname": st_copy["nickname"],
            "username": st_copy["username"],
            "balance": st_copy["balance"],
            "prev_balance": st_copy["prev_balance"],
            "ws_connected": st_copy["ws_connected"],
            "ws_error": st_copy["ws_error"],
            "worker_running": st_copy.get("worker_running", False),
            "reconnect_count": st_copy.get("reconnect_count", 0),
            "active_bg_accounts": active_bg_accounts,
            "started_at": st_copy.get("started_at"),
            "last_heartbeat": st_copy.get("last_heartbeat"),
            "bg_connected": BG_STATE["ws_connected"],
            "current_session": st_copy["current_session"],
            "current_state": st_copy["current_state"],
            "current_prediction": cur_pred,
            "current_confidence": cur_conf,
            "current_result": st_copy["current_result"],
            # Trạng thái chẩn đoán Auto Bet
            "last_skip_reason": st_copy.get("last_skip_reason", ""),
            "last_tick_state": st_copy.get("last_tick_state"),
            "last_tick_countdown": st_copy.get("last_tick_countdown"),
            "last_bet_status": st_copy.get("last_bet_status"),
            "last_bet_error": st_copy.get("last_bet_error"),
            "bet_confirmed": st_copy.get("bet_confirmed", False),
            # Dữ liệu AI & lịch sử gốc
            "history": snap["history"],
            "totals": snap["totals"],
            "total_history": snap["total_history"],
            "ai_correct": snap["ai_correct"],
            "ai_total": snap["ai_total"],
            "ai_accuracy": snap["ai_accuracy"],
            "recent20_accuracy": snap["recent20_accuracy"],
            "live_brier": snap["live_brier"],
            "ai_weights_top": snap["ai_weights_top"],
            "top_cores_detail": snap["top_cores_detail"],
            "pool_stats": snap["pool_stats"],
            "hdx_status": snap["hdx_status"],
            "has_numpy": snap["has_numpy"],
            # Dữ liệu VIP Theo Cầu / Bẻ Cầu / Regime / Anti-Bịp
            "vip": {
                "prediction": live_detail.get("prediction"),
                "confidence": live_detail.get("confidence", 0.0),
                "prob_tai": live_detail.get("prob_tai", 50.0),
                "prob_xiu": live_detail.get("prob_xiu", 50.0),
                "raw_prob_tai": live_detail.get("raw_prob_tai", 50.0),
                "calibration_factor": live_detail.get("calibration_factor", 1.0),
                "is_coin_flip_zone": live_detail.get("is_coin_flip_zone", False),
                "engine_version": live_detail.get("engine_version", "SUPER_VIP_V2"),
                "mode": live_detail.get("mode", mode),
                "regime": live_detail.get("regime"),
                "break_hazard": live_detail.get("break_hazard", 50.0),
                "empirical_break_prob": live_detail.get("empirical_break_prob", 50.0),
                "auto_flipped": live_detail.get("auto_flipped", False),
                "flip_reason": live_detail.get("flip_reason", ""),
                "consec_ai_losses": live_detail.get("consec_ai_losses", 0),
                "do_tin_cay": live_detail.get("do_tin_cay", "NONE"),
                "trang_thai": live_detail.get("trang_thai", "NO_DATA"),
                "warning_disagree": live_detail.get("warning_disagree", False),
                "pools": live_detail.get("pools", {}),
                "ml_info": live_detail.get("ml_info", {}),
                "phan_tich": live_detail.get("phan_tich", {}),
                "votes_count": live_detail.get("votes_count", 0),
                "votes_tai": live_detail.get("votes_tai", 0),
                "votes_xiu": live_detail.get("votes_xiu", 0),
                "disagreement": live_detail.get("disagreement", 0.0),
                "top_algos": live_detail.get("top_algos", []),
            },
            # Cài đặt auto bet
            "auto_bet": st_copy["auto_bet"],
            "base_bet": st_copy["base_bet"],
            "max_losses": st_copy["max_losses"],
            "min_confidence": st_copy["min_confidence"],
            "strategy_mode": st_copy["strategy_mode"],
            "enable_auto_flip": st_copy["enable_auto_flip"],
            "skip_on_disagree": st_copy["skip_on_disagree"],
            "consecutive_losses": st_copy["consecutive_losses"],
            "auto_paused": st_copy["auto_paused"],
            "paper_bets": st_copy["paper_bets"],
            "paper_wins": st_copy["paper_wins"],
            "bet_history": st_copy["bet_history"][-30:],
            "total_wagered": st_copy["total_wagered"],
            "total_profit": st_copy["total_profit"],
            "total_wins": st_copy["total_wins"],
            "total_losses": st_copy["total_losses"],
            "win_rate": win_rate,
            "profit_curve": st_copy["profit_curve"][-50:],
            "best_streak": st_copy["best_streak"],
            "worst_streak": st_copy["worst_streak"],
            "events": st_copy["events"][-40:],
        }
    )


@app.route("/api/settings", methods=["POST"])
def api_settings():
    uid = session.get("uid")
    if not uid:
        return jsonify({"success": False, "message": "Chưa đăng nhập"}), 401
    data = request.json or {}
    if not isinstance(data, dict):
        return jsonify({"success": False, "message": "Payload không hợp lệ"}), 400
    snap_to_save = None
    with USER_LOCK:
        st = USER_STATES.get(uid)
        if not st:
            return jsonify({"success": False, "message": "Phiên không tồn tại"}), 401
        try:
            if "base_bet" in data:
                st["base_bet"] = max(1000, int(float(data["base_bet"])))
            if "max_losses" in data:
                # 0 = không tạm nghỉ, chạy liên tục cho tới khi tắt
                st["max_losses"] = max(0, min(50, int(float(data["max_losses"]))))
                if st["max_losses"] == 0:
                    st["auto_paused"] = False
                    st["consecutive_losses"] = 0
            if "min_confidence" in data:
                mc = float(data["min_confidence"])
                if mc > 1.0:
                    mc /= 100.0
                st["min_confidence"] = max(0.50, min(0.95, mc))
        except (TypeError, ValueError):
            return jsonify({"success": False, "message": "Giá trị số không hợp lệ"}), 400

        if "strategy_mode" in data:
            m = str(data["strategy_mode"]).upper()
            if m in algo.STRATEGY_MODES:
                st["strategy_mode"] = m
        if "enable_auto_flip" in data:
            st["enable_auto_flip"] = bool(data["enable_auto_flip"])
        if "skip_on_disagree" in data:
            st["skip_on_disagree"] = bool(data["skip_on_disagree"])
        if data.get("resume_auto"):
            st["auto_paused"] = False
            st["consecutive_losses"] = 0
            st["auto_bet"] = True
            st["last_skip_reason"] = ""
            ulog(uid, "▶️ Đã BỎ TẠM NGHỈ & tiếp tục auto đặt cược")
        if "auto_bet" in data:
            prev_auto = st["auto_bet"]
            v = bool(data["auto_bet"])
            st["auto_bet"] = v
            if not v:
                st["auto_paused"] = False
                st["consecutive_losses"] = 0
                st["last_skip_reason"] = ""
                if prev_auto:
                    ulog(uid, "⏹ Đã TẮT auto đặt cược")
            elif not prev_auto:
                st["auto_paused"] = False
                st["consecutive_losses"] = 0
                st["last_skip_reason"] = ""
                ulog(uid, "▶️ Đã BẬT auto chạy ngầm (đóng web vẫn đặt, tắt mới ngừng)")
        pause_txt = "không nghỉ" if st["max_losses"] == 0 else f"nghỉ {st['max_losses']}"
        ulog(
            uid,
            f"⚙️ Lưu: {st['base_bet']:,}đ · {pause_txt} · minConf {st['min_confidence']*100:.0f}% · Mode {st['strategy_mode']} · Flip {'ON' if st['enable_auto_flip'] else 'OFF'} · SkipConflict {'ON' if st['skip_on_disagree'] else 'OFF'} · Auto {'ON' if st['auto_bet'] else 'OFF'}",
        )
        snap_to_save = dict(st)
    if snap_to_save is not None:
        _save_user_state_to_disk(uid, snap_to_save)
    return jsonify({"success": True})


@app.route("/api/algo/detail")
def api_algo_detail():
    mode = request.args.get("mode", "AUTO_VIP").upper()
    if mode not in algo.STRATEGY_MODES:
        mode = "AUTO_VIP"
    auto_flip = request.args.get("auto_flip", "1") != "0"
    res = VIP.predict(mode=mode, enable_auto_flip=auto_flip)
    snap = VIP.get_snapshot(limit=50)
    return jsonify({"ok": True, "predict": res, "snapshot": snap})


@app.route("/api/ml/retrain", methods=["POST"])
def api_ml_retrain():
    res = VIP.retrain_ml(force_activate=True)
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/metrics")
def api_metrics():
    return jsonify(VIP.get_metrics())


@app.route("/api/history/export")
def api_history_export():
    return jsonify(VIP.export_history())


@app.route("/api/history/manual", methods=["POST"])
def api_history_manual():
    """Cho phép nhập tay kết quả TÀI/XỈU (hoặc 3 xúc xắc) để test/huấn luyện thuật toán."""
    data = request.json or {}
    raw_res = data.get("result")
    dices_raw = data.get("dices")
    dices, total_sum = _safe_dice_total(dices_raw)
    if total_sum is not None and not raw_res:
        raw_res = "TAI" if total_sum >= 11 else "XIU"
    lbl = algo.normalize_tx_label(raw_res)
    if lbl not in ("TAI", "XIU"):
        return jsonify({"ok": False, "message": "Kết quả phải là TAI hoặc XIU"}), 400

    sid = data.get("sid") or int(time.time() * 1000)
    prev_pred = VIP.predict(mode=str(data.get("mode", "AUTO_VIP")))
    added = VIP.record_result(
        sid,
        lbl,
        pred=prev_pred.get("prediction"),
        dices=dices,
        total=total_sum,
        prob_tai=prev_pred.get("prob_tai"),
        source="manual",
    )
    new_pred = VIP.predict(mode=str(data.get("mode", "AUTO_VIP")))
    return jsonify({"ok": True, "added": added, "predict": new_pred, "total_history": VIP.get_snapshot(1)["total_history"]})


# ==========================================================
# KHỞI ĐỘNG
# ==========================================================
ensure_bg()

if __name__ == "__main__":
    print("=" * 64)
    print("🤖 LC79 · Multi-User Auto Bet Dashboard (SUPER VIP AI)")
    print(f"   BG Collector : {COLLECTOR_USER} (feed AI 24/7, disabled={DISABLE_BG})")
    print(f"   WebSocket    : {WS_URL}/{WS_PATH}")
    print(f"   Engine       : algo.py (35 Cores + 13 LC79 + 11 Theo Cầu + 15 Bẻ Cầu + HDX ML)")
    print(f"   HAS_NUMPY    : {algo.HAS_NUMPY} | HAS_JOBLIB: {algo.HAS_JOBLIB}")
    print("=" * 64)
    port = int(os.environ.get("PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode, use_reloader=False)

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
        f"Hãy upload/push lại đúng file algo.py mới (~187 KB, 4.931 dòng)."
    )

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"

app = Flask(__name__)
app.secret_key = os.environ.get("LC79_SECRET_KEY", "LC79_SECRET_KEY_CHANGE_ME_IN_PROD_2025_v3")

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
# 🌐 PER-USER STATE
# ==========================================================
USER_LOCK = threading.RLock()
USER_STATES: dict[str, dict] = {}
USER_SOCKETS: dict[str, socketio.Client] = {}

BG_STATE = {"logged_in": False, "ws_connected": False, "ws_error": None, "nickname": None}
BG_SOCKET: dict = {"sio": None}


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
        "current_session": None,
        "current_state": None,
        "current_prediction": None,
        "current_confidence": 0.0,
        "current_prob_tai": 50.0,
        "current_pred_detail": None,
        "current_result": None,
        "has_bet_this_session": False,
        "waiting_for_result": False,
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
        return {
            "token": token,
            "nickname": nick,
            "money": lobby.get("remoteLoginResp", {}).get("money", 0),
        }
    except Exception as e:
        return {"_error": f"Kết nối: {e}"}


# ==========================================================
# 🔌 WS per-user
# ==========================================================
def start_user_ws(uid: str, jwt_token: str) -> None:
    sio = socketio.Client(
        reconnection=True,
        reconnection_attempts=999,
        logger=False,
        engineio_logger=False,
    )
    with USER_LOCK:
        USER_SOCKETS[uid] = sio

    @sio.event(namespace=WS_NAMESPACE)
    def connect():
        with USER_LOCK:
            st = USER_STATES.get(uid)
            if st:
                st["ws_connected"] = True
                st["ws_error"] = None
        ulog(uid, "🟢 Đã kết nối WebSocket")
        log(f"🟢 [{uid[:8]}] WS LIVE")

    @sio.event(namespace=WS_NAMESPACE)
    def disconnect():
        with USER_LOCK:
            st = USER_STATES.get(uid)
            if st:
                st["ws_connected"] = False
        ulog(uid, "🔴 Mất kết nối WS — tự reconnect")
        log(f"🔴 [{uid[:8]}] WS off")

    @sio.on("new-session", namespace=WS_NAMESPACE)
    def on_new_session(data):
        sid = data.get("id", "N/A")
        with USER_LOCK:
            st = USER_STATES.get(uid)
            if not st:
                return
            mode = st["strategy_mode"]
            auto_flip = st["enable_auto_flip"]

        detail = VIP.get_cached_prediction(sid, mode=mode, enable_auto_flip=auto_flip)
        pred = detail.get("prediction")
        conf = float(detail.get("confidence") or 0.0)
        prob_tai = float(detail.get("prob_tai") or 50.0)

        with USER_LOCK:
            st = USER_STATES.get(uid)
            if not st:
                return
            st["current_session"] = sid
            st["current_state"] = "BETTING"
            st["current_result"] = None
            st["has_bet_this_session"] = False
            st["waiting_for_result"] = False
            st["current_prediction"] = pred
            st["current_confidence"] = conf
            st["current_prob_tai"] = prob_tai
            st["current_pred_detail"] = detail

        if pred:
            flip_tag = " [ANTI-BỊP FLIP]" if detail.get("auto_flipped") else ""
            rc = detail.get("regime", {}).get("code", "NEUTRAL")
            hz = detail.get("break_hazard", 50.0)
            ulog(uid, f"🔔 #{sid} · AI({mode}): {pred} ({conf*100:.1f}%) · {rc} · Hazard {hz}%{flip_tag}")
        else:
            hn = VIP.get_snapshot(limit=1)["total_history"]
            ulog(uid, f"🔔 Phiên #{sid} · chờ data ({hn}/{MIN_TRAIN})")

    @sio.on("tick-update", namespace=WS_NAMESPACE)
    def on_tick(data):
        gs = data.get("state")
        with USER_LOCK:
            st = USER_STATES.get(uid)
            if not st:
                return
            st["current_state"] = gs
            detail = st.get("current_pred_detail") or {}
            if st.get("skip_on_disagree") and detail.get("warning_disagree"):
                return
            should_bet = (
                gs == "BETTING"
                and st["auto_bet"]
                and not st["auto_paused"]
                and st["current_prediction"]
                and st["current_confidence"] >= st["min_confidence"]
                and not st["has_bet_this_session"]
            )
            if not should_bet:
                return
            amount = int(st["base_bet"])
            if amount > st["balance"] * 0.9:
                ulog(uid, "⚠️ Số dư không đủ")
                return
            try:
                sio.emit(
                    "bet",
                    {"type": st["current_prediction"], "amount": amount},
                    namespace=WS_NAMESPACE,
                )
                st["has_bet_this_session"] = True
                st["waiting_for_result"] = True
                st["current_bet"] = amount
                ulog(uid, f"🚀 BET {amount:,}đ → {st['current_prediction']} ({st['strategy_mode']})")
            except Exception as e:
                ulog(uid, f"⚠️ Bet fail: {e}")

    @sio.on("bet-result", namespace=WS_NAMESPACE)
    def on_bet_result(data):
        with USER_LOCK:
            st = USER_STATES.get(uid)
            if st and "postBalance" in data:
                st["prev_balance"] = st["balance"]
                st["balance"] = data["postBalance"]

    @sio.on("session-result", namespace=WS_NAMESPACE)
    def on_session_result(data):
        raw_res = data.get("resultTruyenThong", "N/A")
        result = algo.normalize_tx_label(raw_res)
        dices_raw = data.get("dices", [0, 0, 0])
        dices, total_sum = _safe_dice_total(dices_raw)
        if result not in ("TAI", "XIU"):
            return

        sid_out = None
        pred_out = None
        prob_tai_out = None
        with USER_LOCK:
            st = USER_STATES.get(uid)
            if not st:
                return
            sid = st["current_session"]
            pred = st["current_prediction"]
            prob_tai_out = st.get("current_prob_tai")
            was_betting = st["waiting_for_result"]
            was_paused = st["auto_paused"]
            ok = (pred == result) if pred else None
            st["current_result"] = {"result": result, "dices": dices or dices_raw, "sum": total_sum, "ok": ok}

            if was_paused:
                st["paper_bets"] += 1
                if ok:
                    st["paper_wins"] += 1
                    st["auto_paused"] = False
                    st["consecutive_losses"] = 0
                    ulog(uid, "🟢 AI đúng khi nghỉ → BẬT LẠI auto")
                else:
                    ulog(uid, "⏸ vẫn nghỉ (paper miss)")
            elif was_betting:
                amount = st["current_bet"]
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
                    if st["consecutive_losses"] >= st["max_losses"]:
                        st["auto_paused"] = True

                st["bet_history"].append(
                    {
                        "sid": sid,
                        "pred": pred,
                        "result": result,
                        "mode": st["strategy_mode"],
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

                mark = "✅ Thắng" if ok else "❌ Thua"
                ulog(uid, f"{mark} {result} · lãi {profit:+,.0f}đ")

            sid_out = sid
            pred_out = pred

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

    def _runner():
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
                st = USER_STATES.get(uid)
                if st:
                    st["ws_connected"] = False
                    st["ws_error"] = str(e)
            ulog(uid, f"⚠️ WS: {e}")
            log(f"[{uid[:8]}] WS error: {e}")

    threading.Thread(target=_runner, daemon=True).start()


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
        cur["sid"] = data.get("id", "N/A")

    @sio.on("session-result", namespace=WS_NAMESPACE)
    def on_res(data):
        result = algo.normalize_tx_label(data.get("resultTruyenThong", "N/A"))
        if result not in ("TAI", "XIU"):
            return
        sid = cur["sid"]
        if not sid:
            return
        dices, total_sum = _safe_dice_total(data.get("dices"))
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

    old_uid = session.get("uid")
    if old_uid:
        with USER_LOCK:
            old_sio = USER_SOCKETS.pop(old_uid, None)
            USER_STATES.pop(old_uid, None)
        if old_sio:
            try:
                old_sio.disconnect()
            except Exception:
                pass

    result = login_and_get_token(username, password)
    if "_error" in result:
        return jsonify({"success": False, "message": result["_error"]})

    uid = str(uuid.uuid4())
    session["uid"] = uid
    with USER_LOCK:
        USER_STATES[uid] = new_user_state(result["nickname"], result["money"], username)

    start_user_ws(uid, result["token"])
    log(f"🔑 Login: {result['nickname']} ({uid[:8]})")
    return jsonify({"success": True, "nickname": result["nickname"], "balance": result["money"]})


@app.route("/api/logout", methods=["POST"])
def api_logout():
    uid = session.get("uid")
    if uid:
        with USER_LOCK:
            sio = USER_SOCKETS.pop(uid, None)
            USER_STATES.pop(uid, None)
        if sio:
            try:
                sio.disconnect()
            except Exception:
                pass
        session.pop("uid", None)
        log(f"👋 Logout ({uid[:8]})")
    return jsonify({"success": True})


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

    snap = VIP.get_snapshot(limit=50)
    mode = st_copy["strategy_mode"]
    auto_flip = st_copy["enable_auto_flip"]
    # Lấy phân tích VIP mới nhất (nếu chưa có phiên live, vẫn hiển thị từ lịch sử hiện tại)
    live_detail = VIP.predict(mode=mode, enable_auto_flip=auto_flip)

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
            "bg_connected": BG_STATE["ws_connected"],
            "current_session": st_copy["current_session"],
            "current_state": st_copy["current_state"],
            "current_prediction": cur_pred,
            "current_confidence": cur_conf,
            "current_result": st_copy["current_result"],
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
        return jsonify({"success": False}), 401
    data = request.json or {}
    with USER_LOCK:
        st = USER_STATES.get(uid)
        if not st:
            return jsonify({"success": False}), 401
        if "base_bet" in data:
            st["base_bet"] = max(1000, int(data["base_bet"]))
        if "max_losses" in data:
            st["max_losses"] = max(1, min(20, int(data["max_losses"])))
        if "min_confidence" in data:
            mc = float(data["min_confidence"])
            if mc > 1.0:
                mc /= 100.0
            st["min_confidence"] = max(0.50, min(0.95, mc))
        if "strategy_mode" in data:
            m = str(data["strategy_mode"]).upper()
            if m in algo.STRATEGY_MODES:
                st["strategy_mode"] = m
        if "enable_auto_flip" in data:
            st["enable_auto_flip"] = bool(data["enable_auto_flip"])
        if "skip_on_disagree" in data:
            st["skip_on_disagree"] = bool(data["skip_on_disagree"])
        if "auto_bet" in data:
            v = bool(data["auto_bet"])
            st["auto_bet"] = v
            if not v:
                st["auto_paused"] = False
                st["consecutive_losses"] = 0
        ulog(
            uid,
            f"⚙️ Lưu: {st['base_bet']:,}đ · nghỉ {st['max_losses']} · minConf {st['min_confidence']*100:.0f}% · Mode {st['strategy_mode']} · Flip {'ON' if st['enable_auto_flip'] else 'OFF'} · Auto {'ON' if st['auto_bet'] else 'OFF'}",
        )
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

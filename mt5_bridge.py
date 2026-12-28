#!/usr/bin/env python3
"""File-based MT5 bridge with locked-by-default order controls."""
import json
import math
import os
import sys
import time
from pathlib import Path

import MetaTrader5 as mt5
from mt5_control_lock import acquire_terminal_lock, release_terminal_lock


def send(resp_path, obj):
    tmp = resp_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as response:
        json.dump(obj, response, separators=(",", ":"))
    os.replace(tmp, resp_path)


def finite_positive(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite number greater than zero")
    return number


def validate_volume(volume, symbol_info):
    volume = finite_positive(volume, "volume")
    minimum = finite_positive(symbol_info.volume_min, "minimum volume")
    maximum = finite_positive(symbol_info.volume_max, "maximum volume")
    step = finite_positive(symbol_info.volume_step, "volume step")
    if volume < minimum or volume > maximum:
        raise ValueError(f"volume must be between {minimum} and {maximum}")
    step_count = volume / step
    if not math.isclose(step_count, round(step_count), rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"volume must be a multiple of {step}")
    return volume


def order_filling_mode(symbol_info):
    if symbol_info.trade_exemode != mt5.SYMBOL_TRADE_EXECUTION_MARKET:
        return mt5.ORDER_FILLING_RETURN

    supported = int(symbol_info.filling_mode)
    if supported & mt5.SYMBOL_FILLING_IOC:
        return mt5.ORDER_FILLING_IOC
    if supported & mt5.SYMBOL_FILLING_FOK:
        return mt5.ORDER_FILLING_FOK
    raise ValueError("broker symbol does not support a market-order filling mode")


def build_market_order_request(
    symbol,
    order_type,
    volume,
    sl_distance,
    tp_distance,
    symbol_info,
    tick,
):
    if order_type not in ("buy", "sell"):
        raise ValueError("type must be 'buy' or 'sell'")
    volume = validate_volume(volume, symbol_info)
    sl_distance = finite_positive(sl_distance, "stop-loss distance")
    tp_distance = finite_positive(tp_distance, "take-profit distance")
    point = finite_positive(symbol_info.point, "point")
    tick_size = finite_positive(symbol_info.trade_tick_size, "tick size")
    digits = int(symbol_info.digits)
    bid = finite_positive(tick.bid, "bid")
    ask = finite_positive(tick.ask, "ask")
    if ask < bid:
        raise ValueError("invalid quote: ask is below bid")

    is_buy = order_type == "buy"
    entry = ask if is_buy else bid

    def price_on_tick(value):
        return round(round(value / tick_size) * tick_size, digits)

    if is_buy:
        stop_loss = price_on_tick(entry - sl_distance)
        take_profit = price_on_tick(entry + tp_distance)
        mt5_order_type = mt5.ORDER_TYPE_BUY
        prices_ordered = stop_loss < entry < take_profit
    else:
        stop_loss = price_on_tick(entry + sl_distance)
        take_profit = price_on_tick(entry - tp_distance)
        mt5_order_type = mt5.ORDER_TYPE_SELL
        prices_ordered = take_profit < entry < stop_loss

    min_distance = max(0, int(symbol_info.trade_stops_level)) * point
    if not prices_ordered:
        raise ValueError("rounded protective prices must remain on the correct side of market")
    if (is_buy and (entry - stop_loss < min_distance or take_profit - entry < min_distance)) or (
        not is_buy and (stop_loss - entry < min_distance or entry - take_profit < min_distance)
    ):
        raise ValueError(
            f"stop-loss and take-profit must be at least {min_distance:g} from market price"
        )
    if min(stop_loss, take_profit) <= 0:
        raise ValueError("calculated protective prices must be positive")

    return {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": mt5_order_type,
        "price": entry,
        "sl": stop_loss,
        "tp": take_profit,
        "deviation": 10,
        "magic": 4000100,
        "comment": "GoldSwing GUI",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": order_filling_mode(symbol_info),
    }


def write_ea_kill_switch(mt5_module, enabled):
    terminal = mt5_module.terminal_info()
    if terminal is None or not terminal.data_path:
        raise RuntimeError("cannot locate the MetaTrader data directory")
    target = Path(terminal.data_path) / "MQL5" / "Files" / "GoldBotKillSwitch.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    state = "LOCKED" if enabled else f"ENABLED:{int(time.time())}"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(state, encoding="ascii")
    os.replace(temporary, target)


def main():
    if len(sys.argv) < 3:
        print("usage: mt5_bridge.py <cmd_path> <resp_path>", file=sys.stderr)
        return 1
    cmd_path = sys.argv[1]
    resp_path = sys.argv[2]

    try:
        os.remove(resp_path)
    except FileNotFoundError:
        pass
    send(resp_path, {"ready": True, "message": "MT5 bridge ready"})

    connected = False
    kill_switch_enabled = True
    last_heartbeat = 0.0
    control_lock = None

    while True:
        if connected and not kill_switch_enabled and time.monotonic() - last_heartbeat >= 3.0:
            try:
                if mt5.account_info() is None:
                    kill_switch_enabled = True
                    write_ea_kill_switch(mt5, True)
                    print("MT5 account unavailable; new entries locked.", file=sys.stderr)
                else:
                    write_ea_kill_switch(mt5, False)
                last_heartbeat = time.monotonic()
            except Exception as error:
                kill_switch_enabled = True
                print(f"Kill-switch heartbeat failed; new entries locked: {error}", file=sys.stderr)
                try:
                    write_ea_kill_switch(mt5, True)
                except Exception as lock_error:
                    print(f"Could not persist locked state: {lock_error}", file=sys.stderr)
        try:
            if not os.path.exists(cmd_path):
                time.sleep(0.2)
                continue
            with open(cmd_path, encoding="utf-8") as command_file:
                raw = command_file.read().strip()
            os.remove(cmd_path)
        except OSError:
            time.sleep(0.2)
            continue

        if not raw:
            continue

        try:
            cmd = json.loads(raw)
            if not isinstance(cmd, dict):
                raise ValueError("command must be a JSON object")
            action = cmd.get("action")

            if action == "connect":
                if not mt5.initialize():
                    connected = False
                    send(resp_path, {"connected": False, "error": mt5.last_error()})
                else:
                    try:
                        control_lock = acquire_terminal_lock(mt5)
                        connected = True
                        kill_switch_enabled = True
                        write_ea_kill_switch(mt5, True)
                        send(resp_path, {"connected": True, "message": "MT5 initialized; order switch locked"})
                    except Exception:
                        mt5.shutdown()
                        connected = False
                        release_terminal_lock(control_lock)
                        control_lock = None
                        raise

            elif action == "disconnect":
                if connected:
                    write_ea_kill_switch(mt5, True)
                mt5.shutdown()
                connected = False
                kill_switch_enabled = True
                release_terminal_lock(control_lock)
                control_lock = None
                send(resp_path, {
                    "connected": False,
                    "kill_switch": True,
                    "message": "disconnected; order switch locked",
                })

            elif action == "set_kill_switch":
                enabled = cmd.get("enabled")
                if not isinstance(enabled, bool):
                    raise ValueError("enabled must be a boolean")
                if not connected:
                    send(resp_path, {"error": "not connected"})
                    continue
                if enabled:
                    kill_switch_enabled = True
                    write_ea_kill_switch(mt5, True)
                else:
                    write_ea_kill_switch(mt5, False)
                    kill_switch_enabled = False
                send(resp_path, {"kill_switch": kill_switch_enabled})

            elif action == "account_info":
                if not connected:
                    send(resp_path, {"error": "not connected"})
                    continue
                info = mt5.account_info()
                if info is None:
                    send(resp_path, {"error": "account_info failed", "detail": mt5.last_error()})
                else:
                    send(resp_path, {
                        "connected": True,
                        "balance": info.balance,
                        "equity": info.equity,
                        "profit": info.profit,
                        "margin": info.margin,
                        "margin_free": info.margin_free,
                    })

            elif action == "symbol_info":
                if not connected:
                    send(resp_path, {"error": "not connected"})
                    continue
                symbol = cmd.get("symbol", "XAUUSD")
                if not mt5.symbol_select(symbol, True):
                    send(resp_path, {"error": f"cannot select {symbol}", "detail": mt5.last_error()})
                    continue
                tick = mt5.symbol_info_tick(symbol)
                info = mt5.symbol_info(symbol)
                if tick is None or info is None:
                    send(resp_path, {"error": f"no data for {symbol}", "detail": mt5.last_error()})
                else:
                    send(resp_path, {
                        "connected": True,
                        "symbol": symbol,
                        "bid": tick.bid,
                        "ask": tick.ask,
                        "last": tick.last,
                        "volume": tick.volume,
                        "point": info.point,
                        "digits": info.digits,
                    })

            elif action == "market_order":
                if not connected:
                    send(resp_path, {"error": "not connected"})
                    continue
                if mt5.account_info() is None:
                    kill_switch_enabled = True
                    try:
                        write_ea_kill_switch(mt5, True)
                    except Exception as error:
                        print(f"Could not persist lock after MT5 disconnect: {error}", file=sys.stderr)
                    send(resp_path, {"error": "MetaTrader account unavailable; entries locked"})
                    continue
                if kill_switch_enabled:
                    send(resp_path, {"error": "order kill switch is enabled"})
                    continue
                symbol = cmd.get("symbol")
                if not isinstance(symbol, str) or not symbol.strip():
                    raise ValueError("symbol is required")
                if not mt5.symbol_select(symbol, True):
                    send(resp_path, {"error": f"cannot select {symbol}", "detail": mt5.last_error()})
                    continue
                tick = mt5.symbol_info_tick(symbol)
                info = mt5.symbol_info(symbol)
                if tick is None or info is None:
                    send(resp_path, {"error": f"no data for {symbol}", "detail": mt5.last_error()})
                    continue

                request = build_market_order_request(
                    symbol,
                    cmd.get("type"),
                    cmd.get("volume"),
                    cmd.get("sl_distance"),
                    cmd.get("tp_distance"),
                    info,
                    tick,
                )
                check = mt5.order_check(request)
                if check is None or check.retcode != 0:
                    send(resp_path, {
                        "error": "broker rejected order validation",
                        "detail": mt5.last_error(),
                        "comment": getattr(check, "comment", "") if check is not None else "",
                    })
                    continue
                result = mt5.order_send(request)
                if result is None:
                    send(resp_path, {"error": "order_send returned None", "detail": mt5.last_error()})
                elif result.retcode not in (
                    mt5.TRADE_RETCODE_DONE,
                    mt5.TRADE_RETCODE_DONE_PARTIAL,
                ):
                    send(resp_path, {
                        "error": f"order failed: {result.retcode}",
                        "detail": mt5.last_error(),
                        "comment": getattr(result, "comment", ""),
                    })
                else:
                    send(resp_path, {
                        "connected": True,
                        "order": result.order,
                        "deal": result.deal,
                        "volume": result.volume,
                        "price": result.price,
                        "sl": request["sl"],
                        "tp": request["tp"],
                        "comment": getattr(result, "comment", ""),
                    })

            else:
                send(resp_path, {"error": f"unknown action: {action}"})

        except (json.JSONDecodeError, TypeError, ValueError, OverflowError) as error:
            send(resp_path, {"error": str(error)})
        except Exception as error:
            send(resp_path, {"error": "exception", "detail": str(error)})


if __name__ == "__main__":
    raise SystemExit(main())

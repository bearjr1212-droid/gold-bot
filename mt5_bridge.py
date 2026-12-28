#!/usr/bin/env python3
"""
MT5 bridge: reads command JSON from cmd_path, executes via MetaTrader5,
writes response JSON to resp_path. Loops forever until killed.
"""
import json
import os
import sys
import time

import MetaTrader5 as mt5


def send(resp_path, obj):
    tmp = resp_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, resp_path)


def main():
    if len(sys.argv) < 3:
        print("usage: mt5_bridge.py <cmd_path> <resp_path>", file=sys.stderr)
        return 1
    cmd_path = sys.argv[1]
    resp_path = sys.argv[2]

    # clear stale files
    for p in (cmd_path, resp_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass

    connected = False

    while True:
        try:
            if not os.path.exists(cmd_path):
                time.sleep(0.2)
                continue
            with open(cmd_path) as f:
                raw = f.read().strip()
            os.remove(cmd_path)
        except OSError:
            time.sleep(0.2)
            continue

        if not raw:
            continue

        try:
            cmd = json.loads(raw)
        except json.JSONDecodeError:
            send(resp_path, {"error": "invalid json"})
            continue

        action = cmd.get("action")
        symbol = cmd.get("symbol", "XAUUSD")
        volume = float(cmd.get("volume", 0.01))
        otype = cmd.get("type", "buy")

        try:
            if action == "connect":
                if not mt5.initialize():
                    connected = False
                    send(resp_path, {"connected": False, "error": mt5.last_error()})
                else:
                    connected = True
                    send(resp_path, {"connected": True, "message": "MT5 initialized"})

            elif action == "disconnect":
                mt5.shutdown()
                connected = False
                send(resp_path, {"connected": False, "message": "disconnected"})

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
                if not mt5.symbol_select(symbol, True):
                    send(resp_path, {"error": f"cannot select {symbol}", "detail": mt5.last_error()})
                    continue
                tick = mt5.symbol_info_tick(symbol)
                si = mt5.symbol_info(symbol)
                if tick is None or si is None:
                    send(resp_path, {"error": f"no data for {symbol}", "detail": mt5.last_error()})
                else:
                    send(resp_path, {
                        "connected": True,
                        "symbol": symbol,
                        "bid": tick.bid,
                        "ask": tick.ask,
                        "last": tick.last,
                        "volume": tick.volume,
                        "point": si.point,
                        "digits": si.digits,
                    })

            elif action == "market_order":
                if not connected:
                    send(resp_path, {"error": "not connected"})
                    continue
                if not mt5.symbol_select(symbol, True):
                    send(resp_path, {"error": f"cannot select {symbol}"})
                    continue
                tick = mt5.symbol_info_tick(symbol)
                if tick is None:
                    send(resp_path, {"error": "no tick"})
                    continue

                if otype == "buy":
                    order_type = mt5.ORDER_TYPE_BUY
                    price = tick.ask
                else:
                    order_type = mt5.ORDER_TYPE_SELL
                    price = tick.bid

                request = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": symbol,
                    "volume": volume,
                    "type": order_type,
                    "price": price,
                    "deviation": 10,
                    "magic": 4000100,
                    "comment": "GoldSwing GUI",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }
                result = mt5.order_send(request)
                if result is None:
                    send(resp_path, {"error": "order_send returned None", "detail": mt5.last_error()})
                elif result.retcode != mt5.TRADE_RETCODE_DONE:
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
                        "comment": getattr(result, "comment", ""),
                    })

            else:
                send(resp_path, {"error": f"unknown action: {action}"})

        except Exception as e:
            send(resp_path, {"error": "exception", "detail": str(e)})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Loopback-only browser dashboard for a local MetaTrader 5 terminal."""
from __future__ import annotations

import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

from mt5_control_lock import acquire_terminal_lock, release_terminal_lock
from mt5_bridge import build_market_order_request, mt5, write_ea_kill_switch
from logging_config import setup_logging


PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GoldSwing MT5 Dashboard</title>
  <style>
    :root { color-scheme: dark; font: 16px system-ui, sans-serif; background: #10151d; color: #e8edf5; }
    body { max-width: 860px; margin: 2rem auto; padding: 0 1rem; }
    h1 { margin-bottom: .2rem; } .muted { color: #9eacbd; }
    .card { background: #1a2330; border: 1px solid #334255; border-radius: 12px; padding: 1.2rem; margin: 1rem 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(170px,1fr)); gap: .8rem; }
    label { display: grid; gap: .35rem; color: #c5d0df; }
    input { background: #10151d; color: white; border: 1px solid #46566b; border-radius: 6px; padding: .65rem; }
    button { border: 0; border-radius: 7px; padding: .7rem 1rem; font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .45; cursor: not-allowed; }
    .safe { background: #d7a640; color: #19130a; } .buy { background: #36b37e; color: #081b12; }
    .sell { background: #ef6a62; color: #260a08; } .row { display: flex; gap: .7rem; flex-wrap: wrap; align-items: center; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; color: #b9c9dc; }
    table { width: 100%; border-collapse: collapse; } td, th { text-align: left; padding: .5rem; border-bottom: 1px solid #334255; }
    .warning { color: #f0bf5b; }
  </style>
</head>
<body>
  <h1>GoldSwing MT5</h1>
  <div class="muted">Local dashboard · orders require attached broker-side SL/TP</div>
  <section class="card">
    <div class="row"><strong>Terminal:</strong> <span id="connection">Checking…</span>
      <button id="refresh" type="button">Refresh</button></div>
    <pre id="account" class="muted"></pre>
  </section>
  <section class="card">
    <h2>Order controls</h2>
    <p class="warning">New entries start locked. Unlocking allows orders from this dashboard and, when enabled in the EA, new MQL5 strategy entries. Existing positions are not automatically closed.</p>
    <div class="row">
      <button id="kill" class="safe" type="button" disabled>Loading safety state…</button>
      <span id="safety"></span>
    </div>
  </section>
  <section class="card">
    <h2>Protected market order</h2>
    <div class="grid">
      <label>Symbol<input id="symbol" value="XAUUSD" maxlength="31"></label>
      <label>Volume (lots)<input id="volume" type="number" value="0.01" min="0.01" step="0.01"></label>
      <label>Stop distance (price units)<input id="sl" type="number" min="0.01" step="0.01" required></label>
      <label>Target distance (price units)<input id="tp" type="number" min="0.01" step="0.01" required></label>
    </div>
    <p class="muted">Broker volume steps, current quote, protective-price distance and broker order-check are validated before submission.</p>
    <div class="row">
      <button id="buy" class="buy" type="button" disabled>Buy</button>
      <button id="sell" class="sell" type="button" disabled>Sell</button>
    </div>
    <pre id="result"></pre>
  </section>
  <section class="card">
    <h2>Open positions</h2>
    <div id="positions" class="muted">Loading…</div>
  </section>
  <script>
    const $ = id => document.getElementById(id);
    let orderLocked = true;
    let connected = false;
    let pending = false;
    function updateButtons() {
      $("buy").disabled = !connected || orderLocked || pending;
      $("sell").disabled = !connected || orderLocked || pending;
      $("kill").disabled = !connected || pending;
      $("kill").textContent = orderLocked ? "Unlock new entries" : "KILL SWITCH — Lock entries";
      $("safety").textContent = orderLocked ? "LOCKED" : "UNLOCKED";
    }
    async function api(path, body) {
      const response = await fetch(path, {
        method: body === undefined ? "GET" : "POST",
        headers: body === undefined ? {} : {"Content-Type": "application/json"},
        body: body === undefined ? undefined : JSON.stringify(body)
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.statusText);
      return data;
    }
    async function refresh() {
      try {
        const status = await api("/api/status");
        connected = status.connected;
        orderLocked = status.kill_switch_enabled;
        $("connection").textContent = connected ? "Connected" : "Disconnected";
        $("account").textContent = connected
          ? `Balance ${status.account.balance} · Equity ${status.account.equity} · Floating P/L ${status.account.profit}`
          : status.error || "MT5 terminal unavailable";
        if (status.positions.length) {
          $("positions").innerHTML = "<table><thead><tr><th>Symbol</th><th>Side</th><th>Lots</th><th>Open</th><th>SL</th><th>TP</th><th>P/L</th></tr></thead><tbody>" +
            status.positions.map(p => `<tr><td>${escapeHtml(p.symbol)}</td><td>${p.side}</td><td>${p.volume}</td><td>${p.open_price}</td><td>${p.sl}</td><td>${p.tp}</td><td>${p.profit}</td></tr>`).join("") +
            "</tbody></table>";
        } else {
          $("positions").textContent = "No open positions.";
        }
        updateButtons();
      } catch (error) {
        connected = false;
        $("connection").textContent = "Unavailable";
        $("account").textContent = error.message;
        updateButtons();
      }
    }
    function escapeHtml(value) {
      return String(value).replace(/[&<>"']/g, ch =>
        ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
    }
    async function placeOrder(side) {
      const order = {
        symbol: $("symbol").value.trim(),
        type: side,
        volume: $("volume").value,
        sl_distance: $("sl").value,
        tp_distance: $("tp").value
      };
      if (!order.symbol || !Number(order.volume) || !Number(order.sl_distance) || !Number(order.tp_distance)) {
        $("result").textContent = "Enter a symbol, valid volume, stop distance and target distance.";
        return;
      }
      const summary = `${side.toUpperCase()} ${order.symbol} at market\n` +
        `Volume: ${order.volume} lots\nStop distance: ${order.sl_distance}\n` +
        `Target distance: ${order.tp_distance}\n\nSubmit this protected order?`;
      if (!window.confirm(summary)) return;
      pending = true;
      updateButtons();
      try {
        $("result").textContent = JSON.stringify(await api("/api/order", {...order, confirmed: true}), null, 2);
      } catch (error) {
        $("result").textContent = `Order not sent: ${error.message}`;
      } finally {
        pending = false;
        updateButtons();
        await refresh();
      }
    }
    $("kill").addEventListener("click", async () => {
      const enable = orderLocked;
      if (enable && !window.confirm("Unlock new order placement? Each manual order still requires confirmation.")) return;
      pending = true;
      if (!enable) {
        orderLocked = true;
        updateButtons();
      }
      updateButtons();
      try {
        const state = await api("/api/kill-switch", {enabled: !enable});
        orderLocked = state.kill_switch_enabled;
        $("result").textContent = state.kill_switch_enabled
          ? "New entries locked. Existing positions remain open."
          : "New entries enabled.";
      } catch (error) {
        orderLocked = true;
        $("result").textContent = `Safety state update failed: ${error.message}`;
      } finally {
        pending = false;
        updateButtons();
      }
    });
    $("buy").addEventListener("click", () => placeOrder("buy"));
    $("sell").addEventListener("click", () => placeOrder("sell"));
    $("refresh").addEventListener("click", refresh);
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>"""


class DashboardServer(HTTPServer):
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    server_version = "GoldSwingLocal/1.0"

    def _send_json(self, status, body):
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > 8192:
            raise ValueError("request body must be between 1 and 8192 bytes")
        body = json.loads(self.rfile.read(length))
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        return body

    def _check_origin(self):
        expected_host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != expected_host:
            raise PermissionError("only the loopback dashboard host is accepted")
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{expected_host}":
            raise PermissionError("cross-origin requests are not allowed")

    def do_GET(self):
        try:
            self._check_origin()
        except PermissionError as error:
            self._send_json(403, {"error": str(error)})
            return
        path = urlparse(self.path).path
        if path == "/":
            page = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(page)
            return
        if path != "/api/status":
            self._send_json(404, {"error": "not found"})
            return
        account = mt5.account_info()
        if account is None:
            if not self.server.kill_switch_enabled:
                self.server.kill_switch_enabled = True
                try:
                    write_ea_kill_switch(mt5, True)
                except Exception as error:
                    print(f"[web] could not persist lock after terminal disconnect: {error}")
            self._send_json(200, {
                "connected": False,
                "kill_switch_enabled": True,
                "error": str(mt5.last_error()),
                "positions": [],
            })
            return
        positions = mt5.positions_get()
        if positions is None:
            self._send_json(503, {
                "error": "could not read open positions",
                "detail": str(mt5.last_error()),
            })
            return
        side_names = {
            mt5.POSITION_TYPE_BUY: "BUY",
            mt5.POSITION_TYPE_SELL: "SELL",
        }
        self._send_json(200, {
            "connected": True,
            "kill_switch_enabled": self.server.kill_switch_enabled,
            "account": {
                "balance": account.balance,
                "equity": account.equity,
                "profit": account.profit,
                "margin_free": account.margin_free,
            },
            "positions": [{
                "symbol": position.symbol,
                "side": side_names.get(position.type, "UNKNOWN"),
                "volume": position.volume,
                "open_price": position.price_open,
                "sl": position.sl,
                "tp": position.tp,
                "profit": position.profit,
            } for position in positions],
        })

    def do_POST(self):
        try:
            self._check_origin()
            body = self._read_json()
            path = urlparse(self.path).path
            if path == "/api/kill-switch":
                enabled = body.get("enabled")
                if not isinstance(enabled, bool):
                    raise ValueError("enabled must be a boolean")
                if mt5.account_info() is None:
                    self._send_json(503, {"error": "MetaTrader terminal is not connected"})
                    return
                if enabled:
                    self.server.kill_switch_enabled = True
                    write_ea_kill_switch(mt5, True)
                else:
                    write_ea_kill_switch(mt5, False)
                    self.server.kill_switch_enabled = False
                self._send_json(200, {"kill_switch_enabled": enabled})
                return

            if path != "/api/order":
                self._send_json(404, {"error": "not found"})
                return
            if body.get("confirmed") is not True:
                raise ValueError("explicit order confirmation is required")
            if self.server.kill_switch_enabled:
                self._send_json(423, {"error": "order kill switch is enabled"})
                return
            if mt5.account_info() is None:
                self._send_json(503, {"error": "MetaTrader terminal is not connected"})
                return
            symbol = body.get("symbol")
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError("symbol is required")
            if not mt5.symbol_select(symbol, True):
                raise ValueError(f"cannot select symbol {symbol}: {mt5.last_error()}")
            info = mt5.symbol_info(symbol)
            tick = mt5.symbol_info_tick(symbol)
            if info is None or tick is None:
                raise ValueError(f"no current quote for {symbol}: {mt5.last_error()}")
            request = build_market_order_request(
                symbol,
                body.get("type"),
                body.get("volume"),
                body.get("sl_distance"),
                body.get("tp_distance"),
                info,
                tick,
            )
            checked = mt5.order_check(request)
            if checked is None or checked.retcode != 0:
                self._send_json(422, {
                    "error": "broker rejected order validation",
                    "detail": str(mt5.last_error()),
                    "comment": getattr(checked, "comment", "") if checked else "",
                })
                return
            result = mt5.order_send(request)
            if result is None or result.retcode not in (
                mt5.TRADE_RETCODE_DONE,
                mt5.TRADE_RETCODE_DONE_PARTIAL,
            ):
                self._send_json(422, {
                    "error": "order execution failed",
                    "retcode": getattr(result, "retcode", None),
                    "detail": str(mt5.last_error()),
                    "comment": getattr(result, "comment", "") if result else "",
                })
                return
            self._send_json(200, {
                "order": result.order,
                "deal": result.deal,
                "volume": result.volume,
                "price": result.price,
                "sl": request["sl"],
                "tp": request["tp"],
                "comment": getattr(result, "comment", ""),
            })
        except PermissionError as error:
            self._send_json(403, {"error": str(error)})
        except (json.JSONDecodeError, TypeError, ValueError, OverflowError) as error:
            self._send_json(400, {"error": str(error)})
        except Exception as error:
            self._send_json(500, {"error": str(error)})

    def log_message(self, fmt, *args):
        logging.info("web_request", extra_fields={"detail": fmt % args})


def main() -> None:
    from config import load_settings

    settings = load_settings()
    setup_logging(settings.log_level)
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=settings.dashboard_port)
    parser.add_argument("--mt5-path", default=None, help="Optional terminal executable path.")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        raise SystemExit("--port must be between 1024 and 65535")
    initialized = mt5.initialize(args.mt5_path) if args.mt5_path else mt5.initialize()
    if not initialized:
        raise SystemExit(f"MetaTrader 5 initialization failed: {mt5.last_error()}")
    try:
        control_lock = acquire_terminal_lock(mt5)
    except Exception as error:
        mt5.shutdown()
        raise SystemExit(str(error)) from error
    try:
        write_ea_kill_switch(mt5, True)
        server = DashboardServer(("127.0.0.1", args.port), Handler)
        server.kill_switch_enabled = True
        server.heartbeat_stop = threading.Event()

        def write_heartbeat():
            while not server.heartbeat_stop.wait(3.0):
                if server.kill_switch_enabled:
                    continue
                try:
                    if mt5.account_info() is None:
                        server.kill_switch_enabled = True
                        write_ea_kill_switch(mt5, True)
                    else:
                        write_ea_kill_switch(mt5, False)
                except Exception as error:
                    print(f"[web] kill-switch heartbeat failed; locking entries: {error}")
                    server.kill_switch_enabled = True
                    try:
                        write_ea_kill_switch(mt5, True)
                    except Exception as lock_error:
                        print(f"[web] could not persist locked state: {lock_error}")

        heartbeat_thread = threading.Thread(target=write_heartbeat, daemon=True)
        heartbeat_thread.start()
        print(f"Dashboard: http://127.0.0.1:{args.port} (new entries locked)")
        try:
            server.serve_forever()
        finally:
            server.heartbeat_stop.set()
            heartbeat_thread.join(timeout=4.0)
            try:
                write_ea_kill_switch(mt5, True)
            except Exception as error:
                print(f"[web] could not write locked state during shutdown: {error}")
            server.server_close()
    finally:
        mt5.shutdown()
        release_terminal_lock(control_lock)


if __name__ == "__main__":
    main()

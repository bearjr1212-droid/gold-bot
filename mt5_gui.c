#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <shlwapi.h>

#pragma comment(lib, "shlwapi.lib")

/* ---------- Control IDs ---------- */
#define ID_CONNECT   1001
#define ID_DISCONNECT 1002
#define ID_ACCOUNT   1003
#define ID_PRICE     1004
#define ID_BUY       1005
#define ID_SELL      1006
#define ID_LOG       1007
#define ID_SYMBOL    1008
#define ID_VOLUME    1009

#define TIMER_POLL   1
#define POLL_MS      500

/* ---------- Paths ---------- */
static char g_cmd_path[MAX_PATH];
static char g_resp_path[MAX_PATH];
static char g_bridge_path[MAX_PATH];

static bool g_connected = false;
static HWND g_hwnd_log = NULL;
static HWND g_hwnd_status = NULL;
static HWND g_hwnd_symbol = NULL;
static HWND g_hwnd_volume = NULL;
static HWND g_hwnd_connect_btn = NULL;
static HWND g_hwnd_disconnect_btn = NULL;

/* ---------- Helpers ---------- */
static void log_msg(const char *fmt, ...) {
    if (!g_hwnd_log) return;
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    int len = GetWindowTextLengthA(g_hwnd_log);
    SendMessageA(g_hwnd_log, EM_SETSEL, (WPARAM)len, (LPARAM)len);
    SendMessageA(g_hwnd_log, EM_REPLACESEL, 0, (LPARAM)buf);
    SendMessageA(g_hwnd_log, EM_REPLACESEL, 0, (LPARAM)"\r\n");
}

static void set_status(const char *text) {
    if (g_hwnd_status) SetWindowTextA(g_hwnd_status, text);
}

static bool write_command(const char *action, const char *symbol, double volume, const char *type) {
    FILE *f = fopen(g_cmd_path, "w");
    if (!f) { log_msg("ERR: cannot write command file"); return false; }
    fprintf(f, "{\"action\":\"%s\"", action);
    if (symbol) fprintf(f, ",\"symbol\":\"%s\"", symbol);
    if (volume > 0) fprintf(f, ",\"volume\":%.2f", volume);
    if (type) fprintf(f, ",\"type\":\"%s\"", type);
    fprintf(f, "}\n");
    fclose(f);
    return true;
}

static bool read_response(char *buf, int bufsize) {
    FILE *f = fopen(g_resp_path, "r");
    if (!f) return false;
    size_t n = fread(buf, 1, bufsize - 1, f);
    fclose(f);
    buf[n] = '\0';
    DeleteFileA(g_resp_path);
    return n > 0;
}

static bool file_exists(const char *path) {
    return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
}

/* ---------- MT5 actions ---------- */
static void mt5_connect() {
    if (!write_command("connect", NULL, 0, NULL)) return;
    log_msg("-> connect");
}

static void mt5_disconnect() {
    if (!write_command("disconnect", NULL, 0, NULL)) return;
    log_msg("-> disconnect");
    g_connected = false;
    EnableWindow(g_hwnd_connect_btn, TRUE);
    EnableWindow(g_hwnd_disconnect_btn, FALSE);
    set_status("Disconnected");
}

static void mt5_account() {
    if (!g_connected) { log_msg("ERR: not connected"); return; }
    if (!write_command("account_info", NULL, 0, NULL)) return;
    log_msg("-> account_info");
}

static void mt5_price() {
    if (!g_connected) { log_msg("ERR: not connected"); return; }
    char sym[32] = "";
    GetWindowTextA(g_hwnd_symbol, sym, sizeof(sym));
    if (!write_command("symbol_info", sym, 0, NULL)) return;
    log_msg("-> symbol_info %s", sym);
}

static void mt5_trade(const char *type) {
    if (!g_connected) { log_msg("ERR: not connected"); return; }
    char sym[32] = "";
    GetWindowTextA(g_hwnd_symbol, sym, sizeof(sym));
    char vol[16] = "";
    GetWindowTextA(g_hwnd_volume, vol, sizeof(vol));
    double v = atof(vol);
    if (v <= 0) v = 0.01;
    if (!write_command("market_order", sym, v, type)) return;
    log_msg("-> %s %s vol=%.2f", type, sym, v);
}

/* ---------- Bridge process ---------- */
static void launch_bridge() {
    char cmd[MAX_PATH * 2];
    snprintf(cmd, sizeof(cmd), "python \"%s\" \"%s\" \"%s\"", g_bridge_path, g_cmd_path, g_resp_path);
    PROCESS_INFORMATION pi = {0};
    STARTUPINFOA si = {0};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    CreateProcessA(NULL, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    if (pi.hProcess) CloseHandle(pi.hProcess);
    if (pi.hThread) CloseHandle(pi.hThread);
}

/* ---------- Window procedure ---------- */
LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CREATE: {
            HWND h;
            int y = 20;

            h = CreateWindowA("STATIC", "Symbol:", WS_VISIBLE | WS_CHILD, 20, y, 60, 20, hwnd, (HMENU)0, NULL, NULL);
            g_hwnd_symbol = CreateWindowA("EDIT", "XAUUSD", WS_VISIBLE | WS_CHILD | WS_BORDER | ES_AUTOHSCROLL,
                                          80, y - 3, 100, 24, hwnd, (HMENU)ID_SYMBOL, NULL, NULL);
            h = CreateWindowA("STATIC", "Vol:", WS_VISIBLE | WS_CHILD, 190, y, 30, 20, hwnd, (HMENU)0, NULL, NULL);
            g_hwnd_volume = CreateWindowA("EDIT", "0.01", WS_VISIBLE | WS_CHILD | WS_BORDER | ES_AUTOHSCROLL,
                                          220, y - 3, 60, 24, hwnd, (HMENU)ID_VOLUME, NULL, NULL);
            y += 40;

            g_hwnd_connect_btn = CreateWindowA("BUTTON", "Connect MT5", WS_VISIBLE | WS_CHILD | BS_DEFPUSHBUTTON,
                                               20, y, 110, 30, hwnd, (HMENU)ID_CONNECT, NULL, NULL);
            g_hwnd_disconnect_btn = CreateWindowA("BUTTON", "Disconnect", WS_VISIBLE | WS_CHILD | BS_PUSHBUTTON,
                                                  140, y, 110, 30, hwnd, (HMENU)ID_DISCONNECT, NULL, NULL);
            EnableWindow(g_hwnd_disconnect_btn, FALSE);
            HWND h_acc = CreateWindowA("BUTTON", "Account", WS_VISIBLE | WS_CHILD, 260, y, 80, 30, hwnd, (HMENU)ID_ACCOUNT, NULL, NULL);
            HWND h_px = CreateWindowA("BUTTON", "Price", WS_VISIBLE | WS_CHILD, 350, y, 80, 30, hwnd, (HMENU)ID_PRICE, NULL, NULL);
            y += 40;

            HWND h_buy = CreateWindowA("BUTTON", "BUY", WS_VISIBLE | WS_CHILD, 20, y, 100, 35, hwnd, (HMENU)ID_BUY, NULL, NULL);
            HWND h_sell = CreateWindowA("BUTTON", "SELL", WS_VISIBLE | WS_CHILD, 130, y, 100, 35, hwnd, (HMENU)ID_SELL, NULL, NULL);
            y += 45;

            g_hwnd_status = CreateWindowA("STATIC", "Disconnected", WS_VISIBLE | WS_CHILD, 20, y, 200, 22, hwnd, (HMENU)0, NULL, NULL);
            y += 30;

            g_hwnd_log = CreateWindowA("EDIT", "", WS_VISIBLE | WS_CHILD | WS_BORDER | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL,
                                       20, y, 560, 220, hwnd, (HMENU)ID_LOG, NULL, NULL);
            SendMessageA(g_hwnd_log, EM_LIMITTEXT, 65535, 0);

            /* resolve paths next to the exe */
            GetModuleFileNameA(NULL, g_cmd_path, MAX_PATH);
            PathRemoveFileSpecA(g_cmd_path);
            snprintf(g_cmd_path + strlen(g_cmd_path), MAX_PATH - strlen(g_cmd_path), "\\mt5_command.json");
            strcpy(g_resp_path, g_cmd_path);
            char *dot = strrchr(g_resp_path, '.');
            if (dot) strcpy(dot, "_response.json");

            GetModuleFileNameA(NULL, g_bridge_path, MAX_PATH);
            PathRemoveFileSpecA(g_bridge_path);
            snprintf(g_bridge_path + strlen(g_bridge_path), MAX_PATH - strlen(g_bridge_path), "\\mt5_bridge.py");

            log_msg("GoldSwing MT5 GUI ready");
            log_msg("Bridge: %s", g_bridge_path);
            log_msg("Command file: %s", g_cmd_path);
            SetTimer(hwnd, TIMER_POLL, POLL_MS, NULL);
            return 0;
        }

        case WM_COMMAND: {
            int id = LOWORD(wParam);
            switch (id) {
                case ID_CONNECT:
                    launch_bridge();
                    mt5_connect();
                    g_connected = true;
                    EnableWindow(g_hwnd_connect_btn, FALSE);
                    EnableWindow(g_hwnd_disconnect_btn, TRUE);
                    set_status("Connecting...");
                    break;
                case ID_DISCONNECT:
                    mt5_disconnect();
                    break;
                case ID_ACCOUNT:
                    mt5_account();
                    break;
                case ID_PRICE:
                    mt5_price();
                    break;
                case ID_BUY:
                    mt5_trade("buy");
                    break;
                case ID_SELL:
                    mt5_trade("sell");
                    break;
            }
            return 0;
        }

        case WM_TIMER: {
            if (wParam != TIMER_POLL) break;
            char resp[4096];
            if (read_response(resp, sizeof(resp))) {
                log_msg("<- %s", resp);
                /* parse simple fields for status */
                if (strstr(resp, "\"connected\":true")) {
                    g_connected = true;
                    set_status("Connected");
                    EnableWindow(g_hwnd_connect_btn, FALSE);
                    EnableWindow(g_hwnd_disconnect_btn, TRUE);
                } else if (strstr(resp, "\"connected\":false") || strstr(resp, "\"error\":\"not connected\"")) {
                    g_connected = false;
                    set_status("Disconnected");
                    EnableWindow(g_hwnd_connect_btn, TRUE);
                    EnableWindow(g_hwnd_disconnect_btn, FALSE);
                }
            }
            return 0;
        }

        case WM_DESTROY:
            KillTimer(hwnd, TIMER_POLL);
            mt5_disconnect();
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

/* ---------- Entry point ---------- */
int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, LPSTR lpCmdLine, int nCmdShow) {
    const char *CLASS = "GoldSwingMT5GUI";
    WNDCLASSEXA wc = {0};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursorA(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = CLASS;
    if (!RegisterClassExA(&wc)) return 1;

    HWND hwnd = CreateWindowExA(0, CLASS, "GoldSwing MT5 GUI",
                                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                                CW_USEDEFAULT, CW_USEDEFAULT, 620, 420,
                                NULL, NULL, hInstance, NULL);
    if (!hwnd) return 1;

    MSG msg;
    while (GetMessageA(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    return (int)msg.wParam;
}

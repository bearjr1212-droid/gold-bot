import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent


class MQLContractTests(unittest.TestCase):
    def test_calendar_fail_closed_is_applied_to_query_errors(self):
        ea = (
            ROOT / "advisors" / "GoldSwing_HighRisk_4K_AI.mq5"
        ).read_text(encoding="utf-8")
        self.assertIn("return(CalendarFailClosed);", ea)

    def test_bridge_has_ready_handshake(self):
        bridge = (ROOT / "mt5_bridge.py").read_text(encoding="utf-8")
        gui = (ROOT / "mt5_gui.c").read_text(encoding="utf-8")
        self.assertIn('"ready": True', bridge)
        self.assertIn('strstr(resp, "\\"ready\\"")', gui)
        self.assertIn("g_waiting_for_bridge", gui)
        self.assertIn('separators=(",", ":")', bridge)

    def test_machine_specific_paths_are_not_hardcoded(self):
        files = [
            ROOT / "run_gold_sweep.ps1",
            ROOT / "convert_hf.py",
            ROOT / "inspect_jsonl.py",
        ]
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(r"C:\Users\bearj", text)

    def test_required_dependencies_are_declared(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("MetaTrader5", requirements)
        self.assertIn("datasets", requirements)

    def test_ea_external_kill_switch_fails_closed(self):
        ea = (
            ROOT / "advisors" / "GoldSwing_HighRisk_4K_AI.mq5"
        ).read_text(encoding="utf-8")
        self.assertIn("input bool UseExternalKillSwitch=true;", ea)
        self.assertIn('FileOpen("GoldBotKillSwitch.txt"', ea)
        self.assertIn('StringSubstr(state,0,separator)!="ENABLED"', ea)
        self.assertIn("now-heartbeat>10", ea)

    def test_ea_reports_entry_blocks_and_uses_server_day_history(self):
        ea = (
            ROOT / "advisors" / "GoldSwing_HighRisk_4K_AI.mq5"
        ).read_text(encoding="utf-8")
        self.assertIn('input bool VerboseDebugLogs=true;', ea)
        self.assertIn("spreadUSD=%.5f buySignal=%s sellSignal=%s", ea)
        self.assertIn('LogOnnxErrorThrottled("OnnxRun failed");', ea)
        self.assertIn("trade.ResultRetcodeDescription()", ea)
        self.assertIn("HistorySelect(todayStart,serverNow)", ea)
        self.assertIn(
            "HistoryDealGetInteger(ticket,DEAL_ENTRY)==DEAL_ENTRY_INOUT", ea
        )
        self.assertIn("if(!historyAvailable)\n      return;", ea)
        self.assertIn(
            "if(calendarFilterDisabled && now<calendarRetryTime)\n"
            "      return(CalendarFailClosed);",
            ea,
        )

    def test_indicator_arrays_support_series_ordering(self):
        ea = (
            ROOT / "advisors" / "GoldSwing_HighRisk_4K_AI.mq5"
        ).read_text(encoding="utf-8")
        self.assertIn("double fastEMA[],slowEMA[],rsi[],atr[];", ea)
        self.assertNotIn("double fastEMA[3]", ea)

    def test_windows_ci_compiles_ea_with_metaeditor(self):
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )
        compiler = (ROOT / "scripts" / "compile_mql5.ps1").read_text(
            encoding="utf-8"
        )
        self.assertIn("mql5-compile:", workflow)
        self.assertIn("runs-on: windows-latest", workflow)
        self.assertIn("https://download.mql5.com/", workflow)
        self.assertIn("Get-AuthenticodeSignature", workflow)
        self.assertIn("scripts/compile_mql5.ps1", workflow)
        self.assertIn('"/compile:`"$stagedSource`""', compiler)
        self.assertIn(
            'if ($logText -notmatch "Result:\\s*0 errors,\\s*0 warnings")',
            compiler,
        )
        self.assertIn("non-empty EX5 file", compiler)


if __name__ == "__main__":
    unittest.main()

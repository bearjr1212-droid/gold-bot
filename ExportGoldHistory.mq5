#property strict
#property script_show_inputs

input string          ExportSymbol   = "";
input ENUM_TIMEFRAMES ExportTimeframe= PERIOD_M15;
input int             ExportDays     = 730;
input string          OutputFile     = "XAUUSD_M15_2y.csv";

void OnStart()
{
   string symbol=(ExportSymbol=="") ? _Symbol : ExportSymbol;
   if(ExportDays<1 || OutputFile=="")
   {
      Print("Invalid export settings.");
      return;
   }
   if(!SymbolSelect(symbol,true))
   {
      PrintFormat("Could not select symbol %s (error %d).",
                  symbol,GetLastError());
      return;
   }

   datetime to=TimeTradeServer();
   datetime from=to-(datetime)(ExportDays*86400);
   MqlRates rates[];
   ArraySetAsSeries(rates,true);
   ResetLastError();
   int copied=CopyRates(symbol,ExportTimeframe,from,to,rates);
   if(copied<=0)
   {
      PrintFormat("No history copied for %s (error %d).",
                  symbol,GetLastError());
      return;
   }

   int file=FileOpen(OutputFile,FILE_WRITE|FILE_CSV|FILE_ANSI,',');
   if(file==INVALID_HANDLE)
   {
      PrintFormat("Could not create %s (error %d).",
                  OutputFile,GetLastError());
      return;
   }

   FileWrite(file,"timestamp","open","high","low","close","spread");
   double point=SymbolInfoDouble(symbol,SYMBOL_POINT);
   for(int i=copied-1;i>=0;i--)
   {
      double spreadPrice=rates[i].spread*point;
      FileWrite(file,
         TimeToString(rates[i].time,TIME_DATE|TIME_MINUTES),
         DoubleToString(rates[i].open,8),
         DoubleToString(rates[i].high,8),
         DoubleToString(rates[i].low,8),
         DoubleToString(rates[i].close,8),
         DoubleToString(spreadPrice,8));
   }

   FileFlush(file);
   FileClose(file);
   PrintFormat("Exported %d bars to %s\\MQL5\\Files\\%s",
      copied,TerminalInfoString(TERMINAL_DATA_PATH),OutputFile);
   if(copied<ExportDays*24*4/2)
      Print("Warning: fewer bars than expected. Load more broker history and export again.");
}

#property indicator_chart_window
#property indicator_buffers 1
#property indicator_plots 1
#property indicator_label1 "GoldSwingTrend"
#property indicator_type1 DRAW_LINE
#property indicator_color1 clrDodgerBlue

double TrendBuffer[];
int OnInit()
{
   SetIndexBuffer(0, TrendBuffer, INDICATOR_DATA);
   return INIT_SUCCEEDED;
}

int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double &open[],
                const double &high[],
                const double &low[],
                const double &close[],
                const long &tick_volume[],
                const long &volume[],
                const int &spread[])
{
   int period = 20;
   if (rates_total < period) return 0;
   double k = 2.0 / (period + 1.0);
   if (prev_calculated == 0)
   {
      double sum = 0.0;
      for (int i = 0; i < period; i++) sum += close[i];
      TrendBuffer[period - 1] = sum / period;
      for (int i = period; i < rates_total; i++)
         TrendBuffer[i] = close[i] * k + TrendBuffer[i - 1] * (1.0 - k);
   }
   else
   {
      for (int i = prev_calculated; i < rates_total; i++)
         TrendBuffer[i] = close[i] * k + TrendBuffer[i - 1] * (1.0 - k);
   }
   return rates_total;
}

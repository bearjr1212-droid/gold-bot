#property indicator_separate_window
#property indicator_buffers 1
#property indicator_plots 1
#property indicator_label1 "GoldSwingMomentum"
#property indicator_type1 DRAW_LINE
#property indicator_color1 clrOrange

double MomentumBuffer[];
int OnInit()
{
   SetIndexBuffer(0, MomentumBuffer, INDICATOR_DATA);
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
   int period = 14;
   if (rates_total < period + 1) return 0;
   if (prev_calculated == 0)
   {
      for (int i = period; i < rates_total; i++)
      {
         double gain = 0.0;
         double loss = 0.0;
         for (int j = i - period + 1; j <= i; j++)
         {
            double change = close[j] - close[j - 1];
            if (change > 0.0) gain += change;
            else loss -= change;
         }
         double rs = (loss == 0.0) ? 100.0 : gain / loss;
         double rsi = 100.0 - 100.0 / (1.0 + rs);
         MomentumBuffer[i] = (rsi - 50.0) / 50.0;
      }
   }
   else
   {
      for (int i = prev_calculated; i < rates_total; i++)
      {
         double gain = 0.0;
         double loss = 0.0;
         for (int j = i - period + 1; j <= i; j++)
         {
            double change = close[j] - close[j - 1];
            if (change > 0.0) gain += change;
            else loss -= change;
         }
         double rs = (loss == 0.0) ? 100.0 : gain / loss;
         double rsi = 100.0 - 100.0 / (1.0 + rs);
         MomentumBuffer[i] = (rsi - 50.0) / 50.0;
      }
   }
   return rates_total;
}

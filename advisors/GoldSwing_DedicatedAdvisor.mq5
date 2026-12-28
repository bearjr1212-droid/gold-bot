#include <Trade\Trade.mqh>

input double LotSize = 0.10;
input int FastPeriod = 10;
input int SlowPeriod = 30;

CTrade trade;

int fastHandle;
int slowHandle;

int OnInit()
{
   fastHandle = iMA(_Symbol, _Period, FastPeriod, 0, MODE_EMA, PRICE_CLOSE);
   slowHandle = iMA(_Symbol, _Period, SlowPeriod, 0, MODE_EMA, PRICE_CLOSE);
   if (fastHandle == INVALID_HANDLE || slowHandle == INVALID_HANDLE) return INIT_FAILED;
   return INIT_SUCCEEDED;
}

void OnTick()
{
   double fast[2];
   double slow[2];
   if (CopyBuffer(fastHandle, 0, 0, 2, fast) < 2) return;
   if (CopyBuffer(slowHandle, 0, 0, 2, slow) < 2) return;

   if (fast[0] > slow[0] && fast[1] <= slow[1])
   {
      if (PositionsTotal() == 0)
         trade.Buy(LotSize, _Symbol);
   }
   else if (fast[0] < slow[0] && fast[1] >= slow[1])
   {
      if (PositionsTotal() == 0)
         trade.Sell(LotSize, _Symbol);
   }
}

void OnDeinit(const int reason)
{
   IndicatorRelease(fastHandle);
   IndicatorRelease(slowHandle);
}

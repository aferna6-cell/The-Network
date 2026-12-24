# Research log — paper-trading demo

Append-only record of every rebalance: what the model did and how the *previous*
basket actually performed. This is the compounding memory of the loop — each
entry is real data, not a forecast. Newest entries at the bottom.

## 2026-06-24 — inception
- **New basket:** AAPL, CRM, CVX, NFLX, XOM
- **Sold:** —
- **Bought:** AAPL 0.3334@$296.97, CRM 0.6405@$154.56, CVX 0.5785@$171.12, NFLX 1.3667@$72.44, XOM 0.7289@$135.81
- **Equity:** $500.00 (+0.00% since inception) · funded with $500 fake money

## 2026-07-24 — rebalance
- **Last basket realized:** +8.60% (SPY -0.02%, excess +8.62%)
- **New basket:** DIS, GOOGL, HD, ORCL, PEP
- **Sold:** NFLX 1.3667@$70.09, XOM 0.7289@$156.94, CRM 0.6405@$163.66, AAPL 0.3334@$333.02, CVX 0.5785@$194.79
- **Bought:** ORCL 0.9357@$114.99, GOOGL 0.3365@$319.74, DIS 1.1343@$94.85, PEP 0.7874@$136.64, HD 0.3231@$332.98
- **Equity:** $542.64 (+8.53% since inception) · vs SPY $499.92 (+42.72)

## 2026-08-24 — rebalance
- **Last basket realized:** +11.09% (SPY +3.32%, excess +7.77%)
- **New basket:** CRM, META, MRK, MSFT, ORCL
- **Sold:** GOOGL 0.3365@$348.06, DIS 1.1343@$110.61, PEP 0.7874@$144.67, HD 0.3231@$337.43, ORCL 0.0968@$142.45
- **Bought:** MSFT 0.2452@$487.31, META 0.2138@$559.02, CRM 0.5716@$209.06, MRK 0.7931@$150.66
- **Equity:** $602.83 (+20.57% since inception) · vs SPY $516.52 (+86.31)

## 2026-09-23 — rebalance
- **Last basket realized:** +9.64% (SPY +0.57%, excess +9.07%)
- **New basket:** BAC, CRM, CSCO, CVX, UNH
- **Sold:** ORCL 0.8388@$144.56, MSFT 0.2452@$500.59, META 0.2138@$744.1, MRK 0.7931@$148.08, CRM 0.0201@$237.58
- **Bought:** CSCO 1.231@$106.43, BAC 2.3395@$56, UNH 0.3529@$371.29, CVX 0.6375@$205.51
- **Equity:** $660.94 (+32.19% since inception) · vs SPY $519.46 (+141.48)

## 2026-10-23 — rebalance
- **Last basket realized:** +3.80% (SPY -0.50%, excess +4.30%)
- **New basket:** AMD, JNJ, META, NFLX, ORCL
- **Sold:** CRM 0.5514@$250.29, CSCO 1.231@$104.89, BAC 2.3395@$51.08, UNH 0.3529@$424.98, CVX 0.6375@$226.68
- **Bought:** NFLX 2.0287@$67.05, ORCL 1.0835@$125.54, META 0.2096@$648.85, JNJ 0.5083@$267.61, AMD 0.2678@$507.93
- **Equity:** $686.03 (+37.21% since inception) · vs SPY $516.85 (+169.17)

## 2026-11-24 — rebalance
- **Last basket realized:** -8.11% (SPY -5.45%, excess -2.65%)
- **New basket:** AMD, GOOGL, ORCL, UNH, V
- **Sold:** NFLX 2.0287@$58.1, META 0.2096@$597.6, JNJ 0.5083@$270.05
- **Bought:** UNH 0.3717@$336.08, GOOGL 0.4428@$282.1, ORCL 0.0154@$113.68, AMD 0.0077@$453.46, V 0.3051@$409.4
- **Equity:** $630.40 (+26.08% since inception) · vs SPY $488.66 (+141.74)

## 2026-12-24 — rebalance
- **Last basket realized:** +4.70% (SPY +1.68%, excess +3.02%)
- **New basket:** BAC, CRM, CSCO, JNJ, JPM
- **Sold:** ORCL 1.0989@$117.82, AMD 0.2755@$487.62, UNH 0.3717@$346.31, GOOGL 0.4428@$289.42, V 0.3051@$440.76
- **Bought:** CSCO 0.9983@$131.09, JNJ 0.5109@$256.17, JPM 0.4235@$308.99, CRM 0.8509@$153.8, BAC 2.791@$46.89
- **Equity:** $660.05 (+32.01% since inception) · vs SPY $496.88 (+163.17)

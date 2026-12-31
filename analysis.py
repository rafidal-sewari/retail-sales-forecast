from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
P=Path(__file__).resolve().parent
rng=np.random.default_rng(42)
dates=pd.date_range('2024-01-01',periods=730)
t=np.arange(len(dates)); promo=(dates.dayofweek==5).astype(int)
sales=np.maximum(0, 3500+2*t+500*np.sin(2*np.pi*t/7)+300*np.sin(2*np.pi*t/365.25)+600*promo+rng.normal(0,220,len(t)))
df=pd.DataFrame({'date':dates,'sales':sales.round(2),'promotion':promo}); df.to_csv(P/'sales.csv',index=False)
X=np.column_stack([t,np.sin(2*np.pi*t/7),np.cos(2*np.pi*t/7),np.sin(2*np.pi*t/365.25),np.cos(2*np.pi*t/365.25),promo])
cut=len(t)-90
model=Ridge(alpha=1).fit(X[:cut],sales[:cut]); pred=model.predict(X[cut:])
# Repeat the final observed week for the entire fixed forecast horizon.
base=np.resize(sales[cut-7:cut],len(pred))
metrics=pd.DataFrame({'model':['weekly seasonal naive','ridge'],'MAE':[mean_absolute_error(sales[cut:],base),mean_absolute_error(sales[cut:],pred)]}); metrics.to_csv(P/'metrics.csv',index=False)
assert len(pred)==90 and np.isfinite(pred).all()
pd.DataFrame({'date':dates[cut:],'actual':sales[cut:],'forecast':pred,'baseline':base}).to_csv(P/'forecast.csv',index=False)
df.assign(month=df.date.dt.to_period('M').astype(str)).groupby('month').agg(revenue=('sales','sum'),average_daily_sales=('sales','mean')).to_csv(P/'monthly_kpis.csv')
plt.plot(dates[cut:],sales[cut:],label='Actual',alpha=.7); plt.plot(dates[cut:],pred,label='Ridge'); plt.plot(dates[cut:],base,label='Baseline',alpha=.5); plt.legend(); plt.ylabel('Daily sales ($)'); plt.title('90-day holdout forecast (simulated)'); plt.xticks(rotation=30); plt.tight_layout(); plt.savefig(P/'forecast.png',dpi=150)
print(metrics.to_string(index=False))

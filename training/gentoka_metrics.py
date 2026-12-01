"""GenToka 原生点评分。窗口内部的点、同炮目标及各炮分别等权。"""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata


class NativeScores:
    def __init__(self):
        self.data=defaultdict(lambda:defaultdict(lambda:[0.,0]))

    def add(self,shot,target,normalized_window_mse):
        if not np.isfinite(normalized_window_mse) or normalized_window_mse < 0:
            raise ValueError("invalid window MSE")
        v=self.data[str(shot)][target]
        v[0]+=normalized_window_mse
        v[1]+=1

    def result(self):
        per_target={s:{k:float(np.sqrt(v[0]/v[1])) for k,v in d.items()} for s,d in self.data.items()}
        per_shot={s:float(np.mean(list(d.values()))) for s,d in per_target.items()}
        if not per_shot:
            raise ValueError("No supervised test shots")
        return dict(nrmse=float(np.mean(list(per_shot.values()))),per_shot=per_shot,per_shot_target=per_target,
                    windows_per_target={s:{k:v[1] for k,v in d.items()} for s,d in self.data.items()})


def risk_scores(soft,pred):
    soft,pred=np.asarray(soft),np.asarray(pred)
    if pred.shape!=soft.shape or not len(soft) or not np.isfinite(soft).all() or not np.isfinite(pred).all():
        raise ValueError("invalid risk scores")
    y=soft>=.5
    n=int(y.sum())
    auc=None if n in (0,len(y)) else float((rankdata(pred)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
    alert=pred>=.4
    tp=int((alert&y).sum())
    return dict(auroc=auc,f1=2*tp/max(1,int(alert.sum())+n),threshold=.4,
                windows=len(y),positive=n,negative=len(y)-n,tp=tp,fp=int((alert&~y).sum()),fn=n-tp)

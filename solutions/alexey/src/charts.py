"""Regenerate presentation figures exclusively from the saved evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.common import R, read

out = R/"figures"
out.mkdir(exist_ok=True)
ink,teal,slate,orange="#142B46","#007C76","#5D738A","#BC5837"
plt.rcParams.update({"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                     "font.size":13,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False})
test=read(R/"test.json")
val=read(R/"validation.json")
days=pd.read_csv(R/"by-day.csv")


def frame(title,sub):
    fig=plt.figure(figsize=(12,6.75))
    fig.text(.07,.88,title,fontsize=23,weight="bold")
    fig.text(.07,.815,sub,fontsize=14,color=slate)
    return fig


def save(fig,key,foot):
    fig.text(.07,.053,foot,color=slate,fontsize=11)
    fig.savefig(out/(key+".png"),dpi=160,facecolor="white")
    plt.close(fig)


def tidy(a):
    a.tick_params(length=0,pad=9)
    a.set_axisbelow(True)
    a.grid(axis="y",color="#E4EBF3")


def main():
    f=frame("Бустинг опередил оба базовых метода по Macro-F1",
            "Независимый тест за 24–27 октября 2026 года  /  1 308 962 окна")
    a=f.add_axes([.09,.21,.85,.51])
    keys=["majority","rule","ml"]
    names=["Всегда NEUTRAL","Правило за 10 минут","Бустинг с RD"]
    for i,(l,k,color) in enumerate(zip(names,keys,[slate,orange,teal])):
        z=[test[k][m] for m in ["macro_f1","accuracy","balanced_accuracy"]]
        bars=a.bar(np.arange(3)+.24*(i-1),z,.21,color=color,label=l)
        a.bar_label(bars,fmt="%.3f",padding=5,fontsize=12)
    a.set_xticks(range(3),["Macro-F1","Accuracy","Balanced accuracy"])
    a.set_ylim(0,.9)
    a.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,1.14),frameon=False)
    tidy(a)
    save(f,"comparison","NEUTRAL встречается в 76,1% окон. Постоянный ответ даёт высокую accuracy, но пропускает оба направления.")
    f=frame("Модель распознаёт около 45% движений",
            "Строки показывают фактическое состояние. В каждой строке доли прогнозов дают 100%.")
    a=f.add_axes([.23,.19,.68,.56])
    cm=np.array(test["ml"]["confusion"])
    pct=cm/cm.sum(1,keepdims=True)
    a.imshow(pct,cmap="Blues",vmin=0,vmax=.95,aspect="auto")
    ticks=["SELL_HOLD","NEUTRAL","BUY_HOLD"]
    a.set_xticks(range(3),ticks)
    a.set_yticks(range(3),ticks)
    a.tick_params(length=0,pad=8)
    for (i,j),v in np.ndenumerate(pct):
        a.text(j,i,f"{v:.1%}\n{cm[i,j]:,}".replace(","," "),ha="center",va="center",
               color="white" if v>.43 else ink,fontsize=16,weight="bold")
    save(f,"confusion","Прогноз указан по горизонтали. Под долей указано число минутных окон за четыре дня теста.")
    f=frame("Преимущество сохранялось все четыре дня",
            "Macro-F1 по датам UTC. В каждый день все методы оценены на одних и тех же окнах.")
    a=f.add_axes([.12,.21,.81,.50])
    for key,name,color in zip(keys,names,[slate,orange,teal]):
        z=days.loc[days.method==key,"macro_f1"].to_numpy()
        a.plot(range(4),z,"o-",color=color,label=name,lw=3,ms=8)
        if key=="ml":
            for i,v in enumerate(z):
                a.text(i,v+.018,f"{v:.3f}",ha="center",color=teal,weight="bold")
    a.set_xticks(range(4),[f"{i} октября" for i in range(24,28)])
    a.set_ylim(.22,.62)
    a.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,1.18),frameon=False)
    tidy(a)
    save(f,"daily","Период ограничен октябрём 2026 года. Переносимость на другие месяцы пока не проверена.")


if __name__=="__main__":
    main()

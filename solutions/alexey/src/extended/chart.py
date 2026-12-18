"""Build the presentation slide from real recorded scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common import R,read

def render():
    metrics=read(R/"extended.json")["results"]
    main=read(R/"test.json")
    titles=["Направление","Разворот","Решение"]
    methods=[["direction-1m","direction-5m","direction-15m","direction-1h"],
             ["turn-1m","turn-5m","turn-15m","turn-1h"],["decision"]]
    colors=["#007C76","#9DAFC0"]
    ink="#142B46"
    fig=plt.figure(figsize=(13,7.3))
    fig.text(.06,.89,"Модель и простое правило на одном периоде",color=ink,weight="bold",fontsize=23)
    fig.text(.06,.825,"Macro-F1  /  24–27 октября 2026 года, UTC  /  Выше — лучше",color="#52677D",fontsize=14)
    for i,(title,keys) in enumerate(zip(titles,methods)):
        a=fig.add_axes([.075+i*.355,.26,[.29,.29,.135][i],.44])
        a.set_axisbelow(True)
        a.set_ylim(0,1.02)
        a.set_title(title,fontsize=15,weight="bold",color=ink,pad=11)
        a.grid(axis="y",color="#E1E9F0")
        for j,k in enumerate(keys):
            scores=metrics[k]["methods"] if k in metrics else {"model":main["ml"],"rule":main["rule"]}
            for b,method in enumerate(["model","rule"]):
                v=scores[method]["macro_f1"]
                x=j+(b-.5)*.39
                a.bar(x,v,.36,color=colors[b],label=["Модель","Правило"][b] if j==0 else None)
                a.text(x,v+.025,f"{v:.3f}".replace(".",","),ha="center",va="bottom",fontsize=10,
                       color=ink,rotation=90 if len(keys)>1 else 0)
        a.spines[:].set_visible(False)
        a.set_xticks(range(len(keys)),["1m","5m","15m","1h"][:len(keys)])
        a.tick_params(length=0,pad=8,colors=ink,labelsize=11)
        if i==0:
            fig.legend(*a.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.165),
                       ncol=2,frameon=False,fontsize=13)
    fig.text(.06,.075,"На 1h для разворота правило оказалось лучше модели. Все тестовые окна 1h относятся к 27 октября.",
             color=ink,fontsize=12)
    fig.text(.06,.032,"Для направления 1m порог фиксированный, на старших интервалах зависит от волатильности.",
             color="#52677D",fontsize=11)
    fig.savefig(R/"figures/unified.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    render()

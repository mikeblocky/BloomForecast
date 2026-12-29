"""Regenerate Figure 5. Only the original test panels enter this comparison."""
import matplotlib.pyplot as plt
from models import OUT
import pandas as pd


def chart():
    years = pd.read_csv(OUT/"consistency.csv")
    fig,axes = plt.subplots(1,2,figsize=(8.6,3.1),width_ratios=[3,1],sharey=True,layout="constrained")
    for ax,region in zip(axes,["Switzerland","Japan"]):
        cases = years[years.region==region]
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e5e9ea")
        ax.axhline(85,linestyle="--",color="#8e4b2c",lw=1.2)
        ax.plot(cases.year,cases.accuracy*100,lw=1.5,marker="o",color="#17645c")
        ax.set(ylim=(63,100),xticks=cases.year,yticks=[65,70,75,80,85,90,95,100])
        ax.tick_params(axis="x",rotation=45,labelsize=9)
        ax.set_title(region,loc="left",fontweight="bold",fontsize=11)
        ax.spines[["top","right"]].set_visible(False)
        ax.margins(x=.08)
    axes[0].set_ylabel("Correct alerts and rejections (%)")
    fig.savefig(OUT/"seasons.png",dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    chart()

"""Data flow of the accepted direct-summary A/T/G field, from PointObservations to unchanged point slots."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(10, 7))
ax.set(xlim=(0, 10), ylim=(0, 8))
ax.axis("off")

def box(x,y,w,title,detail,color):
    ax.add_patch(FancyBboxPatch((x-w/2,y-.42),w,.84,boxstyle="round,pad=0.055",fc=color,ec="#445767"))
    ax.text(x,y+.16,title,ha="center",va="center",fontsize=13,weight="bold")
    ax.text(x,y-.16,detail,ha="center",va="center",fontsize=10)

def arrow(x,y,xx,yy):
    ax.annotate("",(xx,yy),(x,y),arrowprops=dict(arrowstyle="->",color="#445767",lw=1.4))

box(5,7.30,8.9,"Point-aligned observations","Frozen host features and logits, metric XYZ, optional remission","#edf2f5")
for x in (2,8):
    arrow(x,6.85,x,6.30)
box(2,5.85,2.75,"Appearance","Embedding and host uncertainty","#e3effd")
box(5,5.85,2.65,"Normal templates","Three enrolled reference banks","#f8ecd6")
box(8,5.85,2.8,"Geometry","Patch features and raw cell statistics","#e5f1e8")
for x in (2,5,8):
    arrow(x,5.39,x,4.95)
box(5,4.48,8.9,"Shared A/T/G interaction","Two learned marginal summaries and one pooled joint token condition retrieval of four joint keys","#eeeaf5")
arrow(2.4,4.02,2.4,3.54)
arrow(7.4,4.02,7.4,3.54)
box(2.6,3.08,4.25,"Absolute observation support","Marginal distances, scan scale and spatial rank weights","#e3effd")
box(7.4,3.08,4.25,"Normal template compatibility","Absolute level, centered utility and routed evidence","#f8ecd6")
arrow(2.6,2.62,3.5,2.07)
arrow(7.4,2.62,6.5,2.07)
box(5,1.60,8.9,"Relation-conditioned spatial readout","One query weights appearance, geometry, pooled compatibility and regional observations","#eeeaf5")
arrow(5,1.13,5,.74)
ax.text(5,.43,"Point anomaly score in original slot order",ha="center",fontsize=14,weight="bold")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("architecture.pdf"),bbox_inches="tight")

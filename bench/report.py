"""Chart from results/summary.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS

s = json.loads((RESULTS / "summary.json").read_text())
modes = ["keyword", "vector", "hybrid"]
pg = [s[f"pg_{m}"]["ndcg@10"] for m in modes]
tp = [s[f"tp_{m}"]["ndcg@10"] for m in modes]

fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
x = range(len(modes))
b1 = ax.bar([i - 0.2 for i in x], pg, 0.4, label="Postgres + pgvector", color="#336791")
b2 = ax.bar([i + 0.2 for i in x], tp, 0.4, label="turbopuffer", color="#f2a65a")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}",
                ha="center", fontsize=8)
ax.set_xticks(list(x), ["keyword", "vector", "hybrid (RRF, equal weights)"])
ax.set_ylabel("nDCG@10 (higher is better)")
ax.set_title("FiQA, 648 test questions, same vectors in both", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS / "quality.png")
print("saved")

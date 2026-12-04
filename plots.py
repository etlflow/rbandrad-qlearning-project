"""
Makes the report figures from results.csv and weights.csv (written by comparisons.py)
and prints the summary numbers used in the report.
"""

import csv

import matplotlib.pyplot as plt
import numpy as np

# agents in the order they are drawn
agentNames = ["Random", "Q", "Approx"]


def readCsv(fileName):
    """
    Read a CSV file into a list of dictionaries, one per row.
    """
    with open(fileName, newline="") as f:
        return list(csv.DictReader(f))


def plotRewards(results, gameName, axis):
    """
    Draw mean evaluation reward vs width for each agent, with error bars of 1 sd.
    """
    rows = [r for r in results if r["game"] == gameName]
    widths = sorted({int(r["width"]) for r in rows})

    for agentName in agentNames:
        means = []
        sds = []
        for width in widths:
            # this agent's reward for every seed at this width
            rewards = [float(r["meanReward"]) for r in rows
                       if r["agent"] == agentName and int(r["width"]) == width]
            means.append(np.mean(rewards))
            sds.append(np.std(rewards, ddof=1))

        axis.errorbar(widths, means, yerr=sds, marker="o", capsize=3, label=agentName)

    axis.set_title(gameName)
    axis.set_xlabel("width (complexity level)")
    # only label the widths that were actually tested
    axis.set_xticks(widths)
    axis.set_ylabel("mean evaluation reward")
    axis.legend()


def plotWeights(weights, gameName, axis):
    """
    Draw each feature's weight averaged over every width and seed, largest first.
    Also prints them so the report numbers come from this code.
    """
    rows = [r for r in weights if r["game"] == gameName]

    # feature names in the order they first appear
    features = list(dict.fromkeys(r["feature"] for r in rows))

    # average weight for each feature over all widths and seeds
    means = {f: np.mean([float(r["weight"]) for r in rows if r["feature"] == f]) for f in features}

    # largest magnitude first
    ordered = sorted(features, key=lambda f: abs(means[f]), reverse=True)

    print(f"\n{gameName} mean weights (all widths and seeds):")
    for f in ordered:
        print(f"  {f:22s} {means[f]:+.3f}")

    axis.barh(ordered, [means[f] for f in ordered])

    # biggest bar at the top
    axis.invert_yaxis()
    axis.set_title(f"{gameName} feature weights")
    axis.set_xlabel("mean weight")


results = readCsv("results.csv")
weights = readCsv("weights.csv")

# figure 1: reward vs width, one panel per game
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plotRewards(results, "CliffJumper", axes[0])
plotRewards(results, "CoinCatcher", axes[1])
fig.tight_layout()
fig.savefig("rewardsByWidth.png", dpi=150)

# figure 2: learned weights, one panel per game
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
plotWeights(weights, "CliffJumper", axes[0])
plotWeights(weights, "CoinCatcher", axes[1])
fig.tight_layout()
fig.savefig("featureWeights.png", dpi=150)

print("\nSaved rewardsByWidth.png and featureWeights.png")
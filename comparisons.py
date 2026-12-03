"""
Runs every comparison for the project and writes the data to CSV files.
compsToRun picks a subset: 0 = Cliff Jumper sweep, 1 = Coin Catcher sweep.
"""

import csv
import time

import problems as prb
import algorithms as alg

# comparisons to run: 0 = Cliff Jumper sweep, 1 = Coin Catcher sweep
compsToRun = [0, 1]

# the same training budget for both learning agents at every width
trainEpisodes = 1000
evalEpisodes = 100
numSeeds = 10

# with 1000 episodes, epsilon reaches its floor of 0.05 after about 600 episodes
epsilonDecay = 0.995

# complexity levels (widths) for each game
cliffWidths = [5, 7, 9, 11, 13]
coinWidths = [3, 4, 5, 6]


def makeAgent(agentName, problem, seed):
    """
    Build a fresh agent by name, using the shared settings.
    """
    if agentName == "Random":
        return alg.RandomAgent()

    if agentName == "Q":
        return alg.QAgent(seed=seed, epsilonDecay=epsilonDecay)

    return alg.ApproxQAgent(problem=problem, seed=seed, epsilonDecay=epsilonDecay)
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


def runSweep(gameName, makeProblem, widths, resultsWriter, weightsWriter):
    """
    Train and evaluate every agent at every width over numSeeds seeds.
    makeProblem(width, seed) returns a fresh problem instance.
    Writes one results row per (width, agent, seed), plus every Approx weight.
    Returns {width: {agentName: [mean reward for each seed]}} for the summary.
    """
    summary = {}

    for width in widths:
        summary[width] = {"Random": [], "Q": [], "Approx": []}

        for seed in range(numSeeds):
            for agentName in ["Random", "Q", "Approx"]:
                # a fresh game and a fresh agent for every run, so runs are independent
                problem = makeProblem(width, seed)
                agent = makeAgent(agentName, problem, seed)

                # the random agent does not learn, so it skips training
                startTime = time.time()
                if agentName != "Random":
                    alg.train(agent, problem, trainEpisodes)
                trainSeconds = time.time() - startTime

                # greedy play: no exploration and no learning
                meanReward, meanSteps = alg.evaluate(agent, problem, evalEpisodes)
                summary[width][agentName].append(meanReward)

                # one row of raw data for this run
                resultsWriter.writerow([
                    gameName, width, problem.numStates, agentName, seed,
                    round(meanReward, 3), round(meanSteps, 2), round(trainSeconds, 2),
                ])

                # save every learned weight so the report can compare them to predictions.md
                if agentName == "Approx":
                    for featureName, weight in zip(problem.featureNames, agent.weights):
                        weightsWriter.writerow([gameName, width, seed, featureName, round(weight, 4)])

        print(f"{gameName} width {width} done")

    return summary
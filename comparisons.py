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
        return alg.RandomAgent(seed=seed)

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


def printSummary(gameName, summary):
    """
    Print the mean reward of each agent at each width, and the first width
    where approximate Q-learning beats tabular Q-learning (the crossover).
    """
    print(f"\n{gameName}: mean evaluation reward over {numSeeds} seeds")
    print("width   Random        Q   Approx")

    crossover = None
    for width, rewards in summary.items():
        # average each agent's rewards over the seeds
        means = {name: sum(values) / len(values) for name, values in rewards.items()}
        print(f"{width:5d} {means['Random']:8.2f} {means['Q']:8.2f} {means['Approx']:8.2f}")

        # remember the first width where Approx is ahead
        if crossover is None and means["Approx"] > means["Q"]:
            crossover = width

    print(f"Crossover width: {crossover}")


# open both output files; "w" starts them fresh on every run
with open("results.csv", "w", newline="") as resultsFile, open("weights.csv", "w", newline="") as weightsFile:
    resultsWriter = csv.writer(resultsFile)
    weightsWriter = csv.writer(weightsFile)

    # column names
    resultsWriter.writerow(["game", "width", "numStates", "agent", "seed", "meanReward", "meanSteps", "trainSeconds"])
    weightsWriter.writerow(["game", "width", "seed", "feature", "weight"])

    if 0 in compsToRun:
        # Cliff Jumper is capped at 200 steps so training time stays reasonable
        summary = runSweep(
            "CliffJumper",
            lambda width, seed: prb.CliffJumper(seed=seed, width=width, maxSteps=200),
            cliffWidths, resultsWriter, weightsWriter,
        )
        printSummary("CliffJumper", summary)

    if 1 in compsToRun:
        summary = runSweep(
            "CoinCatcher",
            lambda width, seed: prb.CoinCatcher(seed=seed, width=width),
            coinWidths, resultsWriter, weightsWriter,
        )
        printSummary("CoinCatcher", summary)
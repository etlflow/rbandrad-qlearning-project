"""
This file runs a short demonstration of every algorithm on both games.
For each game, the random agent plays first; then the tabular Q-agent and the
approximate Q-agent each train briefly (no window) and play one episode on screen.
Each shown episode is capped at demoSteps steps so the demo stays short.
"""

import time

import cv2

import problems as prb
import algorithms as alg

# settings for the demo
demoSteps = 40
frameMs = 120

# short training so the demo finishes in under a minute
trainEpisodes = 500

# faster decay than the comparisons, so epsilon reaches its floor within 500 episodes
epsilonDecay = 0.99


def makeGame(gameName):
    """
    A fresh game at its smallest width with a fixed seed.
    """
    if gameName == "CliffJumper":
        return prb.CliffJumper(seed=42, maxSteps=200)

    return prb.CoinCatcher(seed=42, maxSteps=200)


def playShown(agent, game):
    """
    Play one episode on screen with no exploration, capped at demoSteps steps.
    Returns the total reward.
    """
    # greedy play for agents that explore
    if hasattr(agent, "exploring"):
        agent.exploring = False

    game.reset()
    game.showState(frameMs)
    totalReward = 0

    for step in range(demoSteps):
        action = agent.getMove(game)
        _, reward, crashed, done = game.step(action)
        totalReward += reward
        game.showState(frameMs)

        # stop when the episode is over
        if done:
            break

    return totalReward


for gameName in ["CliffJumper", "CoinCatcher"]:
    for agentName in ["Random", "Q", "Approx"]:
        # a fresh game for every agent
        game = makeGame(gameName)

        if agentName == "Random":
            agent = alg.RandomAgent(seed=5)
        elif agentName == "Q":
            agent = alg.QAgent(seed=0, epsilonDecay=epsilonDecay)
        else:
            agent = alg.ApproxQAgent(game, seed=0, epsilonDecay=epsilonDecay)

        # learners train first with no window, so the demo stays short
        if agentName != "Random":
            startTime = time.time()
            alg.train(agent, game, trainEpisodes)
            print(f"{agent} trained on {gameName} for {trainEpisodes} episodes in {time.time() - startTime:.1f}s")

        # print "CRASH!" while the episode is shown (Coin Catcher never crashes)
        game.verbose = True

        print(f"{agent} playing {gameName}")
        totalReward = playShown(agent, game)
        print(f"{agent} total reward over at most {demoSteps} steps: {totalReward:.1f}\n")

        # hold the last frame, then close the window
        cv2.waitKey(1000)
        cv2.destroyAllWindows()
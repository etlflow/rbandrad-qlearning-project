"""
This file will contain implementations of each algorithm/agent type.
"""

import random


class RandomAgent:
    def __str__(self):
        return "Random Agent"

    def getMove(self, problem):
        moves = problem.getLegalMoves()
        return moves[random.randrange(len(moves))]


class QAgent:
    """
    Tabular Q-learning agent.
    Keeps one value per (state, action) pair in a dictionary and updates it
    from experience. Only legal moves are ever chosen or used in the max.
    """

    def __init__(
        self,
        alpha=0.1,
        gamma=0.9,
        epsilon=1.0,
        epsilonDecay=0.999,
        epsilonMin=0.05,
        seed=None,
    ):
        # learning rate: how far each update moves the old value toward the target
        self.alpha = alpha

        # discount factor: how much future rewards count compared to the reward now
        self.gamma = gamma

        # exploration rate and its schedule
        self.epsilon = epsilon
        self.epsilonDecay = epsilonDecay
        self.epsilonMin = epsilonMin

        # Q-table: key is (state, action), a missing key means the value is 0
        self.qValues = {}

        # when False the agent always picks its best move (used for evaluation)
        self.exploring = True

        # its own random generator, so runs can be repeated with a seed
        self.rng = random.Random(seed)

    def __str__(self):
        return "Q-Agent"

    def getQValue(self, state, action):
        """
        Return Q(state, action), or 0 if the pair has never been updated.
        """
        # dict.get(key, default) returns default when the key is missing
        return self.qValues.get((state, action), 0)

    def bestMove(self, state, moves):
        """
        Return the move in `moves` with the highest Q-value.
        Ties are broken at random so the agent does not always favor one action.
        """
        # the highest value among the legal moves
        bestValue = max(self.getQValue(state, move) for move in moves)

        # every legal move that reaches that value
        bestMoves = [move for move in moves if self.getQValue(state, move) == bestValue]

        return self.rng.choice(bestMoves)

    def getMove(self, problem):
        """
        Epsilon-greedy choice among the legal moves.
        """
        state = problem._state()
        moves = problem.getLegalMoves()

        # with probability epsilon, explore: pick a random legal move
        if self.exploring and self.rng.random() < self.epsilon:
            return self.rng.choice(moves)

        # otherwise exploit: pick the best legal move
        return self.bestMove(state, moves)

    def update(self, state, action, reward, nextState, nextMoves, crashed):
        """
        One Q-learning update.
        nextMoves : legal moves in nextState (from problem.getLegalMoves() after step)
        crashed   : True if the episode ended in a crash (no future reward)
        """
        if crashed:
            # a crash has no future, so the target is just the reward
            target = reward
        else:
            # best value reachable from the next state, over LEGAL moves only
            bestNext = max(self.getQValue(nextState, move) for move in nextMoves)
            target = reward + self.gamma * bestNext

        # move the old value a step of size alpha toward the target
        oldValue = self.getQValue(state, action)
        self.qValues[(state, action)] = oldValue + self.alpha * (target - oldValue)

    def endEpisode(self):
        """
        Decay epsilon once per episode, but never below epsilonMin.
        """
        self.epsilon = max(self.epsilonMin, self.epsilon * self.epsilonDecay)

def train(agent, problem, episodes):
    """
    Train a learning agent for a fixed number of episodes.
    agent    : an agent with getMove, update and endEpisode (QAgent, ApproxQAgent)
    problem  : a problem instance (CliffJumper or CoinCatcher)
    episodes : number of training episodes
    Returns a list with the total reward of each episode (the learning curve).
    """
    episodeRewards = []

    # explore while training
    agent.exploring = True

    for _ in range(episodes):
        # fresh game; reset() returns the starting state
        state = problem.reset()
        done = False
        totalReward = 0

        while not done:
            # agent picks a legal move (epsilon-greedy)
            action = agent.getMove(problem)

            # take the step
            nextState, reward, crashed, done = problem.step(action)

            # legal moves in the NEXT state, for the max in the update
            nextMoves = problem.getLegalMoves()

            # learn from this one transition
            agent.update(state, action, reward, nextState, nextMoves, crashed)

            totalReward += reward

            # the next state becomes the current state
            state = nextState

        # one epsilon decay per episode
        agent.endEpisode()
        episodeRewards.append(totalReward)

    return episodeRewards


def evaluate(agent, problem, episodes):
    """
    Play full episodes with no exploration and no learning.
    Works for any agent, including RandomAgent.
    Returns (mean reward per episode, mean steps per episode).
    """
    # turn exploration off, but only for agents that explore
    if hasattr(agent, "exploring"):
        agent.exploring = False

    totalReward = 0
    totalSteps = 0

    for _ in range(episodes):
        problem.reset()
        done = False

        while not done:
            action = agent.getMove(problem)
            _, reward, _, done = problem.step(action)
            totalReward += reward
            totalSteps += 1

    # turn exploration back on so later training is not affected
    if hasattr(agent, "exploring"):
        agent.exploring = True

    return totalReward / episodes, totalSteps / episodes
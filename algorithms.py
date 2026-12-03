"""
This file contains the agents (RandomAgent, QAgent, ApproxQAgent) and the
shared train and evaluate functions used by comparisons.py and demo.py.
"""

import random


class RandomAgent:
    """
    Picks uniformly among the legal moves. The baseline every learner must beat.
    """

    def __init__(self, seed=None):
        # its own random generator, so runs can be repeated with a seed
        self.rng = random.Random(seed)

    def __str__(self):
        return "Random Agent"

    def getMove(self, problem):
        # any legal move, all equally likely
        return self.rng.choice(problem.getLegalMoves())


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


class ApproxQAgent(QAgent):
    """
    Approximate Q-learning agent.
    Instead of a table, Q(state, action) is a weighted sum of features:
        Q(s, a) = w1 * f1(s, a) + w2 * f2(s, a) + ...
    It learns one weight per feature, so its memory does not grow with the
    number of states. Choosing moves and decaying epsilon are inherited from QAgent.
    """

    def __init__(
        self,
        problem,
        alpha=0.01,
        gamma=0.9,
        epsilon=1.0,
        epsilonDecay=0.999,
        epsilonMin=0.05,
        seed=None,
    ):
        # set up alpha, gamma, epsilon, exploring and rng the same way QAgent does
        super().__init__(alpha, gamma, epsilon, epsilonDecay, epsilonMin, seed)

        # the problem supplies getFeatures and featureNames
        self.problem = problem

        # one weight per feature, all starting at 0
        self.weights = [0.0] * len(problem.featureNames)

    def __str__(self):
        return "Approximate Q-Agent"

    def getQValue(self, state, action):
        """
        Q(state, action) = sum of weight * feature over all features.
        """
        # feature values for this (state, action) pair
        features = self.problem.getFeatures(state, action)

        # weighted sum
        return sum(w * f for w, f in zip(self.weights, features))

    def update(self, state, action, reward, nextState, nextMoves, crashed):
        """
        One approximate Q-learning update.
        Each weight moves in proportion to how wrong the prediction was
        and how active its feature was in this (state, action) pair.
        """
        if crashed:
            # a crash has no future, so the target is just the reward
            target = reward
        else:
            # best value reachable from the next state, over LEGAL moves only
            bestNext = max(self.getQValue(nextState, move) for move in nextMoves)
            target = reward + self.gamma * bestNext

        # how far off the current prediction is
        difference = target - self.getQValue(state, action)

        # nudge every weight; a feature that was 0 here leaves its weight unchanged
        features = self.problem.getFeatures(state, action)
        for i in range(len(self.weights)):
            self.weights[i] += self.alpha * difference * features[i]

    def topWeights(self, count=5):
        """
        The `count` features with the largest weight magnitude, biggest first.
        Returns a list of (featureName, weight).
        """
        # pair each name with its learned weight
        pairs = list(zip(self.problem.featureNames, self.weights))

        # sort by size of the weight, ignoring its sign
        pairs.sort(key=lambda pair: abs(pair[1]), reverse=True)

        return pairs[:count]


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
"""
This file contains the code for the Cryo Coupe: Cliff Jumper problem.
"""

import numpy as np
import cv2


def makeRow(rng, obstacleProb, maxObstacles=2, width=5):
    """
    Build one new row of obstacles.
    rng             : numpy Generator, e.g. np.random.default_rng(seed)
    obstacleProb    : probability the row contains ANY obstacles
    maxObstacles    : maximum number of obstacles in a row
    width           : number of columns (5)
    Returns an int array of length `width`: 1 = obstacle, 0 = open.
    """
    # start with every cell open (0)
    row = np.zeros(width, dtype=int)

    # coin flip: does this row have any obstacles at all?
    if rng.random() < obstacleProb:

        # how many obstacles in this row? 1 up to maxObstacles
        obstacleCount = rng.integers(1, maxObstacles + 1)

        # pick which columns hold obstacles (no repeats)
        obstacleCols = rng.choice(width, size=obstacleCount, replace=False)

        # mark the chosen columns as obstacles
        row[obstacleCols] = 1

    return row


class CliffJumper:
    """
    Cryo Coupe: Cliff Jumper.
    A car falls down a cliff and uses cold-air thrusters to dodge obstacles.
    Actions: 0 = thrust left, 1 = thrust right, 2 = coast.
    """

    def __init__(
        self,
        obstacleProb=0.5,
        seed=None,
        width=5,
        height=5,
        maxSteps=500,
        verbose=False,
    ):
        # game settings (stored so reset/step can use them later)
        self.obstacleProb = obstacleProb
        self.width = width
        # wider screens get more obstacles per row so the game does not get easier
        # as it grows: about 2 obstacles for every 5 columns, never fewer than 2
        self.maxObstacles = max(2, round(0.4 * self.width))

        self.height = height
        self.maxSteps = maxSteps
        self.verbose = verbose

        # rewards and costs
        # on a successful step
        self.surviveReward = 1

        # on a crash
        self.crashReward = -10

        # movement of left/right only; coasting is free
        self.thrustCost = 0.2

        # random number generator
        self.rng = np.random.default_rng(seed)

        # numActions is the size of the full action set; the actions that are
        # legal in a given state come from getLegalMoves(), and agents must
        # only choose or take the max over those legal actions.
        self.numActions = 3
        self.numStates = self.width * (2**self.width)

        # names of the features returned by getFeatures, in the same order
        self.featureNames = [
            "bias", "targetBlocked", "targetOpen", "isThrust", "isCoast",
            "atWall", "distToCenter", "currentColBlocked", "leftOfTargetBlocked",
            "rightOfTargetBlocked", "rowDensity", "rowEmpty", "towardCenter",
            "openNeighbors",
        ]

        # state variables
        self.grid = None
        self.carCol = None
        self.stepCount = None
        self.reset()

    def reset(self):
        """
        Start a new episode: fresh random rows, car in the center column.
        Only the game is reset. Returns the starting state.
        """
        # build `height` random rows, then stack them into a 2D array
        rows = [
            makeRow(self.rng, self.obstacleProb, self.maxObstacles, self.width)
            for _ in range(self.height)
        ]

        # defines the grid as a 2d numpy array
        self.grid = np.array(rows)

        # car starts in the center column
        self.carCol = self.width // 2

        # no steps taken yet
        self.stepCount = 0

        return self._state()

    def _state(self):
        """
        Encode what the agent sees: its column plus the next row.
        Returns an int.
        """
        # the agent sees only the next row
        nextRow = self.grid[0]

        # read the 0/1 cells as a binary number, leftmost cell = highest bit
        rowBits = 0
        for cell in nextRow:
            # shift the running total left by one bit, then add this cell
            rowBits = rowBits * 2 + cell

        # car column picks the block of 2**width states, rowBits picks inside it
        return int(self.carCol * (2**self.width) + rowBits)

    def step(self, action):
        """
        Advance one step.
        action: 0 = thrust left, 1 = thrust right, 2 = coast.
        Returns (state, reward, crashed, done).
        """
        # column change for each action: left = -1, right = +1, coast = 0
        move = [-1, 1, 0][action]

        # True when the action is left or right
        thrusted = action < 2

        # thrust first
        self.carCol = self.carCol + move
        crashed = False

        # wall check: off the screen on either side is a crash
        if self.carCol < 0 or self.carCol >= self.width:
            crashed = True
        else:
            # the row arriving at the car is the next row
            arrivingRow = self.grid[0]

            # collision check: is there an obstacle where the car is?
            if arrivingRow[self.carCol] == 1:
                crashed = True

            # scroll: drop row 0, append a new random row at the end
            newRow = makeRow(
                self.rng, self.obstacleProb, self.maxObstacles, self.width
            )
            self.grid = np.vstack((self.grid[1:], newRow))

        self.stepCount += 1

        # reward
        if crashed:
            if self.verbose:
                print("CRASH!")
            reward = self.crashReward
        else:
            reward = self.surviveReward
            if thrusted:
                reward = reward - self.thrustCost

        # episode ends on a crash or when the step limit is reached
        done = crashed or self.stepCount >= self.maxSteps

        return self._state(), reward, crashed, done

    def getLegalMoves(self):
        """
        Actions that keep the car on the screen.
        Returns a list drawn from [0, 1, 2].
        """
        # coasting is always allowed
        moves = [2]

        # thrusting left needs a column to the left of the car
        if self.carCol > 0:
            moves.append(0)

        # thrusting right needs a column to the right of the car
        if self.carCol < self.width - 1:
            moves.append(1)

        return moves


    def getFeatures(self, state, action):
        """
        Describe one (state, action) pair as a list of numbers, roughly 0 to 1.
        The state is decoded back into the car's column and the next row,
        so this works for any state, not just the current one.
        """
        # undo _state(): the column picks the block, the remainder is the row bits
        blockSize = 2**self.width
        carCol = state // blockSize
        rowBits = state % blockSize

        # read the bits back into cells, leftmost cell = highest bit
        row = [(rowBits >> (self.width - 1 - i)) & 1 for i in range(self.width)]

        # the column the car moves into (only legal moves reach here)
        newCol = carCol + [-1, 1, 0][action]
        center = (self.width - 1) / 2

        # count the open cells next to and at newCol that are on the board
        openNeighbors = 0
        for col in range(newCol - 1, newCol + 2):
            if 0 <= col < self.width and row[col] == 0:
                openNeighbors += 1

        targetBlocked = float(row[newCol] == 1)

        return [
            # bias
            1.0,
            # targetBlocked
            targetBlocked,
            # targetOpen
            1.0 - targetBlocked,
            # isThrust
            float(action < 2),
            # isCoast
            float(action == 2),
            # atWall
            float(newCol == 0 or newCol == self.width - 1),
            # distToCenter
            abs(newCol - center) / center,
            # currentColBlocked
            float(row[carCol] == 1),
            # leftOfTargetBlocked
            float(newCol == 0 or row[newCol - 1] == 1),
            # rightOfTargetBlocked
            float(newCol == self.width - 1 or row[newCol + 1] == 1),
            # rowDensity
            sum(row) / 2,
            # rowEmpty
            float(sum(row) == 0),
            # towardCenter
            float(abs(newCol - center) < abs(carCol - center)),
            # openNeighbors
            openNeighbors / 3,
        ]


    def showState(self, ms=300):
        """
        Draw the current screen in a window and wait `ms` milliseconds.
        """
        # size of one cell in pixels
        cellSize = 50

        # blank color image: (height + 1) rows tall because the car gets its own row
        screen = np.zeros(
            ((self.height + 1) * cellSize, self.width * cellSize, 3), dtype=np.uint8
        )

        # draw each obstacle cell, starting one row below the car's row
        for row in range(self.height):
            for col in range(self.width):
                if self.grid[row][col] == 1:
                    # cv2 points are (x, y), so x comes from the column and y from the row
                    topLeft = (col * cellSize, (row + 1) * cellSize)
                    bottomRight = ((col + 1) * cellSize - 1, (row + 2) * cellSize - 1)
                    screen = cv2.rectangle(
                        screen, topLeft, bottomRight, (200, 200, 200), -1
                    )

        # draw the car in the top row
        carTopLeft = (self.carCol * cellSize, 0)
        carBottomRight = ((self.carCol + 1) * cellSize - 1, cellSize - 1)
        screen = cv2.rectangle(screen, carTopLeft, carBottomRight, (255, 150, 0), -1)

        cv2.imshow("Cryo Coupe", screen)
        cv2.waitKey(ms)

class CoinCatcher:
    """
    Coin Catcher.
    A paddle moves along the bottom and tries to catch falling coins.
    Actions: 0 = move left, 1 = move right, 2 = stay.
    """

    def __init__(
        self,
        coinProb=0.5,
        seed=None,
        width=3,
        lookahead=2,
        maxSteps=200,
    ):
        # game settings (stored so reset/step can use them later)
        self.coinProb = coinProb
        # at most 2 coins in any row, at every width.
        self.maxCoins = 2
        self.width = width
        self.lookahead = lookahead
        self.maxSteps = maxSteps

        # rewards for catching a coin
        self.catchReward = 1

        # cost for missing a row with coins that the paddle misses
        self.missReward = -0.5

        # random number generator
        self.rng = np.random.default_rng(seed)

        # numActions is the size of the full action set; the actions that are
        # legal in a given state come from getLegalMoves(), and agents must
        # only choose or take the max over those legal actions.
        self.numActions = 3
        self.numStates = self.width * 2 ** (self.width * self.lookahead)

        # names of the features returned by getFeatures, in the same order
        self.featureNames = [
            "bias", "catchNow", "missNow", "row0Empty", "coinAboveTarget",
            "distNearestCoinRow0", "distNearestCoinRow1", "isMove", "isStay",
            "atWall", "distToCenter", "coinsRow0", "coinsRow1", "towardNextCoin",
        ]

        # state variables, filled in by reset()
        self.grid = None
        self.paddleCol = None
        self.stepCount = None

        self.reset()

    def reset(self):
        """
        Start a new episode: fresh random rows, paddle in the center column.
        Returns the starting state.
        """
        # build `lookahead` random rows of coins, then stack them into a 2D array
        rows = [
            makeRow(self.rng, self.coinProb, self.maxCoins, self.width)
            for _ in range(self.lookahead)
        ]

        self.grid = np.array(rows)

        # paddle starts in the center column
        self.paddleCol = self.width // 2

        # no steps taken yet
        self.stepCount = 0

        return self._state()

    def _state(self):
        """
        Encode what the agent sees: its column plus every visible row.
        Returns an int.
        """
        # read every cell, first row first, as one long binary number
        gridBits = 0

        for cell in self.grid.flatten():
            # shift the running total left by one bit, then add this cell
            gridBits = gridBits * 2 + cell

        # paddle column picks the block of 2**(width * lookahead) states
        return int(self.paddleCol * 2**(self.width * self.lookahead) + gridBits)

    def step(self, action):
        """
        Advance one step.
        action: 0 = move left, 1 = move right, 2 = stay.
        Returns (state, reward, crashed, done).
        """
        # column change for each action: left = -1, right = +1, stay = 0
        move = [-1, 1, 0][action]

        # move the paddle, staying on the board
        self.paddleCol = max(0, min(self.width - 1, self.paddleCol + move))

        # the row arriving at the paddle is the next row
        arrivingRow = self.grid[0]

        # reward: empty rows give 0, coin rows give catch or miss
        if arrivingRow.sum() == 0:
            reward = 0
        elif arrivingRow[self.paddleCol] == 1:
            reward = self.catchReward
        else:
            reward = self.missReward

        # scroll: drop row 0, append a new random row at the end
        newRow = makeRow(self.rng, self.coinProb, self.maxCoins, self.width)
        self.grid = np.vstack((self.grid[1:], newRow))

        self.stepCount += 1

        # nothing ends the episode early, only the step limit
        crashed = False
        done = self.stepCount >= self.maxSteps

        return self._state(), reward, crashed, done

    def getLegalMoves(self):
        """
        Actions that keep the paddle on the board.
        Returns a list drawn from [0, 1, 2].
        """
        # staying is always allowed
        moves = [2]

        # moving left needs a column to the left of the paddle
        if self.paddleCol > 0:
            moves.append(0)

        # moving right needs a column to the right of the paddle
        if self.paddleCol < self.width - 1:
            moves.append(1)

        return moves

    def getFeatures(self, state, action):
        """
        Describe one (state, action) pair as a list of numbers, roughly 0 to 1.
        The state is decoded back into the paddle's column and the visible rows.
        Assumes lookahead = 2 (row 0 arrives next, row 1 after that).
        """
        # undo _state(): the column picks the block, the remainder is the grid bits
        blockSize = 2**(self.width * self.lookahead)
        paddleCol = state // blockSize
        gridBits = state % blockSize

        # read all the bits back into cells, first cell = highest bit
        numCells = self.width * self.lookahead
        cells = [(gridBits >> (numCells - 1 - i)) & 1 for i in range(numCells)]

        # split the flat list back into rows of `width` cells
        row0 = cells[0:self.width]
        row1 = cells[self.width:2 * self.width]

        # the column the paddle moves into (only legal moves reach here)
        newCol = paddleCol + [-1, 1, 0][action]
        center = (self.width - 1) / 2

        def nearestCoin(row, col):
            """
            Distance from `col` to the nearest coin in `row`, scaled to 0..1.
            Returns 1.0 when the row has no coins.
            """
            # columns in this row that hold a coin
            coinCols = [c for c in range(self.width) if row[c] == 1]

            # no coins: treat it as the farthest possible distance
            if not coinCols:
                return 1.0

            # closest coin, divided by the widest possible gap
            return min(abs(col - c) for c in coinCols) / (self.width - 1)

        return [
            # bias
            1.0,
            # catchNow
            float(row0[newCol] == 1),
            # missNow
            float(sum(row0) > 0 and row0[newCol] == 0),
            # row0Empty
            float(sum(row0) == 0),
            # coinAboveTarget
            float(row1[newCol] == 1),
            # distNearestCoinRow0
            nearestCoin(row0, newCol),
            # distNearestCoinRow1
            nearestCoin(row1, newCol),
            # isMove
            float(action < 2),
            # isStay
            float(action == 2),
            # atWall
            float(newCol == 0 or newCol == self.width - 1),
            # distToCenter
            abs(newCol - center) / center,
            # coinsRow0
            sum(row0) / 2,
            # coinsRow1
            sum(row1) / 2,
            # towardNextCoin
            float(nearestCoin(row1, newCol) < nearestCoin(row1, paddleCol)),
        ]

    def showState(self, ms=300):
        """
        Draw the current screen in a window and wait `ms` milliseconds.
        """
        # size of one cell in pixels
        cellSize = 50

        # blank color image: lookahead rows plus one row for the paddle
        screen = np.zeros(
            ((self.lookahead + 1) * cellSize, self.width * cellSize, 3), dtype=np.uint8
        )

        # draw each coin; grid[0] is the row closest to the paddle, so it goes lowest
        for row in range(self.lookahead):
            for col in range(self.width):
                if self.grid[row][col] == 1:
                    # screen row for this grid row, counting down from the top
                    screenRow = (self.lookahead - 1) - row
                    topLeft = (col * cellSize, screenRow * cellSize)
                    bottomRight = ((col + 1) * cellSize - 1, (screenRow + 1) * cellSize - 1)
                    screen = cv2.rectangle(screen, topLeft, bottomRight, (0, 215, 255), -1)

        # draw the paddle in the bottom row
        paddleTopLeft = (self.paddleCol * cellSize, (self.lookahead) * cellSize)
        paddleBottomRight = ((self.paddleCol + 1) * cellSize - 1, (self.lookahead + 1) * cellSize - 1)
        screen = cv2.rectangle(screen, paddleTopLeft, paddleBottomRight, (255, 150, 0), -1)

        cv2.imshow("Coin Catcher", screen)
        cv2.waitKey(ms)
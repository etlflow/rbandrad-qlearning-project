# Cryo Coupe: Cliff Jumper and Coin Catcher
This project compares tabular Q-learning against approximate (feature-based) Q-learning on two simple, scalable games. The first game, Cliff Jumper, has a Cryo Coupe jumping off a cliff and dodging obstacles with the help of cold-gas thrusters. The second game, Coin Catcher, has a paddle sliding along the bottom of the screen to catch falling coins. Each game is played at several widths, and the width is the complexity level: a wider screen means many more states.

Cliff Jumper is displayed on a 5x5 screen at its smallest width. The car has 3 actions (thrust left, thrust right, coast) and 160 states (the car's column plus the next row). Wider screens get more obstacles per row (about 2 for every 5 columns), so the game does not get easier as it grows.

Coin Catcher is displayed on a 3 column screen at its smallest width. The paddle has 3 actions (move left, move right, stay) and 192 states (the paddle's column plus the next 2 rows). A row holds at most 2 coins at every width.

## Repository Structure
The repository includes the following files:

### 1. `problems.py`  
Starts with a `makeRow()` function that creates new rows with randomly assigned obstacles (or coins). It contains two classes, `CliffJumper` and `CoinCatcher`, which share the same methods:
- `reset()` starts a new episode with the car (or paddle) in the center column. It resets the game and returns the starting state.
- `_state()` encodes what the agent sees: its own column plus the visible rows.
- `step()` lets the agent take one step. It returns the state, reward, crashed and done.
- `getLegalMoves()` returns the moves that keep the agent on the screen. `numActions` is the size of the full action set, but agents only ever choose, or take the max over, the legal moves.
- `getFeatures(state, action)` describes one (state, action) pair as a list of numbers between 0 and 1, for the approximate agent. Cliff Jumper has 10 features and Coin Catcher has 11; their names are in `featureNames`.
- `showState()` draws the state in a window and waits a few milliseconds.

The games differ in how an episode ends. In Cliff Jumper an episode ends on a crash or at the step limit. In Coin Catcher nothing ends the episode early, only the step limit, and a missed coin just costs reward.

### 2. `algorithms.py`
Contains three agents and two shared functions:
- `RandomAgent` picks one of the legal moves at random. It is the baseline the learners must beat.
- `QAgent` is tabular Q-learning: it stores one value for each state-action pair it has seen and updates it from experience.
- `ApproxQAgent` is approximate Q-learning: instead of a table, it learns one weight per feature, so its memory does not grow with the number of states.
- `train()` runs a learning agent for a fixed number of episodes, and `evaluate()` plays episodes with no exploration and returns the mean reward and mean steps.

### 3. `comparisons.py`  
Runs every comparison and writes the data to CSV files. Both games are swept over their widths (Cliff Jumper 5, 7, 9, 11, 13 and Coin Catcher 3, 4, 5, 6). At every width, each agent is trained for the same 1,000 episodes and then evaluated over 100 episodes, repeated over 10 seeds. Cliff Jumper is capped at 200 steps per episode during the comparisons. The list `compsToRun` selects which comparisons to run.
- `results.csv` holds one row per width, agent and seed.
- `weights.csv` holds every learned weight of `ApproxQAgent`.

### 4. `plots.py`
Reads `results.csv` and `weights.csv`, saves the report figures `rewardsByWidth.png` and `featureWeights.png`, and prints the mean weight of each feature.

### 5. `predictions.md`
My predictions of which features would get the largest weights, written and committed before any learned weights were inspected, plus a note on the linked features that were removed afterward.

### 6. `demo.py`  
The demonstration script shows every algorithm on both games. For each game the random agent plays first, then the tabular and the approximate Q-agent each train briefly (no window) and play one episode on screen. Each shown episode is capped at 40 steps, and the whole demo takes under a minute.

## Results
In Cliff Jumper, tabular Q-learning falls from a mean reward of 172 at width 5 to 2 at width 13, while approximate Q-learning stays well ahead at every width, so it leads from the smallest width tested. In Coin Catcher the two agents are tied at widths 3 and 4, and approximate Q-learning pulls ahead from width 5. The largest learned weights matched four of my eight predictions (see `predictions.md`). The full analysis is in the final report.

## Setup Instructions

### Step 1: Prepare Python Environment
These instructions will setup the evaluation environment we will use to evaluate your project. Use this environment (without addition or modification) to make sure your code will run the same on our machines.
- Download and install [Anaconda](https://www.anaconda.com/download)
- Open Terminal (or Anaconda prompt in Windows)
- `conda create --name evalenv python=3.9`
- `conda activate evalenv`
- `pip install --upgrade pip`
- `pip install -r requirements.txt`

### Step 2: Activate Python Environment
- Open Terminal (or Anaconda prompt in Windows)
- `conda activate evalenv`
  
### Step 3: Run demo.py
- Open project directory: `cd <your_directory>`
- `python demo.py`

### Step 4: Reproduce the results
- `python comparisons.py` (about 10 minutes; writes `results.csv` and `weights.csv`)
- `python plots.py` (writes the two figures)

## Repository
https://github.com/etlflow/rbandrad-qlearning-project

# Feature Weight Predictions
Written before any learned weights were inspected. Ranked by expected weight magnitude (1 = largest).

## Cliff Jumper
| Rank | Feature | Sign | Reason |
|---|---|---|---|
| 1 | targetBlocked | Negative | moving into an obstacle is a crash, which costs -10 |
| 2 | atWall | Negative | a car at the wall can be trapped a step later |
| 3 | distToCenter | Negative | fewer reachable cells near the walls |
| 4 | openNeighbors | Positive | more open cells nearby means more escape routes next step |

## Coin Catcher
| Rank | Feature | Sign | Reason |
|---|---|---|---|
| 1 | catchNow | Positive | each successful catch earns +1 right away |
| 2 | coinAboveTarget | Positive | a coin is lined up for the step after next |
| 3 | distNearestCoinRow0 | Negative | the farther the paddle is from the coin, the less likely a catch |
| 4 | atWall | Near zero | helps catch coins at the edge, but costs distance to coins elsewhere, so the effects cancel |

## Note on revised features
After an audit, linked features were removed because each was an exact combination of
other features, which made individual weights impossible to interpret:
targetOpen, isCoast, leftOfTargetBlocked, rightOfTargetBlocked (Cliff Jumper) and
missNow, isStay, distToCenter (Coin Catcher; distToCenter equals atWall at widths 3 and 4).
The predictions above are unchanged and were not revised after any weights were inspected.

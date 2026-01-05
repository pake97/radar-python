from __future__ import annotations

import numpy as np

# If you split modules like the Java package:
# from abilium.radar.node import Node
# from abilium.radar.radar_impl import RadarImpl

# For simplicity here, assume RadarImpl is available in scope.
# Replace the import line below with your actual module path.
from radar.radar_impl import RadarImpl


def main() -> None:
    # Adjacency matrix for a graph having 4 nodes and 4 edges
    A = np.array(
        [
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
        order="C",
    )

    # Attribute matrix holding values per node
    X = np.array(
        [
            [4.0, 1.0],
            [5.0, 1.0],
            [15.0, 1.0],
            [5.0, 1.0],
        ],
        dtype=np.float64,
        order="C",
    )

    # hyperparameters
    alpha = 0.01
    beta = 0.01
    gamma = 0.1

    # define number of maximum iterations
    niters = 10

    # return top m instances
    m = 4

    # get the anomaly score list for the graph
    scores = RadarImpl.score_from_radar(X, A, alpha, beta, gamma, niters, m)

    # print the score list
    print(scores)


if __name__ == "__main__":
    main()

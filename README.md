# radar-java
Java Implementation of [Radar: Residual Analysis for Anomaly Detection in Attributed Networks acc. to J.Li (2017)](http://www.public.asu.edu/~jundongl/paper/IJCAI17_Radar.pdf). 
Traslated in python from the java version : [radar-java](https://github.com/szumbrunn/radar-java.git). 

# RADAR: Residual Analysis for Anomaly Detection in Attributed Networks

This repository provides an implementation of **RADAR**, a framework for anomaly detection in **attributed networks**, based on the paper:

> **J. Li et al. (2017)**
> *RADAR: Residual Analysis for Anomaly Detection in Attributed Networks*

---
## Method Summary

Given:

* an **attribute matrix** `X ∈ ℝⁿˣᵐ`
* an **adjacency matrix** `A ∈ ℝⁿˣⁿ`

RADAR iteratively learns:

* a **residual matrix** `R`, capturing unexplained attribute behavior
* a **weight matrix** `W`, modeling relationships between nodes and attributes

The optimization balances:

* reconstruction error of attributes
* sparsity of residuals
* smoothness over the network graph (via the graph Laplacian)

Anomaly scores are computed as the **row-wise squared norm of the residual matrix**, with higher scores indicating more anomalous nodes.

---

## Example Usage

```python
import numpy as np
from scipy.sparse import csr_matrix
from radar_impl import RadarImpl

# Attribute matrix (n x m)
X = np.array([
    [4.0, 1.0],
    [5.0, 1.0],
    [15.0, 1.0],
    [5.0, 1.0],
])

# Adjacency matrix (n x n)
A = csr_matrix([
    [0, 1, 0, 1],
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 0, 1, 0],
])

scores = RadarImpl.score_from_radar(
    X=X,
    A=A,
    alpha=0.01,
    beta=0.01,
    gamma=0.1,
    niters=20,
    top_m=2,
)

print(scores)
```

---

## Scalability Notes

⚠️ **Important**
The original RADAR formulation involves operations that scale as **O(n²)** in memory and time (e.g., dense matrix products).
This implementation is faithful to the paper and is suitable for **small to medium-sized networks**.

For **very large graphs**, consider:

* sparse graph representations
* low-rank approximations
* iterative solvers
* or algorithmic reformulations that avoid dense `n × n` matrices

---

## Reference

If you use this code in academic work, please cite:

```
J. Li, H. Dani, X. Hu, and H. Liu.
RADAR: Residual Analysis for Anomaly Detection in Attributed Networks.
IJCAI 2017.
```

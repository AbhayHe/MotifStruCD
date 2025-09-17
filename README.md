# MotifStruCD

A two-stage community detection framework integrating motif analysis and structural optimization.



## What is MotifStruCD?

Community detection in networks helps reveal member characteristics and connections. Existing motif-based methods often suffer from **feature drift** when combining high/low-order features.

MotifStruCD solves this with a two-stage framework:

* Stage 1: Extract node neighborhood features via motifs, build a transfer-weighted graph, and generate initial embeddings.
* Stage 2: Enhance features with graph attention networks and optimize structure via contrastive learning.



## Key Advantages

* Avoids feature drift when fusing high/low-order network information
* Preserves node walk structural characteristics for better node/community distinction
* Strong robustness against noise or structural perturbations
* Validated on 18 datasets with up to 10.87% Q-value (modularity) improvement



## Quick Start# Clone repo

git clone https://github.com/AbhayHe/Wasserstein2vec.git
cd Wasserstein2vec

# Install dependencies

pip install -r requirements.txt

# Run

python main.py --dataset \[your\_data] --output \[results\_dir]



## Contact

email: 1452245133@qq.com


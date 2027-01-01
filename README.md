# Iliass Khoutaibi

**Research Scientist Intern at Meta FAIR**, Paris &nbsp;·&nbsp; [Website](https://khoutaibi.github.io) &nbsp;·&nbsp; [LinkedIn](https://linkedin.com/in/iliass-khoutaibi-408439290) &nbsp;·&nbsp; [Email](mailto:khoutaibi.iliass@gmail.com)

I work on machine learning, with a focus on representation learning, generative models, and robotics. Previously, I was a visiting research intern at **Harvard University**, where I worked on flow matching, self-supervised learning, and large language models for medical data.

I hold an engineering degree from **Télécom Paris** and the **MVA** master's in machine learning and computer vision from **ENS Paris-Saclay**.

## Selected projects

### Robotics and control

<a href="https://github.com/KHOUTAIBI/DiffusionPolicy"><img align="left" width="340" src="assets/policy.webp" alt="Two robot policy rollouts side by side: a simulated Franka arm opens a microwave and moves a kettle, and an agent pushes a T-shaped block onto its target" /></a>

**[Diffusion Policy for robot manipulation](https://github.com/KHOUTAIBI/DiffusionPolicy)**<br /><sub>with [Yacine Khalil](https://github.com/YacineKhalil)</sub>

Imitation learning for simulated manipulation. Reimplements Diffusion Policy ([Chi et al., 2023](https://arxiv.org/abs/2303.04137)) on Franka Kitchen and PushT, with actions conditioned on low-dimensional state, and compares DDPM with [flow matching](https://arxiv.org/abs/2210.02747). Flow-matching rollouts are about 15% faster, with a slight drop in trajectory quality.

<br clear="left" /><br />

<img align="left" width="340" src="assets/ur5-minimum-time.webp" alt="A UR5 arm moves between two poses while a chart shows joint torques reaching their limits" />

**Minimum-time control of a robot arm**<br /><sub>MVA practical, robotics</sub>

Optimal control of a UR5 under limits on joint position, velocity, acceleration and torque, by direct transcription with CasADi and IPOPT. Figure: the 1.21 s motion, with torques limited to 20&nbsp;N·m.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/AI-games"><img align="left" width="340" src="assets/rl-agents.webp" alt="Rollouts of DQN agents in three environments: Pong, CarRacing and Breakout" /></a>

**[Deep reinforcement learning for games](https://github.com/KHOUTAIBI/AI-games)**<br /><sub>team project with Clement Gili, Axel Daboust and Henri Besancenot, Télécom Paris, followed by individual coursework</sub>

Deep Q-networks ([Mnih et al., 2013](https://arxiv.org/abs/1312.5602)) on video games, then Double DQN, SAC and PPO on MinAtar. On Asterix, [PPO](https://arxiv.org/abs/1707.06347) averages 23.3 per episode, against 0.4 for a random policy.

<br clear="left" /><br />

### Representation learning

<a href="https://github.com/KHOUTAIBI/MedicalImageAnalysis"><img align="left" width="340" src="assets/manifold-vae.webp" alt="A noisy shape is encoded as a sphere, then decoded into a smooth surface" /></a>

**[Variational autoencoders on spheres and tori](https://github.com/KHOUTAIBI/MedicalImageAnalysis)**<br /><sub>with [Yacine Khalil](https://github.com/YacineKhalil) and [Rayane Baraka](https://github.com/Hatsingue)</sub>

Autoencoders with circular, spherical or toroidal latent spaces, used to estimate the curvature of data manifolds, following [Acosta et al. (2022)](https://arxiv.org/abs/2212.10414). Figure: input, latent space and reconstruction of a trained spherical model.

<br clear="left" /><br />

### Generative models

<a href="https://github.com/KHOUTAIBI/GenerativeImageModeling"><img align="left" width="340" src="assets/guided-diffusion.webp" alt="Two portraits with noise and a missing square are restored step by step by a diffusion model, next to the ground truth" /></a>

**[Guided diffusion for inverse problems](https://github.com/KHOUTAIBI/GenerativeImageModeling)**<br /><sub>with [Iliass Lasri](https://github.com/iliasslasri)</sub>

Image restoration with a pretrained diffusion model and no task-specific training. Implements DPS ([Chung et al., 2022](https://arxiv.org/abs/2209.14687)) and PiGDM ([Song et al., 2023](https://openreview.net/forum?id=9_gsMA8MRKQ)). Figure: noise and a missing square are removed with PiGDM. Mean PSNR is 31.8&nbsp;dB over 16 FFHQ images.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MolecularGraphCaptioning"><img align="left" width="340" src="assets/molecule.webp" alt="Rotating ball-and-stick model of caffeine, with carbon, nitrogen, oxygen and hydrogen atoms colour coded" /></a>

**[Molecular graph captioning](https://github.com/KHOUTAIBI/MolecularGraphCaptioning)**<br /><sub>Kaggle challenge</sub>

Generates text descriptions of molecular graphs. A graph network ([GINE](https://arxiv.org/abs/1905.12265)) retrieves the nearest of 31,008 training molecules, and a fine-tuned [T5](https://arxiv.org/abs/1910.10683) model writes a new caption from theirs. BLEU is 0.37 on 1,000 validation molecules. Figure: caffeine, for illustration.

<br clear="left" /><br />

### Language models

<a href="https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency"><img align="left" width="340" src="assets/kv-cache.svg" alt="Line chart of time per generated token against context length for GPT-2: at 1,536 tokens it takes 143.6 ms without a cache and 12.1 ms with a KV cache, with no clear gain up to 256 tokens" /></a>

**[KV cache and LoRA](https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency)**<br /><sub>course assignment, built on minGPT by [Andrej Karpathy](https://github.com/karpathy)</sub>

A key-value cache and [LoRA](https://arxiv.org/abs/2106.09685) adapters for small GPT models. At 1,536 tokens of context, one decoding step takes 12&nbsp;ms with the cache and 144&nbsp;ms without. On a sorting task, LoRA raises accuracy on longer, unseen sequences from 0% to 94.7%.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/gpu_llm_flash-attention"><img align="left" width="340" src="assets/flash-attention.svg" alt="Isometric view of a tiled attention matrix, computed one tile at a time with an outer loop over queries and an inner loop over keys" /></a>

**[FlashAttention-2 in Triton](https://github.com/KHOUTAIBI/gpu_llm_flash-attention)**<br /><sub>course assignment, fork of the repository by [Marc Lelarge](https://github.com/mlelarge)</sub>

Exact attention with memory linear in sequence length, as Triton GPU kernels for the forward and backward passes ([Dao, 2023](https://arxiv.org/abs/2307.08691)). At 16,384 tokens, the forward pass takes 78&nbsp;ms against 133&nbsp;ms for the attention built into PyTorch.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/controlled-LLM-generation"><img align="left" width="340" src="assets/decoding.svg" alt="Constrained decoding of a JSON object: at each of five steps a finite state machine masks the tokens that would break the pattern" /></a>

**[Constrained decoding](https://github.com/KHOUTAIBI/controlled-LLM-generation)**<br /><sub>course assignment</sub>

Control of language model output: decoding constrained by a regular expression through a token-level automaton ([Willard and Louf, 2023](https://arxiv.org/abs/2307.09702)), selection among sampled programs, and repair of Rust code from verifier errors.

<br clear="left" /><br />

### Geometry and shape

<img align="left" width="340" src="assets/rna-segmentation.webp" alt="Two rotating RNA surfaces with the same colours: ground truth labels and labels predicted by PointNet" />

**Segmentation of RNA surfaces**<br /><sub>MVA practical, geometric deep learning</sub>

PointNet assigns a nucleotide index, out of 260, to every vertex of a molecular surface. Test accuracy is 67% over 13 unseen surfaces. Figure: the best of them, with 84% of vertices correct.

<br clear="left" /><br />

<img align="left" width="340" src="assets/shape-geodesic.webp" alt="A fish outline deforms into a taller fish while the grid around it bends" />

**Shape matching by geodesic shooting**<br /><sub>MVA practical, shape analysis</sub>

Diffeomorphic matching of two shapes from 24 landmarks. The initial momentum of a Hamiltonian system is optimized so that its flow carries one shape onto the other. Height and colour: local change of area.

<br clear="left" /><br />

### Remote sensing and inverse problems

<img align="left" width="340" src="assets/insar-canyon.webp" alt="Interference fringes over the Grand Canyon rise into a terrain model with the Colorado River" />

**Radar interferometry over the Grand Canyon**<br /><sub>MVA practical, satellite imaging</sub>

Registration, orbital fringe removal and multi-looking of two TerraSAR-X images. Figure: the phase difference, unwrapped into terrain height. One fringe is 136&nbsp;m. [Interactive 3D model](assets/insar-canyon.stl)

<br clear="left" /><br />

<img align="left" width="340" src="assets/stereo-city.webp" alt="A satellite image rises into a 3D model of a district with apartment blocks" />

**Stereo reconstruction from satellite images**<br /><sub>MVA practical, satellite imaging</sub>

Semi-global matching with a census cost, sub-pixel refinement and a left-right check, applied to a WorldView-3 pair over Buenos Aires. Heights follow from the camera models. [Interactive 3D model](assets/stereo-city.stl)

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/Hyperspectral-Unmixing-PnP"><img align="left" width="340" src="assets/unmixing.webp" alt="An aerial scene separates into layers for trees, water, roads and soil" /></a>

**[Hyperspectral unmixing with a learned prior](https://github.com/KHOUTAIBI/Hyperspectral-Unmixing-PnP)**<br /><sub>with [Enzo Azzoug](https://github.com/eazzoug)</sub>

Estimates the materials in each pixel of the Jasper Ridge scene from known spectra. Proximal gradient descent uses a gradient-step denoiser ([Hurault et al., 2021](https://arxiv.org/abs/2110.03220)), fine-tuned on synthetic maps, as the prior. Figure: estimated abundance maps.

<br clear="left" /><br />

### Graphs and time series

<a href="https://github.com/KHOUTAIBI/timeseries-graph-learning"><img align="left" width="340" src="assets/weather-graph.webp" alt="A 3D map of Brittany with arcs between weather stations linked by the model" /></a>

**[Graph learning from time series](https://github.com/KHOUTAIBI/timeseries-graph-learning)**<br /><sub>with [Rayane Baraka](https://github.com/Hatsingue)</sub>

Infers a graph from signals by constraining its spectrum ([Kumar et al., 2019](https://arxiv.org/abs/1904.09792)). The links learned from one month of temperatures at 51 stations follow geography: distance alone predicts them with an AUC of 0.95.

<br clear="left" /><br />

### Other code

- [Interpretability of latent diffusion for time series](https://github.com/KHOUTAIBI/Iliass_Khoutaibi_Theo_Basseras_Team_1_TimeLDM), with Théo Basséras: TimeLDM ([Qian et al., 2024](https://arxiv.org/abs/2407.04211)) on synthetic signals, with saliency, counterfactual and Sobol analysis of the latents
- [Representation learning labs](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision): vision transformers, masked token modelling, domain adaptation, adversarial examples, explanations of medical image classifiers
- [Signal processing and deep learning labs](https://github.com/KHOUTAIBI/AI-DeepLearning): spectral estimation, Kalman filtering, source separation, generative adversarial networks
- [Numerical methods](https://github.com/KHOUTAIBI/NumericalAnalysis): Euler and Runge-Kutta solvers in C++ and Python, applied to a carbon-cycle model
- [Motor control in ROS 2](https://github.com/KHOUTAIBI/ROS2_master_slave): one motor tracks the position of another over a serial link
- [Competitive programming in C++](https://github.com/KHOUTAIBI/programming-contest-cpp): graph search, flows, dynamic programming
- [MVA-2026](https://github.com/KHOUTAIBI/MVA-2026): index of coursework and project repositories

Figures are generated from project outputs by [these scripts](assets/src); data sources are credited [here](assets/src/data/README.md).

## Tools

Python, C++, PyTorch, TensorFlow, ROS 2, MuJoCo, Gymnasium, OpenCV, Linux

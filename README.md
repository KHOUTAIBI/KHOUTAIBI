# Iliass Khoutaibi

**Research Scientist Intern at Meta FAIR**, Paris

[<img src="assets/icons/globe.svg" alt="" width="18" height="21" align="absmiddle" />&nbsp;&#8239;Website](https://khoutaibi.github.io) &emsp; [<img src="assets/icons/scholar.png" alt="" width="18" height="21" align="absmiddle" />&nbsp;&#8239;Google&nbsp;Scholar](https://scholar.google.com/citations?user=xEnIxVEAAAAJ&hl=en) &emsp; [<img src="assets/icons/linkedin.svg" alt="" width="18" height="21" align="absmiddle" />&nbsp;&#8239;LinkedIn](https://linkedin.com/in/iliass-khoutaibi-408439290) &emsp; [<img src="assets/icons/gmail.png" alt="" width="18" height="21" align="absmiddle" />&nbsp;&#8239;Email](mailto:khoutaibi.iliass@gmail.com)

I work on machine learning, with a focus on representation learning, generative models, and robotics. Previously, I was a visiting research intern at **Harvard University**.

I hold an engineering degree from **Télécom Paris** and the **MVA** master's in machine learning and computer vision from **ENS Paris-Saclay**.

## Selected projects

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/TextAdventureAgent"><img align="left" width="340" src="assets/zork-house.svg" alt="A Zork I agent selects commands to retrieve a leaflet from the mailbox, then places a jewelled egg in the living room trophy case. The score rises from 15 to 20." /></a>

**[Language model agent for Zork I](https://github.com/KHOUTAIBI/MVA-2026/tree/main/TextAdventureAgent)**

The [agent](assets/zork.svg) chooses among valid actions and tracks their outcomes by location to avoid repeating failed moves. An MCP server connects it to Jericho. In [two scripted scenes](assets/zork-house.svg), it retrieves a leaflet from the mailbox and earns five points by placing a jewelled egg in the living room’s trophy case.

<br clear="left" /><br />

### Robotics and control

<a href="https://github.com/KHOUTAIBI/DiffusionPolicy"><img align="left" width="340" src="assets/policy.webp" alt="Two robot policy rollouts side by side: a simulated Franka arm opens a microwave and moves a kettle, and an agent pushes a T-shaped block onto its target" /></a>

**[Diffusion Policy for robot manipulation](https://github.com/KHOUTAIBI/DiffusionPolicy)**<br /><sub>with [Yacine Khalil](https://github.com/YacineKhalil)</sub>

Imitation learning for simulated manipulation. Reimplements Diffusion Policy ([Chi et al., 2023](https://arxiv.org/abs/2303.04137)) on Franka Kitchen and PushT, with actions conditioned on low-dimensional state, and compares DDPM with [flow matching](https://arxiv.org/abs/2210.02747). Flow-matching rollouts are about 15% faster, with a slight drop in trajectory quality.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/Robotics"><img align="left" width="340" src="assets/pinocchio.webp" alt="UR5 minimum-time control, TIAGo tool velocity in two reference frames, PPO with direct and filtered feedback, TIAGo reaching, LQR cart-pole control and cube contact dynamics." /></a>

**[Robotics with Pinocchio and MuJoCo](https://github.com/KHOUTAIBI/MVA-2026/tree/main/Robotics)**

On TIAGo, [frame Jacobians](https://github.com/KHOUTAIBI/MVA-2026/blob/main/Robotics/02_tiago_inverse_kinematics.ipynb) express the same tool velocity in moving and fixed axes. A [PPO policy](https://github.com/KHOUTAIBI/MVA-2026/blob/main/Robotics/07_ppo_pendulum.ipynb) balances an inverted pendulum for 1,000 steps with direct feedback and 12 with filtering in a matched trial. The animation also shows [UR5 minimum-time control](assets/ur5-minimum-time.webp), inverse kinematics, LQR and frictional contact.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/AI-games"><img align="left" width="340" src="assets/rl-agents.webp" alt="Rollouts of DQN agents in three environments: Pong, CarRacing and Breakout" /></a>

**[Deep reinforcement learning for games](https://github.com/KHOUTAIBI/AI-games)**<br /><sub>with Clement Gili, Axel Daboust and Henri Besancenot on the DQN project at Télécom Paris</sub>

Deep Q-networks ([Mnih et al., 2013](https://arxiv.org/abs/1312.5602)) on video games, then Double DQN, SAC and PPO on MinAtar. On Asterix, [PPO](https://arxiv.org/abs/1707.06347) averages 23.3 per episode, against 0.4 for a random policy.

<br clear="left" /><br />

### Representation learning

<a href="https://github.com/KHOUTAIBI/MedicalImageAnalysis"><img align="left" width="340" src="assets/manifold-vae.webp" alt="A noisy shape is encoded as a sphere, then decoded into a smooth surface" /></a>

**[Variational autoencoders on spheres and tori](https://github.com/KHOUTAIBI/MedicalImageAnalysis)**<br /><sub>with [Yacine Khalil](https://github.com/YacineKhalil) and [Rayane Baraka](https://github.com/Hatsingue)</sub>

Autoencoders with circular, spherical or toroidal latent spaces, used to estimate the curvature of data manifolds, following [Acosta et al. (2022)](https://arxiv.org/abs/2212.10414). Figure: input, latent space and reconstruction of a trained spherical model.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/MaskedAE"><img align="left" width="340" src="assets/maskgit.webp" alt="Three handwritten digits generated by a MaskGIT autoencoder: a grid of masked tokens is filled in over 20 steps while the decoded image appears below" /></a>

**[Masked token modelling](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/MaskedAE)**

A VQ-VAE turns each MNIST digit into 7x7 discrete tokens, and a transformer fills in the masked ones, most confident first ([Chang et al., 2022](https://arxiv.org/abs/2202.04200)). A noise contrastive prior raises the mean classifier confidence on generated digits from 0.932 to 0.975. These results use the pretrained weights of the course.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/IntriguingPropertiesOfNN"><img align="left" width="340" src="assets/adversarial.webp" alt="A handwritten 7 is changed by the fast gradient sign attack while a marker slides down the confidence surface of the network, from the region read as 7 to the region read as 3" /></a>

**[Adversarial examples](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/IntriguingPropertiesOfNN)**

Attacks on a fully connected MNIST classifier, after [Szegedy et al. (2013)](https://arxiv.org/abs/1312.6199) and [Goodfellow et al. (2014)](https://arxiv.org/abs/1412.6572). With pixels in [0, 1], a fast gradient sign perturbation of at most 0.1 per pixel lowers test accuracy from 97.0% to 41.1%, and one of 0.2 lowers it to 3.2%.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/DomainAdaptation"><img align="left" width="340" src="assets/domain-adaptation.webp" alt="MNIST and USPS digits in one 3D projection: subspace alignment moves the mean of each MNIST digit towards its USPS counterpart without closing the gap" /></a>

**[Unsupervised domain adaptation](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/DomainAdaptation)**

Transfer from labelled MNIST to unlabelled USPS digits by subspace alignment ([Fernando et al., 2014](https://arxiv.org/abs/1409.5241)). Accuracy of a logistic regression on USPS rises from 54.8% to 61.5%, each at its best subspace size. On street-view digits (SVHN), it stays near chance.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/Interpretability/CLIP"><img align="left" width="340" src="assets/clip-layers.webp" alt="A stack of 12 layers shows how patch features change for a photograph of two cats." /></a>

**[Inside the CLIP vision transformer](https://github.com/KHOUTAIBI/MVA-2026/tree/main/Interpretability/CLIP)**

How does [CLIP](https://arxiv.org/abs/2103.00020) represent the same image across layers? For each of the 12 attention blocks in OpenCLIP ViT-B/32, three principal components colour the 7×7 grid of patches. They capture 33% to 89% of the variance across patches in this image.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/ContrastiveLearning"><img align="left" width="340" src="assets/simclr.webp" alt="Two augmented views of an STL-10 photo pass through the same ResNet-18 encoder and projection head. The cosine similarity of the two projections is 0.83 for the bird and 0.96 for the cat." /></a>

**[SimCLR with Siamese networks](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/ContrastiveLearning)**

[SimCLR](https://arxiv.org/abs/2002.05709) learns to match two views of the same photo. Both branches share a ResNet-18 encoder and a projection head. On [eight STL-10 examples](assets/src/simclr.py), the course checkpoint gave a mean cosine similarity of 0.93 for views of the same photo and 0.42 for views of different photos.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/Interpretability/Prototypes"><img align="left" width="340" src="assets/prototypes.webp" alt="A rotating projection of digit embeddings connects a query to its predicted class and three nearby examples." /></a>

**[Classification by nearest prototype](https://github.com/KHOUTAIBI/MVA-2026/tree/main/Interpretability/Prototypes)**

A network maps handwritten digits to 32 dimensions. Each class is represented by the mean of its training embeddings. Assigning the [nearest prototype](https://arxiv.org/abs/1703.05175) classifies 435 of 450 test digits correctly (96.7%). The first three principal components fitted on the training set retain 67% of the test variance.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/SelfSupervisedLearning"><img align="left" width="340" src="assets/self-supervised.webp" alt="Eight rotated test photos shown before and after the network tries to turn them upright. Teal borders mark correct predictions." /></a>

**[Self-supervised learning by rotation prediction](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/SelfSupervisedLearning)**

A network learns to [predict image rotations](https://arxiv.org/abs/1803.07728) without using class labels for the rotation task. After two epochs, it identifies the correct quarter-turn in 49.3% of 32,000 trials on 8,000 STL-10 test images. Random guessing gives 25%.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/ExplainbailityHispathology"><img align="left" width="340" src="assets/interpretability.webp" alt="Three tissue patches with Grad-CAM++ heatmaps, LIME outlines and predicted and reference labels." /></a>

**[Explaining tissue classification](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision/tree/main/ExplainbailityHispathology)**

A fine-tuned vision transformer classifies nine tissue types with 93.93% accuracy on 7,180 PathMNIST test patches. [Grad-CAM++](https://arxiv.org/abs/1710.11063) and [LIME](https://arxiv.org/abs/1602.04938) highlight regions behind two correct predictions and one error, where the model mistakes stroma for smooth muscle.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/Interpretability/Audio"><img align="left" width="340" src="assets/audio-attribution.webp" alt="A spectrogram of a 220 Hz tone with interference, coloured by total Sobol indices for 4, 8 and 12 frequency bands." /></a>

**[Frequency attribution for audio classifiers](https://github.com/KHOUTAIBI/MVA-2026/tree/main/Interpretability/Audio)**

A CNN distinguishes six tones in synthetic audio with noise and a second sinusoid, reaching 85% accuracy on 400 validation signals. [Sobol analysis](https://arxiv.org/abs/2111.04138) measures sensitivity to masking frequency bands. For the 220 Hz example, the band containing the tone ranks first at all three resolutions.

<br clear="left" /><br />

### Generative models

<a href="https://github.com/KHOUTAIBI/GenerativeImageModeling"><img align="left" width="340" src="assets/guided-diffusion.webp" alt="Two portraits with noise and a missing square are restored step by step by a diffusion model, next to the ground truth" /></a>

**[Guided diffusion for inverse problems](https://github.com/KHOUTAIBI/GenerativeImageModeling)**<br /><sub>with [Iliass Lasri](https://github.com/iliasslasri)</sub>

Image restoration with a pretrained diffusion model and no task-specific training. Implements DPS ([Chung et al., 2022](https://arxiv.org/abs/2209.14687)) and PiGDM ([Song et al., 2023](https://openreview.net/forum?id=9_gsMA8MRKQ)). Figure: noise and a missing square are removed with PiGDM. Mean PSNR is 31.8&nbsp;dB over 16 FFHQ images.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MolecularGraphCaptioning"><img align="left" width="340" src="assets/molecule.webp" alt="Rotating ball-and-stick model of caffeine, with carbon, nitrogen, oxygen and hydrogen atoms colour coded" /></a>

**[Molecular graph captioning](https://github.com/KHOUTAIBI/MolecularGraphCaptioning)**

Generates text descriptions of molecular graphs for a Kaggle challenge. A graph network ([GINE](https://arxiv.org/abs/1905.12265)) retrieves the nearest of 31,008 training molecules, and a fine-tuned [T5](https://arxiv.org/abs/1910.10683) model writes a new caption from theirs. BLEU is 0.37 on 1,000 validation molecules. Figure: caffeine, for illustration.

<br clear="left" /><br />

### Language models

<a href="https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency/tree/main/kv_cache"><img align="left" width="340" src="assets/kv-cache.svg" alt="As each token arrives, the uncached model recomputes all keys and values. The cached model appends only the new pair." /></a>

**[KV caching for autoregressive decoding](https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency/tree/main/kv_cache)**<br /><sub>built on [Andrej Karpathy’s minGPT](https://github.com/karpathy/minGPT)</sub>

Each attention layer reuses the keys and values of earlier tokens, so only the newest token needs a forward pass. At 1,536 tokens of context, the [GPT-2 benchmark](https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency/blob/main/results/20260321_162915/benchmark_kv.txt#L17-L25) recorded about 12&nbsp;ms per decoding step with the cache and 144&nbsp;ms without.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency/tree/main/lora"><img align="left" width="340" src="assets/lora.svg" alt="Two thin matrices form the low-rank update ΔW = ABᵀ, which is added to the frozen weights W." /></a>

**[LoRA for sequence sorting](https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency/tree/main/lora)**<br /><sub>built on [Andrej Karpathy’s minGPT](https://github.com/karpathy/minGPT)</sub>

GPT-nano sorted 99.4% of six-digit sequences correctly but failed on ten digits. With the base weights frozen, training rank-8 [LoRA](https://arxiv.org/abs/2106.09685) adapters on ten-digit sequences raised [exact-match accuracy](https://github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency/blob/main/results/20260321_162915/demo_sort_lora.txt#L17-L54) from 0% to 94.7% (4,735 of 5,000 test examples).

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/gpu_llm_flash-attention"><img align="left" width="340" src="assets/flash-attention.svg" alt="Isometric view of a tiled attention matrix, computed one tile at a time with an outer loop over queries and an inner loop over keys" /></a>

**[FlashAttention-2 in Triton](https://github.com/KHOUTAIBI/gpu_llm_flash-attention)**<br /><sub>fork of the repository by [Marc Lelarge](https://github.com/mlelarge)</sub>

Exact attention with memory linear in sequence length, as Triton GPU kernels for the forward and backward passes ([Dao, 2023](https://arxiv.org/abs/2307.08691)). At 16,384 tokens, the forward pass takes 78&nbsp;ms against 133&nbsp;ms for the attention built into PyTorch.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/controlled-LLM-generation"><img align="left" width="340" src="assets/decoding.svg" alt="Constrained decoding of a JSON object: at each of five steps a finite state machine masks the tokens that would break the pattern" /></a>

**[Constrained decoding](https://github.com/KHOUTAIBI/controlled-LLM-generation)**

Control of language model output: decoding constrained by a regular expression through a token-level automaton ([Willard and Louf, 2023](https://arxiv.org/abs/2307.09702)), selection among sampled programs, and repair of Rust code from verifier errors.

<br clear="left" /><br />

### Geometry and shape

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/Geometry/RNA"><img align="left" width="340" src="assets/rna-segmentation.webp" alt="Two rotating RNA surfaces with the same colours: ground truth labels and labels predicted by PointNet" /></a>

**[Segmentation of RNA surfaces](https://github.com/KHOUTAIBI/MVA-2026/tree/main/Geometry/RNA)**

PointNet assigns a nucleotide index, out of 260, to every vertex of a molecular surface. Test accuracy is 67% over 13 unseen surfaces. Figure: the best of them, with 84% of vertices correct.

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/Geometry/ShapeMatching"><img align="left" width="340" src="assets/shape-geodesic.webp" alt="A fish outline deforms into a taller fish while the grid around it bends" /></a>

**[Shape matching by geodesic shooting](https://github.com/KHOUTAIBI/MVA-2026/tree/main/Geometry/ShapeMatching)**

Diffeomorphic matching of two shapes from 24 landmarks. The initial momentum of a Hamiltonian system is optimized so that its flow carries one shape onto the other. Height and colour: local change of area.

<br clear="left" /><br />

### Remote sensing and inverse problems

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/SatelliteImaging/Interferometry"><img align="left" width="340" src="assets/insar-canyon.webp" alt="Interference fringes over the Grand Canyon rise into a terrain model with the Colorado River" /></a>

**[Radar interferometry over the Grand Canyon](https://github.com/KHOUTAIBI/MVA-2026/tree/main/SatelliteImaging/Interferometry)**

Registration, orbital fringe removal and multi-looking of two TerraSAR-X images. Figure: the phase difference, unwrapped into terrain height. One fringe is 136&nbsp;m. [Interactive 3D model](assets/insar-canyon.stl)

<br clear="left" /><br />

<a href="https://github.com/KHOUTAIBI/MVA-2026/tree/main/SatelliteImaging/Stereo"><img align="left" width="340" src="assets/stereo-city.webp" alt="A satellite image rises into a 3D model of a district with apartment blocks" /></a>

**[Stereo reconstruction from satellite images](https://github.com/KHOUTAIBI/MVA-2026/tree/main/SatelliteImaging/Stereo)**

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

<a href="https://github.com/KHOUTAIBI/Iliass_Khoutaibi_Theo_Basseras_Team_1_TimeLDM"><img align="left" width="340" src="assets/timeldm.webp" alt="Six traces per channel overlap almost perfectly for Algorithm 1 and vary less for Algorithm 3 than in the training data." /></a>

**[Sample diversity in latent diffusion for time series](https://github.com/KHOUTAIBI/Iliass_Khoutaibi_Theo_Basseras_Team_1_TimeLDM)**<br /><sub>with Théo Basséras</sub>

Two implementations of [TimeLDM](https://arxiv.org/abs/2407.04211) on five-channel sine waves. In a rerun, the standard deviation across samples, averaged over time and channels, was 0.003 for Algorithm 1 and 0.141 for Algorithm 3, compared with 0.705 for the training data.

<br clear="left" /><br />

### Other code

- [Representation learning labs](https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision): course notebooks, including a vision transformer on CIFAR-10
- [Signal processing and deep learning labs](https://github.com/KHOUTAIBI/AI-DeepLearning): spectral estimation, Kalman filtering, source separation, generative adversarial networks
- [Numerical methods](https://github.com/KHOUTAIBI/NumericalAnalysis): Euler and Runge-Kutta solvers in C++ and Python, applied to a carbon-cycle model
- [Motor control in ROS 2](https://github.com/KHOUTAIBI/ROS2_master_slave): one motor tracks the position of another over a serial link
- [Competitive programming in C++](https://github.com/KHOUTAIBI/programming-contest-cpp): graph search, flows, dynamic programming
- [MVA-2026](https://github.com/KHOUTAIBI/MVA-2026): index of coursework and project repositories

Figures are generated from project outputs by [these scripts](assets/src); data sources are credited [here](assets/src/data/README.md).

## Tools

Python, C++, PyTorch, TensorFlow, ROS 2, MuJoCo, Gymnasium, OpenCV, Linux

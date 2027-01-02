# Data behind the figures

Small extracts of project outputs, used by the scripts in `assets/src`.

| File | Content | Source and credit |
|---|---|---|
| `adversarial.npz` | One test digit, its perturbations and the confidence surface around it | Re-run of the adversarial examples notebook; MNIST (LeCun, Cortes, Burges) |
| `bunny.npz` | Triangle mesh of the Stanford bunny, 34,834 vertices | [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/), Stanford Computer Graphics Laboratory |
| `canyon.npz` | Interferometric phase and height over the Grand Canyon | TerraSAR-X image pair, © DLR / Airbus |
| `city.npz` | Rectified image and height map, Buenos Aires | WorldView-3, IARPA Multi-View Stereo 3D Mapping Challenge, courtesy of DigitalGlobe |
| `domain_adaptation.npz` | Projected digits before and after alignment, accuracies | Domain adaptation notebook, positions from a re-run; MNIST (LeCun, Cortes, Burges) and USPS (Hull, 1994) |
| `fish.npz` | Landmarks, outlines and initial momentum | Course material, MVA |
| `guided.webp` | Ground truth, measurements, sampling steps and restorations for three test images and four operators | GenerativeImageModeling, main branch and commits 9626617, fd67d05, 72a1272 and 33c9eab; photos from FFHQ (Karras et al., CVPR 2019), CC BY-NC-SA 4.0 |
| `guided_operators.npz` | Three inpainting masks and the 25x25 motion blur kernel | GenerativeImageModeling, masks recovered from the stored measurements |
| `maskgit.npz` | Token grids and decoded images over 20 steps | Masked autoencoder notebook with course weights; models trained on MNIST (LeCun, Cortes, Burges) |
| `rna.npz` | RNA surface (4LT8, chain RB), labels and predictions | MIT licence, © 2019 Adrien Poulenard, Marie-Julie Rakotosaona, Yann Ponty, Maks Ovsjanikov |
| `ur5.npz` | Trajectory, torques and simplified link meshes | UR5 model from example-robot-data (BSD 3-Clause) |
| `pinocchio.npz` | TIAGo poses, twists and position errors, cube poses, cart-pole LQR and PPO trajectories | [MVA robotics replay](https://github.com/KHOUTAIBI/MVA-2026/blob/main/Robotics/replay.py) with the [course models](https://github.com/ajsat/2025_mva_robotics_exercises), PAL Robotics’ TIAGo via example-robot-data and a [retrained PPO policy](https://github.com/KHOUTAIBI/MVA-2026/blob/main/Robotics/pendulum.py) in Gymnasium’s MuJoCo InvertedPendulum-v4. The animation uses schematic links. |
| `unmixing.npz` | Estimated abundance maps | Jasper Ridge scene, AVIRIS, NASA/JPL |
| `vae_sphere.npz` | Input, latent points and reconstruction | Synthetic data from MedicalImageAnalysis |
| `weather.json` | Station positions and learned links | Météo-France, Molène dataset, January 2014 |
| `coast.json` | Outline of Brittany | france-geojson, from IGN Admin Express (Licence Ouverte) |
| `caffeine.json` | 3D conformer of caffeine | PubChem, compound 2519 |
| `clip_layers.npz` | Layer-wise attention features projected to RGB and variance retained | OpenCLIP ViT-B/32, LAION-2B weights. [Cats and remote controllers](https://www.flickr.com/photo.gne?id=210383891) by DocChewbacca, COCO 39769, cropped and overlaid under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |
| `simclr_views.npz` | Activation maps from four ResNet-18 stages and 128-dimensional projections for paired views | Course SimCLR checkpoint, STL-10 photos from `self-supervised.npz` (Coates, Ng and Lee). [Recompute](../simclr.py) with `--checkpoint` |
| `simclr.npz` | Correct predictions on 8,000 test images at seven label budgets | [Linear evaluation](../simclr_probe.py) on STL-10 (Coates, Ng and Lee), course SimCLR checkpoint and torchvision ImageNet weights. Five subset seeds, one full split |
| `prototypes.npz` | Projected digit embeddings, class means and nearest examples | [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) (Alpaydin and Kaynak), via scikit-learn, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `self-supervised.npz` | Eight test photos, rotations, predictions and overall rotation accuracy | STL-10 (Coates, Ng and Lee), images from ImageNet. Two-epoch notebook rerun with batch size 48 |
| `interpretability.npz` | Three paired Grad-CAM++ and LIME panels from notebook cells 70 and 73 | PathMNIST (Yang et al.), [CRC-VAL-HE-7K](https://zenodo.org/records/1214456) (Kather et al.), cropped, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `audio_attribution.npz` | Spectrogram and total Sobol indices for 4, 8 and 12 bands | Synthetic tones from the MVA Sobol practical and saved six-class CNN weights |
| `timeldm.npz` | 100 synthetic training sequences and 256 samples per generator | TimeLDM notebook rerun, cells 43, 64 and 65. Synthetic sine waves by Iliass Khoutaibi and Théo Basséras |

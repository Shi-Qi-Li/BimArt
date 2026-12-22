## This repostory contains code and data instructions for [BimArt: A Unified Approach for the Synthesis of 3D Bimanual Interaction with Articulated Objects](https://vcai.mpi-inf.mpg.de/projects/bimart/).


![Alt text](assets/kitchen_scene.gif)

Please follow the instruction below to set up the environment and run our code. 
If you have any question, please either raise a Github issue or contact the first author (wzhang@mpi-inf.mpg.de) directly. 

# Setup Instruction
## Step 1: Clone the Repository
```
git clone https://github.com/RosettaWYzhang/BimArt.git
cd BimArt
```
## Step 2: download MANO
Download MANO according to instruction [here](https://mano.is.tue.mpg.de/download.php). 
Place unzip it and place the mano_v1_2 folder inside BimArt/assets/
Rename the folder with the following command:
```
mv assets/mano_v1_2/models assets/mano_v1_2/mano
```

## Step 3: download the ARCTIC dataset

Download the ARCTIC dataset following the instruction from [here](https://github.com/zc-alexfan/arctic).   
Rename the folder and place it under BimArt/data/arctic_raw.  
The folder structure should look like:
```
BimArt/data/arctic_raw
                      /meta
                      /raw_seqs         
```

## Step 4: ARCTIC data processing
We will next process the raw data before training BimArt. Please run the commands below:
```
python preprocess/hand_feature_preprocess.py --data_base_dir data/arctic_raw
python preprocess/obj_feature_preprocess.py --data_base_dir data/arctic_raw
```
The processed data is 56 GB.
The processed data is saved under BimArt/data/arctic_processed_data. 

## Step 5: Create New Conda Environment 
Step 4 and all later steps run inside this environment.
```
conda create --name bimart_env python=3.10.14
conda activate bimart_env
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 mkl=2023.1 numpy=1.23.5 -c pytorch -c nvidia
conda install -c fvcore -c iopath -c conda-forge fvcore iopath
conda install pytorch3d=0.7.5 -c pytorch3d
pip install --no-build-isolation chumpy==0.70 scipy==1.11.1
pip install -r requirements.txt
```
Notes:
- PyTorch 2.0.1 with CUDA 11.8 is the oldest PyTorch whose binaries include native kernels for Hopper GPUs (H100/H200, sm_90), and the pytorch3d 0.7.5 package above is built for it with sm_90 kernels as well. Older GPUs (sm_37 to sm_86) are still supported. With the previous PyTorch 1.13 + CUDA 11.6 setup, Hopper GPUs only run after every CUDA kernel is compiled from PTX on first use, which can take around 20 minutes.
- `mkl=2023.1 numpy=1.23.5` keep conda from installing MKL 2024.1 or newer (PyTorch builds older than 2.3 then fail to import with `undefined symbol: iJIT_NotifyEvent`) and NumPy 2 (not supported by PyTorch 2.0). `requirements.txt` then sets NumPy to 1.23.1.
- chumpy 0.70's `setup.py` imports pip, so it fails to build in pip's isolated build environment; installing it first with `--no-build-isolation` lets `pip install -r requirements.txt` skip it.
- `nvidiacub` is only needed to compile pytorch3d from source, which the prebuilt package avoids.

## Step 6 (Optional): Training the Motion Model and the Contact Model
You can directly run inference using our provided model checkpoints, please see [Step 8](#step-8-bimart-inference).  
Alternative, you can also train from scratch.  
Optional: to use Weights&Biases, please update your credentials in config_files/train_contact_config.yaml and config_files/train_motion_config.yaml.   
Please set:
```   
use_wandb: true
wandb_pj_name: bimart_motion_model
wandb_entity: enter_your_credential
```
To train the motion model:
```
python train_motion/train_motion_model.py
```
The training takes around 10 hours on a single A40 GPU.

To train the contact model:
```
python contact_prior/train_contact_model.py
```
The training takes around 12 hours on a single A40 GPU.

## Step 7: BimArt Inference
You can run inference using our provided model checkpoints.   
To generate a sample for a test trajectory, run the following command: 
```
python inference/bimart_inference.py --target_filename espressomachine_use_04_s09_228
```
It takes around 5 minutes per sample.  
To generate more samples per test sequence, update n_sample in config_files/bimart_inference.yaml.  
The visualizations will be saved in experiments/{motion_exp_name}/html/  
The output dictionary will be saved in experiments/{motion_exp_name}/eval_output/  
for target_filename, choose any sequences from our test sequence names in assets/test_filenames.txt  
if target_filename is not specified, it will run all test sequences and save the visualizations and output motions.  

## Render motion videos for VLM evaluation

Run from the repository root in `bimart_env` with an EGL device and FFmpeg with
`libx264` or `libopenh264` on PATH. Polyscope renders offscreen without a desktop.

```bash
python quant_eval/render_motion.py \
    --input experiments/motion_model_mixed/eval_output/test_inference \
    --window microwave_use_04_s09_356 \
    --out experiments/motion_model_mixed/eval_video/test_inference
```

Omit `--window` to render every run in the directory, or pass one trusted `*_kp.npy`
file to `--input` without `--window`. Each MP4 keeps the window, batch and run ID.
Existing MP4s are skipped by name. Use a new output directory or `--overwrite`
when changing inputs or settings.

The camera targets the center of the object's first-frame bounding box. Its
orientation and zoom stay fixed. The renderer fits both predicted hands and the
object over the full clip. As in the comparison viewer, azimuth starts at +X and
increases toward +Y, with +Z up. Defaults are `--azimuth 0 --elevation 45` in
world coordinates. Use `--axes object` for angles relative to the object's initial
pose. The MP4 comment records the camera angles and axes.

Videos include every frame at `--fps 30` and `--size 512` (512 × 512) by default.
The left hand is gold, the right hand is pink, and the moving object part is teal.
Clips omit ground-truth hands, contact maps and text overlays.

## Score motion videos with Qwen4

From the repository root, submit one window (all runs) to Slurm.

```bash
sbatch scripts/bimart_vlm_eval.sbatch \
    --input experiments/motion_model_mixed/eval_output/test_inference \
    --window microwave_use_04_s09_356 \
    --out experiments/motion_model_mixed/vlm_eval/test_inference
```

The launcher requests one H200 and activates `qwen4`. The evaluator calls the
renderer in `bimart_env` and evaluates only the selected clips. Omit `--window`
for the whole directory, or pass a single trusted `*_kp.npy` to `--input`.
For an interactive GPU session, activate `qwen4` and run
`python quant_eval/vlm_eval.py` with the same arguments.

To reuse a 30 fps MP4 or directory of MP4s, pass `--videos`. This example
checks decoding and Qwen preprocessing without loading model weights.
Remove `--check` to score the videos.

```bash
conda activate qwen4
python quant_eval/vlm_eval.py \
    --videos experiments/motion_model_mixed/eval_video/test_inference \
    --out experiments/motion_model_mixed/vlm_eval/test_inference --check
```

The `qwen4` environment needs PyTorch, torchvision, Transformers with Qwen4 MoE
support (tested with 5.27.1), Accelerate, NumPy, FFmpeg and FFprobe. The first
scoring run loads [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
from Hugging Face. Set `HF_HOME` to a cache with room for the weights, or use
`--model /path/to/checkpoint` with a local copy including `tokenizer-compat/`.

Every source frame goes to Qwen with its original index and 30 fps timing.
The evaluator disables frame sampling and checks the number of temporal
groups. A 64-frame clip gives 32 groups of two frames each. Other frame rates
are rejected. Use short BimArt windows since memory use grows with clip length.

Qwen gives each clip one overall motion plausibility score from 1 to 5
(higher is better) and one sentence of visible evidence. It considers contact,
coordination and smoothness together. The score can be `null` if the view
prevents judging the interaction as a whole. Edit [the rubric](quant_eval/motion_prompt.txt)
or pass `--prompt FILE` with the same JSON keys.

- `videos/` holds renders created from `--input`. The renderer reuses MP4s by
  name. Use `--overwrite` or a new output directory if the predictions change.
- `scores/<clip>.json` holds `overall_score`, `evidence`, frame count and settings.
  Matching video contents, model and prompt allow a resumed run to skip scoring.
- `summary.json` lists scores by filename and reports `metrics.mean_overall_score`
  across the selected clips. Each scored run counts once. Null scores and
  failed clips are excluded from the mean and reported separately. Invalid
  replies are saved and retried on the next run.

# License
Our source code is under the terms of the [Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license](https://creativecommons.org/licenses/by-nc/4.0/legalcode).
This project is only for research or education purposes, and not freely available for commercial use or redistribution.

# Acknowledgement
This work was supported by the Saarbrücken Research Center for Visual Computing, Interaction and Artificial Intelligence (VIA) and the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – GRK 2853/1 “Neuroexplicit Models of Language, Vision, and Action”. The authors would like to thank [Krzysztof Wolski](https://people.mpi-inf.mpg.de/alumni/d4/2025/kwolski/) for the help on Blender visualizations and [Hui Zhang](https://zdchan.github.io/) for the helpful discussion on setting up the [ArtiGrasp](https://github.com/zdchan/artigrasp) baseline.

Part of the code is borrowed or adapted from [MDM](https://github.com/GuyTevet/motion-diffusion-model) and [ObMan](https://github.com/hassony2/obman_train). We thank the authors for open-sourcing their code. 

# Citation
```
@article{zhang2025bimart,
  title={BimArt: A Unified Approach for the Synthesis of 3D Bimanual Interaction with Articulated Objects},
  author={Zhang, Wanyue and Dabral, Rishabh and Golyanik, Vladislav and Choutas, Vasileios and Alvarado, Eduardo and Beeler, Thabo and Habermann, Marc and Theobalt, Christian},
  journal={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2025}
}

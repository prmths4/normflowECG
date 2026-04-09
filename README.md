# ECG generation using Normalizing Flows
## Setup
```bash
git clone https://github.com/prmths4/normflowECG.git 
cd normflowECG
wget https://physionet.org/content/ptb-xl-plus/get-zip/1.0.1/
unzip index.html
mv ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1/ ptbxlplus
docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t nf_ecg_image .
docker run -it --gpus all -v $HOME/normflowECG:/home/user --name ecg_nf nf_ecg_image:latest
```

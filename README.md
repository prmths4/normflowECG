# ECG generation using Normalizing Flows
## Setup
```bash
git clone https://github.com/prmths4/normflowECG.git 
cd normflowECG
wget https://physionet.org/content/ptb-xl-plus/get-zip/1.0.1/ --default-page=ptbxl.zip
unzip ptbxl.zip
mv ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1/ data/ptbxlplus
wget https://physionet.org/content/staffiii/get-zip/1.0.0/ --default-page=staff-iii.zip
unzip staff-iii.zip
mv staff-iii-database-1.0.0/ data/staff-iii
rm staff-iii.zip ptbxl.zip
docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t nf_ecg_image .
docker run -it --gpus all -v $HOME/normflowECG:/home/user --name ecg_nf nf_ecg_image:latest
```

## Sample config file
```ini
[data]
SampleFrequency= 100
ECGClass= normal

[preprocessing]
NoiseVariance = 0

[flow]
TrainableBaseDistribution = False
NMainBlocks = 8
MainParamMap = SimpleConvBlock
NFinalBlocks = 2
FinalParamMap = FullyConnectedConvBlock
PermutationType = Permute

[train]
BatchSize = 128
LearningRate = 5e-5
WeightDecay = 1e-5
Epochs = 200
Device = cuda

[out]
OutputDirectory = /home/user/src/tests/single_ecg_out/
ExperimentNotes = custom experiment notes
```
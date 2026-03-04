FROM cuda_pytorch_jlab_121:latest

ARG HOST_UID=1022
ARG HOST_GID=1022
RUN groupadd -g ${HOST_GID} usergroup && \
    useradd -m -u ${HOST_UID} -g ${HOST_GID} -s /bin/bash user

WORKDIR /home/user
COPY --chown=user:usergroup requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

USER user

# docker build -t nf_ecg_image .
# docker run -it --gpus all -v $HOME/normflowECG:/home/user --name ecg_nf nf_ecg_image:latest

